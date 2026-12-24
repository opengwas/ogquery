"""The Genotype Store sidecar's own layout, as a read opens it: root kind, arrays and relative
input pins (opengwas/ogld#91).

From opengwasdb `964ac1b2`'s `opengwasdb/ld/genotypes/layout.py` (opengwas/ogquery#11; ADR 0002,
amended): the names a read reaches. What a writer records -- `input_pin` and `fileset_record` --
stays in opengwasdb, whose writer and validation import the rest from here. The root key is the
kind's own name, `ogquery.ld.query.kind.KEY`, not a second spelling of it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from ogquery.ld.format import InputError
from ogquery.ld.query.kind import KEY
from ogquery.ld.store import layout

__all__ = [
    "ARRAYS",
    "FEMALE",
    "KEY",
    "MALE",
    "MASKED_SINCE",
    "READABLE",
    "VERSION",
    "ChromosomeSamples",
    "Fileset",
    "axis_order_problem",
    "check_input",
    "chromosome_samples",
    "fileset_indexes",
    "header_names",
    "known_sexes",
    "mapped_arrays",
    "mask_index",
    "mask_selection_problem",
    "open_filesets",
    "psam_column",
    "psam_iids",
    "samples_sha256",
    "selected_iids",
    "whole_number",
]

#: The sidecar format a build writes: 0.3.0 holds every chromosome on one sample axis, each read
#: from its own sample mask with its own n and t_far (opengwasdb#538, ADR 0113); like 0.2.0 it
#: keys variants by CPRA and signs r for ALT, as an LD Store of format 0.3.0 does
#: (`ogquery.ld.format.identity`; opengwasdb#462).
VERSION = "0.3.0"
#: The first format that records `sample_masks` and `chromosomes`: before it a store has one
#: sample axis, every chromosome read from all of it.
MASKED_SINCE = "0.3.0"
#: The sidecar formats this package reads: 0.1.0, whose keys are sorted, 0.2.0 and 0.3.0.
READABLE = ("0.1.0", "0.2.0", VERSION)
ARRAYS = {
    "pgen_row": "<i8",
    "fileset": "<i4",
    "projection": "<f8",
    "norm": "<f8",
    "sign": "<f8",
    "basis": "<f8",
}


def check_input(root: Path, pin: dict[str, Any], *, hashes: bool = False) -> Path:
    """The pinned input's path, once it is there at its recorded size and, with ``hashes``, its
    recorded SHA-256.

    An open asks the size alone. The recorded `mtime_ns` is not compared: a copy, a download or an
    install changes it and not the content. Whoever copies the files checks their SHA-256
    (opengwas/ogquery#63; ADR 0002, amended)."""
    path = root / str(pin["path"])
    try:
        stat = path.stat()
    except OSError as missing:
        raise InputError(
            f"{path}: recorded genotype input is missing or unreadable: {missing}"
        ) from missing
    if stat.st_size != pin["size"]:
        raise InputError(f"{path}: size changed: recorded {pin['size']}, found {stat.st_size}")
    if hashes and layout.file_sha256(path) != pin["sha256"]:
        raise InputError(f"{path}: SHA-256 changed from the recorded genotype input hash")
    return path


@dataclass(frozen=True)
class Fileset:
    """Persisted sample selection, without reparsing a mutable psam at query time."""

    pgen: Path
    psam: Path
    subset: npt.NDArray[np.uint32]
    order: npt.NDArray[np.int64] | None
    samples: int
    panel: str
    #: The sample mask its rows are read from, an index of `sample_masks` (0 before 0.3.0, whose
    #: one mask is the whole sample axis).
    mask: int = 0


def open_filesets(root: Path, records: list[dict[str, Any]]) -> list[Fileset]:
    out = []
    for record in records:
        paths = {name: check_input(root, record[name]) for name in ("pgen", "psam", "pvar")}
        try:
            subset, order = fileset_indexes(record)
        except ValueError as broken:
            raise InputError(str(broken)) from broken
        out.append(
            Fileset(
                paths["pgen"],
                paths["psam"],
                np.asarray(subset, dtype=np.uint32),
                None if order is None else np.asarray(order, dtype=np.int64),
                record["samples"],
                record["panel"],
                _fileset_mask(record),
            )
        )
    return out


def fileset_indexes(record: Mapping[str, Any]) -> tuple[list[int], list[int] | None]:
    """A fileset record's `subset` and `order`, judged before any is used to index or cast: each
    subset index a whole number below its psam's `samples`, ascending and distinct, as pgenlib
    selects them; `order`, when there is one, a permutation of the subset's positions. Else a
    `ValueError` naming the fileset. The one check, at the reader's open and in opengwasdb's
    validation: Python reads an index of −771 as one counted from the end, and a uint32 cast of
    it overflows (opengwasdb#538)."""
    name = Path(str(record["pgen"]["path"])).name
    samples = whole_number(record["samples"], f"{name}'s samples")
    subset, order = record["subset"], record["order"]
    if not isinstance(subset, list):
        raise ValueError(f"{name}'s subset is {type(subset).__name__}, not a list of indexes")
    at = [whole_number(i, f"{name}'s subset index") for i in subset]
    outside = [i for i in at if i >= samples]
    if outside:
        raise ValueError(f"{name}'s subset index {outside[0]} is outside its psam's {samples} "
                         "samples")
    if any(b <= a for a, b in zip(at, at[1:], strict=False)):
        raise ValueError(f"{name}'s subset is not ascending and distinct, as pgenlib reads it")
    if order is None:
        return at, None
    if not isinstance(order, list):
        raise ValueError(f"{name}'s order is {type(order).__name__}, not a list of indexes")
    permuted = [whole_number(i, f"{name}'s order index") for i in order]
    if sorted(permuted) != list(range(len(at))):
        raise ValueError(f"{name}'s order is not a permutation of its {len(at)} subset positions")
    return at, permuted


def _fileset_mask(record: Mapping[str, Any]) -> int:
    """A fileset's mask index (0 before 0.3.0, whose one mask is the whole axis), a whole number:
    whether it names a recorded mask is `mask_index`'s, at open."""
    try:
        return whole_number(record.get("mask", 0), f"{record['pgen']['path']}'s mask")
    except ValueError as broken:
        raise InputError(str(broken)) from broken


@dataclass(frozen=True)
class ChromosomeSamples:
    """One chromosome's samples and what is computed over them (opengwasdb#538): its mask (an
    index of `sample_masks`), n, the sexes in it (None when unknown), the rows of `basis.npy` its
    covariate basis takes, and the Far Threshold with its floors, which every r on it is kept by.
    """

    chromosome: str
    mask: int
    n: int
    males: int | None
    females: int | None
    basis_rows: tuple[int, int]
    samples_sha256: str | None
    t_far: float
    far_code_floor: int
    partner_code_floor: int


def whole_number(value: Any, what: str) -> int:
    """`value` as a count or an index, if it is a whole number ≥ 0 as JSON spells one; else a
    `ValueError` naming `what`. Never coerced: `int()` would read n 264.5 as 264 and an index 1.0
    as 1, and a record that says either is malformed, not the nearest whole number (#538)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{what} is {value!r}, not a whole number")
    return value


def mask_index(value: Any, masks: int, what: str) -> int:
    """`value` as an index of `sample_masks`, which holds `masks` masks; else a `ValueError`
    naming `what`. The one check of a mask reference: a chromosome's, a fileset's, at open and
    in opengwasdb's validation. Python would read −1 as the last mask, which agrees with itself."""
    index = whole_number(value, what)
    if index >= masks:
        raise ValueError(f"{what} is {index}, and the store records {masks} sample masks")
    return index


def _sex_count(value: Any, what: str) -> int | None:
    """A mask's males or females: a whole number, or None (null) where a sample's sex is unknown;
    never false read as 0 or 263.5 as 263 (opengwasdb#538)."""
    return None if value is None else whole_number(value, what)


def chromosome_samples(record: Mapping[str, Any]) -> dict[str, ChromosomeSamples] | None:
    """Each chromosome's samples, as a store of 0.3.0 or later records them (`sample_masks` and
    `chromosomes`), or None for an earlier store, whose one sample axis every chromosome is read
    from at the store's own n and t_far. A recorded mask or chromosome that is malformed is an
    `InputError`, never a value filled in."""
    version = record.get("format_version")
    if version not in READABLE:
        raise InputError(f"unsupported Genotype Store format {version!r}")
    if READABLE.index(version) < READABLE.index(MASKED_SINCE):
        return None
    try:
        masks = list(record["sample_masks"])
        held = dict(record["chromosomes"])
        out = {}
        for name, entry in held.items():
            index = mask_index(entry["mask"], len(masks), f"chromosome {name}'s mask")
            mask = masks[index]
            n = whole_number(entry["n"], f"chromosome {name}'s n")
            rows = tuple(
                whole_number(at, f"mask {index}'s basis rows") for at in mask["basis_rows"]
            )
            if n != whole_number(mask["n"], f"mask {index}'s n") or rows[1] - rows[0] != n:
                raise ValueError(f"chromosome {name}'s n differs from its mask's")
            where = f"chromosome {name}'s"
            out[str(name)] = ChromosomeSamples(
                str(name),
                index,
                n,
                _sex_count(entry["males"], f"{where} males"),
                _sex_count(entry["females"], f"{where} females"),
                (rows[0], rows[1]),
                mask["samples_sha256"],
                float(entry["t_far"]),
                whole_number(entry["far_code_floor"], f"{where} far_code_floor"),
                whole_number(entry["partner_code_floor"], f"{where} partner_code_floor"),
            )
    except (KeyError, IndexError, TypeError, ValueError) as broken:
        raise InputError(
            f"a Genotype Store of format {version} records its chromosomes' samples malformed: "
            f"{broken!r}"
        ) from broken
    return out


def samples_sha256(iids: Sequence[str]) -> str:
    """The SHA-256 `panel.samples_sha256` records of a set of IIDs: of them sorted, one per line
    (ld-store §7). The one owner: opengwasdb's `Samples.sha256` and a mask's record call it."""
    return hashlib.sha256(("\n".join(sorted(iids)) + "\n").encode()).hexdigest()


def header_names(header: Sequence[str]) -> list[str]:
    """A plink `#…` header's column names, the `#` dropped: a psam's (`#IID`, `#FID IID`) and a
    PC File's alike. The one owner: `psam_iids` and opengwasdb's input readers parse with it."""
    return [header[0].lstrip("#"), *header[1:]]


def psam_iids(psam: Path, *, panel: str | None = None) -> list[str]:
    """A psam's IIDs, in its order: its `IID` column, under a `#IID` or `#FID IID` header. A
    psam that is missing, empty, or has no IID column is an `InputError` naming it (and the
    `panel`, when given). The one owner: opengwasdb's build reads its psams through it."""
    where = f"panel {panel}: " if panel else ""
    if not psam.is_file():
        raise InputError(f"{where}{psam} does not exist")
    lines = psam.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].strip():
        raise InputError(f"{where}{psam.name} is empty, or its first line is blank")
    names = header_names(lines[0].split())
    if "IID" not in names:
        raise InputError(f"{where}{psam.name} has no IID column in its header")
    column = names.index("IID")
    return [line.split()[column] for line in lines[1:] if line.strip()]


#: plink's psam SEX codes, the one owner of them: 1 male, 2 female; anything else (0, NA, a
#: blank) is unknown. opengwasdb's build, its sex file writer and its validation read them here.
MALE: Final = "1"
FEMALE: Final = "2"


def psam_column(psam: Path, name: str, *, panel: str | None = None) -> dict[str, str] | None:
    """A psam column's values by IID (such as `SEX`), or None when its header has no such column:
    read as `psam_iids` reads the IIDs, with its refusals, and a row of the wrong width refused."""
    where = f"panel {panel}: " if panel else ""
    iids = psam_iids(psam, panel=panel)
    lines = [line for line in psam.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = header_names(lines[0].split())
    if name not in header:
        return None
    column = header.index(name)
    rows = [line.split() for line in lines[1:]]
    for fields in rows:
        if len(fields) != len(header):
            raise InputError(f"{where}{psam.name} has a row of {len(fields)} fields")
    return dict(zip(iids, (fields[column] for fields in rows), strict=True))


def known_sexes(psams: Sequence[Path], *, panel: str | None = None) -> dict[str, str]:
    """Each sample's known SEX (`MALE` or `FEMALE`) from every psam that gives one, by IID. A
    sample two psams give different known sexes is refused, naming it: one of them is wrong, and
    no reader can say which. The one owner: opengwasdb's build takes its samples' sexes from it,
    and its validation holds a Y mask to the same psams' males (#538)."""
    where = f"panel {panel}: " if panel else ""
    found: dict[str, str] = {}
    for psam in psams:
        for iid, code in (psam_column(psam, "SEX", panel=panel) or {}).items():
            if code in (MALE, FEMALE) and found.setdefault(iid, code) != code:
                raise InputError(
                    f"{where}sample {iid} is SEX {found[iid]} in one psam and {code} in "
                    f"{psam.name}"
                )
    return found


def selected_iids(
    psam: Path, subset: Sequence[int], order: Sequence[int] | None
) -> list[str]:
    """The IIDs a fileset is read for, in the order its columns are read: its psam's at `subset`
    (ascending, as pgenlib selects them), then permuted by `order` when it has one."""
    iids = psam_iids(psam)
    read = [iids[int(at)] for at in subset]
    return read if order is None else [read[int(at)] for at in order]


def axis_order_problem(subset: Sequence[int], order: Sequence[int] | None) -> str | None:
    """Why the fileset that sets the sample axis does not read it in its psam's own order, or
    None (opengwasdb#538, ADR 0113 decision 1). The axis is that psam's kept IIDs in the psam's
    order, so its selection is ascending and unpermuted. Judged only against itself, a permuted
    anchor would move every mask's positions onto other samples with every digest still agreeing,
    since `samples_sha256` hashes a set. The one owner: the reader's open and opengwasdb's
    validation both ask it."""
    at = [int(i) for i in subset]
    if any(b <= a for a, b in zip(at, at[1:], strict=False)):
        return "selects its samples out of its psam's own order (its subset is not ascending)"
    if order is not None and [int(i) for i in order] != list(range(len(at))):
        return "permutes its samples out of its psam's own order"
    return None


def mask_selection_problem(
    selected: Sequence[str], axis: Sequence[str], positions: Sequence[int]
) -> str | None:
    """Why a fileset whose columns read `selected` is not read for its sample mask, or None: its
    columns must be the axis's IIDs at the mask's `positions`, in that order (#538). The axis is
    the selection of a fileset of the whole axis."""
    expected = [axis[int(at)] for at in positions]
    if len(selected) != len(expected):
        return f"reads {len(selected)} samples, and its mask holds {len(expected)}"
    if list(selected) != expected:
        wrong = next(i for i, (a, b) in enumerate(zip(selected, expected, strict=True)) if a != b)
        return (
            f"reads {selected[wrong]} as its column {wrong}, where the axis holds "
            f"{expected[wrong]} at its mask's position {int(positions[wrong])}: it is read for "
            "samples that are not the axis's samples at its mask's positions"
        )
    return None


def mapped_arrays(root: Path, metadata: dict[str, Any]) -> dict[str, npt.NDArray[Any]]:
    out = {}
    for name, dtype in ARRAYS.items():
        path = root / "genotypes" / f"{name}.npy"
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as broken:
            raise InputError(
                f"{path}: missing or unreadable Genotype Store array: {broken}"
            ) from broken
        if array.dtype != np.dtype(dtype) or list(array.shape) != metadata[name]["shape"]:
            raise InputError(f"{path}: array dtype or shape differs from its recorded descriptor")
        out[name] = array
    return out
