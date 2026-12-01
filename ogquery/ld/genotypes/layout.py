"""The Genotype Store sidecar's own layout, as a read opens it: root kind, arrays and relative
input pins (opengwas/ogld#91).

From opengwasdb `964ac1b2`'s `opengwasdb/ld/genotypes/layout.py` (opengwas/ogquery#11; ADR 0002,
amended): the names a read reaches. What a writer records -- `input_pin` and `fileset_record` --
stays in opengwasdb, whose writer and validation import the rest from here. The root key is the
kind's own name, `ogquery.ld.query.kind.KEY`, not a second spelling of it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ogquery.ld.format import InputError
from ogquery.ld.query.kind import KEY
from ogquery.ld.store import layout

__all__ = [
    "ARRAYS",
    "KEY",
    "MASKED_SINCE",
    "READABLE",
    "VERSION",
    "ChromosomeSamples",
    "Fileset",
    "check_input",
    "chromosome_samples",
    "mapped_arrays",
    "open_filesets",
    "samples_sha256",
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
    path = root / str(pin["path"])
    try:
        stat = path.stat()
    except OSError as missing:
        raise InputError(
            f"{path}: recorded genotype input is missing or unreadable: {missing}"
        ) from missing
    for key, actual in (("size", stat.st_size), ("mtime_ns", stat.st_mtime_ns)):
        if actual != pin[key]:
            raise InputError(f"{path}: {key} changed: recorded {pin[key]}, found {actual}")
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
        out.append(
            Fileset(
                paths["pgen"],
                paths["psam"],
                np.asarray(record["subset"], dtype=np.uint32),
                None if record["order"] is None else np.asarray(record["order"], dtype=np.int64),
                record["samples"],
                record["panel"],
                int(record.get("mask", 0)),
            )
        )
    return out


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
            mask = masks[int(entry["mask"])]
            rows = tuple(int(at) for at in mask["basis_rows"])
            if int(entry["n"]) != int(mask["n"]) or rows[1] - rows[0] != int(mask["n"]):
                raise ValueError(f"chromosome {name}'s n differs from its mask's")
            out[str(name)] = ChromosomeSamples(
                str(name),
                int(entry["mask"]),
                int(entry["n"]),
                entry["males"],
                entry["females"],
                (rows[0], rows[1]),
                mask["samples_sha256"],
                float(entry["t_far"]),
                int(entry["far_code_floor"]),
                int(entry["partner_code_floor"]),
            )
    except (KeyError, IndexError, TypeError, ValueError) as broken:
        raise InputError(
            f"a Genotype Store of format {version} records its chromosomes' samples malformed: "
            f"{broken!r}"
        ) from broken
    return out


def samples_sha256(iids: list[str]) -> str:
    """`panel.samples_sha256`'s hash of a set of IIDs: SHA-256 of them sorted, one per line."""
    return hashlib.sha256(("\n".join(sorted(iids)) + "\n").encode()).hexdigest()


def psam_iids(psam: Path) -> list[str]:
    """A psam's IIDs, in its order: its `IID` column, under a `#IID` or `#FID IID` header."""
    lines = [line for line in psam.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = [lines[0].split()[0].lstrip("#"), *lines[0].split()[1:]] if lines else []
    if "IID" not in header:
        raise InputError(f"{psam}: no IID column in its header")
    column = header.index("IID")
    return [line.split()[column] for line in lines[1:]]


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
