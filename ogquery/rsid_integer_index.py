"""A 0.4.0 release's rsid index and alias index: dbSNP's integer rsids (spec §1.1, §4.0).

Four plain `.npy` files beside the Variant Table, all one-dimensional, read memory-mapped:

- ``variant_rsid_index.npy`` (``<u4``): one rs number per named row, non-decreasing;
- ``variant_rsid_index_rows.npy`` (``<i4``): each entry's row, rising among one rs number's;
- ``variant_rsid_alias_merged.npy`` (``<u4``): the merged rs numbers, strictly rising;
- ``variant_rsid_alias_current.npy`` (``<u4``): each one's current rs number.

`RsidIntegerIndex` is 0.3's `RsidIndex` over integers: an rsid's rows are one binary search
(`rows_of_number`), and a row's rsid is the same inversion (`rsids`), spelt `rs<number>`.
`RsidAliasIndex` answers a merged number with its current one. `open_rsid_indexes` opens
both and refuses a release whose four files are not what §4.0 lays out, before any query.

**What is checked when, and what is not.** Opening reads no array whole, as every other
sidecar's open does not: dtypes, one dimension, equal lengths, the first rs number at least 1,
the ends in order, and `provenance.dbsnp`'s counts against the lengths. The checks that read an
array through are `check()` and `RsidAliasIndex.check_against`, which a caller asks for
(`VariantAxis.check_rsid_indexes`) and the validator runs (`variant_table.rsid_integer_index`,
`variant_table.rsid_alias_index`, spec §20.0a). Measured on a synthetic index of OGS-00011's
size, 46,473,066 entries, and an alias index of 5,000,000 (warm): the rsid index's pass takes
0.84 s, the alias index's own 0.01 s, and `check_against`, a binary search per alias, 5.5 s;
against an open that otherwise takes milliseconds, and far more on a cold disk.

A binary search trusts the order, so a disordered index would answer a bare miss for a number
it holds: **order and forbidden values are checked once, on first use** of each index in a
process, before any answer is given (`_verify`): the rs numbers non-decreasing, none 0, every
row pointer inside the axis; the merged numbers strictly rising, none 0, no current number 0.
That is the 0.84 s on first use, then nothing (the pass is remembered by the files' identity, so
a second open of the same release does not repeat it). The cross-index checks stay with the
validator and `check_rsid_indexes`. What neither covers is checked where it is used: an alias
whose current rsid the rsid index lacks raises `MalformedRsidIndex` when asked, never an empty
answer.

This module imports numpy and the standard library only.
"""

from __future__ import annotations

import os
from pathlib import Path
from stat import S_ISLNK, S_ISREG
from typing import Any

import numpy as np

from ogquery.cpra_query import RSID_NUMBER_MAX, rsid_number
from ogquery.format import MalformedDbsnpProvenance
from ogquery.guard import IndexSpace
from ogquery.rsid_index import MalformedRsidIndex, MissingRsidIndex, RsidIndex

VARIANT_RSID_NUMBERS_FILENAME = "variant_rsid_index.npy"
VARIANT_RSID_NUMBER_ROWS_FILENAME = "variant_rsid_index_rows.npy"
VARIANT_RSID_ALIAS_MERGED_FILENAME = "variant_rsid_alias_merged.npy"
VARIANT_RSID_ALIAS_CURRENT_FILENAME = "variant_rsid_alias_current.npy"

#: The rsid index's two files, then the alias index's two (spec §1.1).
RSID_NUMBER_FILENAMES: tuple[str, str] = (
    VARIANT_RSID_NUMBERS_FILENAME,
    VARIANT_RSID_NUMBER_ROWS_FILENAME,
)
RSID_ALIAS_FILENAMES: tuple[str, str] = (
    VARIANT_RSID_ALIAS_MERGED_FILENAME,
    VARIANT_RSID_ALIAS_CURRENT_FILENAME,
)
RSID_FILENAMES = (*RSID_NUMBER_FILENAMES, *RSID_ALIAS_FILENAMES)

#: Entries one step of a pass over an array reads at once.
_CHUNK = 1 << 22

#: The arrays whose order and values a process has already verified, by file identity
#: (`_identity`), so a release opened again is not read through again.
_VERIFIED: set[tuple[Any, ...]] = set()


def _identity(*arrays: np.ndarray, extra: Any = None) -> tuple[Any, ...] | None:
    """What names these memory-mapped arrays' files as they are now (path, size, modified
    time), or None for an array not backed by a file, which is always verified afresh."""
    parts: list[Any] = [extra]
    for array in arrays:
        filename = getattr(array, "filename", None)
        if filename is None:
            return None
        status = os.stat(filename)
        parts.append((str(filename), status.st_size, status.st_mtime_ns))
    return tuple(parts)


def _require_array(array: np.ndarray, name: str, dtype: str) -> None:
    """Refuse `array` unless it is one-dimensional and of the little-endian `dtype` spec §1.1
    names for `name`."""
    if array.ndim != 1:
        raise MalformedRsidIndex(f"{name} must be one-dimensional; this one has {array.ndim}")
    if array.dtype != np.dtype(dtype):
        raise MalformedRsidIndex(f"{name} must be {dtype}; this one is {array.dtype.str}")


def _rising(array: np.ndarray, name: str, *, strictly: bool) -> None:
    """Refuse `array` unless it rises (strictly, or never falls), checked chunk by chunk."""
    word = "strictly rising" if strictly else "sorted (non-decreasing)"
    previous: int | None = None
    for lo in range(0, len(array), _CHUNK):
        block = np.asarray(array[lo : lo + _CHUNK]).astype(np.int64)
        if previous is not None and (
            block[0] <= previous if strictly else block[0] < previous
        ):
            raise MalformedRsidIndex(f"{name} is not {word}: entry {lo} follows {previous}")
        steps = np.diff(block)
        bad = np.flatnonzero(steps <= 0 if strictly else steps < 0)
        if bad.size:
            raise MalformedRsidIndex(f"{name} is not {word}: entry {lo + int(bad[0]) + 1}")
        previous = int(block[-1])


def _require_numbers(array: np.ndarray, name: str, *, strictly: bool) -> None:
    """Refuse `array` unless its numbers are at least 1 (rs0 is no rsid) and rise."""
    for lo in range(0, len(array), _CHUNK):
        if int(np.asarray(array[lo : lo + _CHUNK]).min()) < 1:
            raise MalformedRsidIndex(f"{name} names rs0, which is no rsid")
    _rising(array, name, strictly=strictly)


class RsidIntegerIndex(RsidIndex):
    """A 0.4.0 release's rsid index, memory-mapped: `numbers` (``<u4``) and `rows` (``<i4``)."""

    def __init__(self, numbers: np.ndarray, rows: np.ndarray, n_rows: int) -> None:
        _require_array(numbers, VARIANT_RSID_NUMBERS_FILENAME, "<u4")
        _require_array(rows, VARIANT_RSID_NUMBER_ROWS_FILENAME, "<i4")
        if len(numbers) != len(rows):
            raise MalformedRsidIndex(
                f"{VARIANT_RSID_NUMBERS_FILENAME} has {len(numbers)} entries but "
                f"{VARIANT_RSID_NUMBER_ROWS_FILENAME} has a different length, {len(rows)}"
            )
        if len(numbers) and (int(numbers[0]) < 1 or int(numbers[0]) > int(numbers[-1])):
            raise MalformedRsidIndex(
                f"{VARIANT_RSID_NUMBERS_FILENAME} must be sorted and name no rs0: it begins "
                f"{int(numbers[0])} and ends {int(numbers[-1])}"
            )
        super().__init__(numbers, rows)
        self.n_rows = n_rows
        self._verified = False

    @classmethod
    def open(cls, store_path: str | Path) -> RsidIndex | None:
        """Refused: this index is opened with its alias index and the axis's length by
        `open_rsid_indexes`, not from a path alone as 0.3's string index is."""
        raise TypeError("a 0.4.0 rsid index is opened by open_rsid_indexes, with its alias index")

    def _verify(self) -> None:
        """Refuse an index whose order or values a search cannot trust, once per process: an
        rs number below 1 or out of order, a row pointer outside the axis (`MalformedRsidIndex`).
        Called before any answer, so a disordered index never gives a bare miss."""
        if self._verified:
            return
        key = _identity(self.names, self.rows, extra=("rsid_index", self.n_rows))
        if key is None or key not in _VERIFIED:
            _require_numbers(self.names, VARIANT_RSID_NUMBERS_FILENAME, strictly=False)
            for lo in range(0, len(self.rows), _CHUNK):
                rows = np.asarray(self.rows[lo : lo + _CHUNK])
                if int(rows.min()) < 0 or int(rows.max()) >= self.n_rows:
                    raise MalformedRsidIndex(
                        f"{VARIANT_RSID_NUMBER_ROWS_FILENAME} names rows {int(rows.min())}.."
                        f"{int(rows.max())}, outside the axis of {self.n_rows}"
                    )
            if key is not None:
                _VERIFIED.add(key)
        self._verified = True

    def rsids(
        self, rows: np.ndarray, n_rows: int, *, expect_space: IndexSpace | None = None
    ) -> np.ndarray:
        """Each of `rows`' rsid (`RsidIndex.rsids`), after the index's first-use check."""
        self._verify()
        return super().rsids(rows, n_rows, expect_space=expect_space)

    def check(self) -> None:
        """Refuse an index §4.0 does not lay out: rs numbers not sorted or below 1, a row
        outside the axis, rows not rising among one rs number's, or a row named twice. One
        streaming pass over each file."""
        _require_numbers(self.names, VARIANT_RSID_NUMBERS_FILENAME, strictly=False)
        seen = np.zeros(self.n_rows, dtype=bool)
        named = 0
        previous_row, previous_number = -1, -1
        for lo in range(0, len(self.rows), _CHUNK):
            rows = np.asarray(self.rows[lo : lo + _CHUNK]).astype(np.int64)
            numbers = np.asarray(self.names[lo : lo + _CHUNK]).astype(np.int64)
            if int(rows.min()) < 0 or int(rows.max()) >= self.n_rows:
                raise MalformedRsidIndex(
                    f"{VARIANT_RSID_NUMBER_ROWS_FILENAME} names rows {int(rows.min())}.."
                    f"{int(rows.max())}, outside the axis of {self.n_rows}"
                )
            seen[rows] = True
            if np.count_nonzero(seen) != named + rows.size:
                raise MalformedRsidIndex(
                    f"{VARIANT_RSID_NUMBER_ROWS_FILENAME} names a row twice (entry near {lo})"
                )
            named += rows.size
            same = numbers[1:] == numbers[:-1]
            bad = np.flatnonzero(same & (rows[1:] <= rows[:-1]))
            if bad.size or (numbers[0] == previous_number and rows[0] <= previous_row):
                raise MalformedRsidIndex(
                    f"{VARIANT_RSID_NUMBER_ROWS_FILENAME} does not rise among the rows of "
                    f"one rs number (near entry {lo + (int(bad[0]) + 1 if bad.size else 0)})"
                )
            previous_row, previous_number = int(rows[-1]), int(numbers[-1])

    def rows_of_number(self, number: int) -> np.ndarray:
        """Every row the rs number `number` names, ascending, as int32; none for a number the
        index lacks or one past uint32 (absent, spec §4.0). A row outside the axis, which only
        a corrupt index holds, raises."""
        self._verify()
        names = self.names
        if not len(names) or not 1 <= number <= RSID_NUMBER_MAX:
            return np.empty(0, dtype="int32")
        key = np.uint32(number)
        first = int(np.searchsorted(names, key, side="left"))
        # Equal numbers are contiguous. Stop at the first different number or the end.
        end = first
        while end < len(names) and names[end] == key:
            end += 1
        return np.asarray(self.rows[first:end], dtype="int32")

    def rows_of(self, rsid: str) -> np.ndarray:
        """Every row the rsID `rsid` names (`rows_of_number`); `MalformedIdentity` for what is
        no rsid (`rs0`, a leading zero, not `rs` and digits)."""
        return self.rows_of_number(rsid_number(rsid))

    def _spell(self, names: np.ndarray) -> list[str]:
        return [f"rs{int(number)}" for number in names]


class RsidAliasIndex:
    """A 0.4.0 release's alias index, memory-mapped: merged rs numbers and their current ones."""

    def __init__(self, merged: np.ndarray, current: np.ndarray) -> None:
        _require_array(merged, VARIANT_RSID_ALIAS_MERGED_FILENAME, "<u4")
        _require_array(current, VARIANT_RSID_ALIAS_CURRENT_FILENAME, "<u4")
        if len(merged) != len(current):
            raise MalformedRsidIndex(
                f"{VARIANT_RSID_ALIAS_MERGED_FILENAME} has {len(merged)} entries but "
                f"{VARIANT_RSID_ALIAS_CURRENT_FILENAME} has a different length, {len(current)}"
            )
        if len(merged) and (
            int(merged[0]) < 1 or (len(merged) > 1 and int(merged[0]) >= int(merged[-1]))
        ):
            raise MalformedRsidIndex(
                f"{VARIANT_RSID_ALIAS_MERGED_FILENAME} must be strictly rising and name no rs0: "
                f"it begins {int(merged[0])} and ends {int(merged[-1])}"
            )
        self.merged = merged
        self.current = current
        self._verified = False

    def _verify(self) -> None:
        """Refuse merged numbers that do not strictly rise, or any number below 1, once per
        process (`RsidIntegerIndex._verify`), before an alias is answered."""
        if self._verified:
            return
        key = _identity(self.merged, self.current, extra="rsid_alias_index")
        if key is None or key not in _VERIFIED:
            self.check()
            if key is not None:
                _VERIFIED.add(key)
        self._verified = True

    def __len__(self) -> int:
        return len(self.merged)

    def check(self) -> None:
        """Refuse merged numbers that do not strictly rise or are below 1, and a current
        number below 1 (rs0 is no rsid)."""
        _require_numbers(self.merged, VARIANT_RSID_ALIAS_MERGED_FILENAME, strictly=True)
        for lo in range(0, len(self.current), _CHUNK):
            block = np.asarray(self.current[lo : lo + _CHUNK])
            if int(block.min()) < 1:
                raise MalformedRsidIndex(
                    f"{VARIANT_RSID_ALIAS_CURRENT_FILENAME} names rs0, which is no rsid"
                )

    def check_against(self, held: RsidIntegerIndex) -> None:
        """Refuse an alias whose current rs number is not in `held`, so an alias always finds a
        row, and a merged number that is in it, so a name is never also an alias (spec §4.0).
        One binary search per alias, chunk by chunk."""
        for lo in range(0, len(self.merged), _CHUNK):
            for name, block, want in (
                (VARIANT_RSID_ALIAS_CURRENT_FILENAME, self.current, True),
                (VARIANT_RSID_ALIAS_MERGED_FILENAME, self.merged, False),
            ):
                numbers = np.asarray(block[lo : lo + _CHUNK])
                at = np.minimum(np.searchsorted(held.names, numbers), max(len(held) - 1, 0))
                found = (
                    np.asarray(held.names[at]) == numbers
                    if len(held)
                    else np.zeros(numbers.size, dtype=bool)
                )
                wrong = np.flatnonzero(found != want)
                if wrong.size:
                    k = lo + int(wrong[0])
                    number = int(numbers[wrong[0]])
                    raise MalformedRsidIndex(
                        f"alias {k} ({name}) is rs{number}, which "
                        + (
                            "the release's rsid index lacks, so the alias finds no row"
                            if want
                            else "the release's rsid index holds, so a name would also be an alias"
                        )
                    )

    def current_of(self, number: int) -> int | None:
        """The current rs number the merged `number` was merged into, or None where it is not
        a merged number (or is past uint32's range)."""
        self._verify()
        if not len(self.merged) or not 1 <= number <= RSID_NUMBER_MAX:
            return None
        at = int(np.searchsorted(self.merged, np.uint32(number)))
        if at < len(self.merged) and int(self.merged[at]) == number:
            return int(self.current[at])
        return None


def open_rsid_indexes(
    store_path: str | Path, n_rows: int
) -> tuple[RsidIntegerIndex, RsidAliasIndex]:
    """The rsid index and the alias index of the 0.4.0 release at `store_path`, which has
    `n_rows` variants, after the checks at open (module docstring): `MissingRsidIndex` unless
    all four files are there, `MalformedRsidIndex` for a non-regular file or any array whose
    dtype, dimension, length or ends §4.0 does not allow."""
    store = Path(store_path)
    missing = _require_regular_rsid_files(store, _rsid_paths(store))
    if missing:
        raise MissingRsidIndex(
            f"{store}: a format 0.4.0 release carries its rsid index and alias index "
            f"(spec §1.1); {', '.join(missing)} are missing, so the release is incomplete. "
            "Rebuild it"
        )
    return _map_rsid_indexes(store, n_rows)


def _map_rsid_indexes(store: Path, n_rows: int) -> tuple[RsidIntegerIndex, RsidAliasIndex]:
    """Map and check the arrays after the rsid paths have been verified."""
    # NumPy resolves Path objects for memmap.filename, which stats each path again.
    numbers, rows, merged, current = (
        np.load(str(store / name), mmap_mode="r") for name in RSID_FILENAMES
    )
    index = RsidIntegerIndex(numbers, rows, n_rows)
    aliases = RsidAliasIndex(merged, current)
    return index, aliases


def require_rsid_support_consistent(store_path: str | Path, provenance: dict[str, Any]) -> bool:
    """Whether the 0.4.0 release at `store_path` carries rsid support, refusing one that carries
    half of it: its four files and its `provenance.dbsnp` go together (spec §2, §4.0).

    TEMPORARY (epic #525): until #524's stage B, the engine's 0.4.0 builds write neither, so a
    release with **neither** is let through, and returns False: it reads by CPRA, and any rsid
    query or rsid cell on it raises (`rsid_pending`). Any rsid path without the declaration
    raises `MalformedDbsnpProvenance`. A declaration with a non-regular file raises
    `MalformedRsidIndex` at that path, and a missing file raises `MissingRsidIndex`.
    """
    store = Path(store_path)
    present = _rsid_paths(store)
    declared = "dbsnp" in provenance
    if not declared and not present:
        return False
    if not declared:
        raise MalformedDbsnpProvenance(
            f"{store}: a 0.4.0 release with rsid index files ({', '.join(sorted(present))}) "
            "must declare provenance.dbsnp (spec §2, §4.0); this one declares none"
        )
    missing = _require_regular_rsid_files(store, present)
    if missing:
        raise MissingRsidIndex(
            f"{store}: provenance.dbsnp is declared but rsid index files are missing "
            f"({', '.join(missing)}); "
            "the release is incomplete. Rebuild it"
        )
    return True


def _rsid_paths(store: Path) -> dict[str, int]:
    """The mode of each rsid path that exists, including directories and symlinks."""
    present = {}
    for name in RSID_FILENAMES:
        try:
            present[name] = (store / name).lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            continue
    return present


def _require_regular_rsid_files(store: Path, present: dict[str, int]) -> list[str]:
    """Refuse malformed paths, then report missing names in index order."""
    for name, mode in present.items():
        path = store / name
        if not (S_ISREG(mode) or (S_ISLNK(mode) and path.is_file())):
            raise MalformedRsidIndex(f"{path}: expected a regular rsid index file")
    return [name for name in RSID_FILENAMES if name not in present]


def rsid_pending(store_path: str | Path) -> MissingRsidIndex:
    """The refusal an rsid query, or a row's rsid cell, raises on a 0.4.0 release with no rsid
    index. TEMPORARY (epic #525): until #524's stage B, the engine writes none."""
    return MissingRsidIndex(
        f"{store_path}: this 0.4.0 release has no rsid index and no provenance.dbsnp, because "
        "the engine builds that write them (#524, stage B) are not in yet; it reads by CPRA "
        "only, and an rsid is neither looked up nor named. Rebuild it once #524 lands"
    )
