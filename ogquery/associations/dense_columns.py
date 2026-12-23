"""Whole Analyses of a Dense grid, read by row band and chunk column group (opengwas/ogquery#58).

One Analysis is one column of the grid, and a column is stored inside chunks that hold a
group of neighbouring columns (64 on OGS-00011). Reading Analyses one at a time decodes each
chunk of their group once per Analysis, and looks the EAF exception table up once per column:
on OGS-00011 every column's lookup reads the whole 166.8M-entry table, because a column's
exceptions are spread over every row. `read_columns` reads any set of columns at once:

* the grid is cut into **bands** of whole shards of rows (whole chunks, unsharded);
* in each band, each **chunk column group** holding a wanted column is read once per plane
  (Z, the mask, EAF, SE): one decode of each chunk, whichever of its columns are wanted;
* the band's EAF exceptions -- every column's, as the table is sorted by flat position -- are
  read once, as one span (`SparseExactTable.between`), and every window of the band searches
  them in memory; its per-row baseline and reference are read once too.

Each value is decoded by the same codec calls as a column read (`DenseZPlane.column`,
`DenseEafPlane.read_column`, `DenseSePlane.column`), elementwise, so a column read here is
the column read alone, array for array. `n` is the same: `read_n_columns` reads a Dense
component's `n` grid columns by band, as raw codes, which `DenseNGrid.read` decodes exactly as
it decodes the codes it reads itself.

**Bounded by a band, not by the request.** Each band's columns are written into their
place as the band comes (`HeldColumns`, `HeldCodes`): one block a plane, never a list of
bands joined at the end. Where the columns asked exceed `HELD_BYTES` the blocks are files on
disk, and each Analysis is read back alone when it is asked, so a walk that asks hundreds of
whole Analyses holds one band in flight and one Analysis at a time (opengwas/opengwasdb#599).

**Parallel by default.** The bands are independent, and decoding is CPU-bound: they are read
on `banded.worker_count()` forked processes (`ogquery.banded`), each band's columns sent back
and put in place, so the result does not depend on the order the bands finish in.
"""

from __future__ import annotations

import os
import pickle
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple, TypeVar, cast

import numpy as np

from ogquery import banded
from ogquery.banded import bands_of, forkable, pooled, row_unit
from ogquery.encoding.codec import SparseExactTable

if TYPE_CHECKING:
    from ogquery.associations.dense import DenseGridReader
    from ogquery.associations.dense_n import DenseNGrid

_T = TypeVar("_T")


class Column(NamedTuple):
    """One Analysis's every row, decoded: what `DenseGridReader._analysis` reads alone."""

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    #: The mask (`imputed` flags or `r2_pred` codes), None where the grid holds none.
    flags: np.ndarray | None


def chunk_groups(cols: Sequence[int], width: int) -> list[tuple[int, int, list[int]]]:
    """`cols` by the chunk column group holding each: ``(first, stop, cols)`` per group, in
    column order, `stop` the group's end (``first + width``, clipped by the caller)."""
    groups: dict[int, list[int]] = {}
    for col in sorted({int(c) for c in cols}):
        groups.setdefault(col - col % width, []).append(col)
    return [(first, first + width, members) for first, members in groups.items()]


def shard_runs(
    array: Any, groups: list[tuple[int, int, list[int]]], n_cols: int
) -> list[tuple[int, int, list[tuple[int, int, list[int]]]]]:
    """`groups` (`chunk_groups`) as runs read together: ``(c0, c1, groups)``, each run the
    adjacent groups within one shard of `array`, its window `[c0:c1)` clipped to `n_cols`.
    A shard keeps its chunks in Morton order and the store coalesces nearby byte ranges, so
    a read a group would also read its neighbours' chunks, and their own reads read them
    again: 128 MB of `z` a band where the splice's Increment's chunks hold 37 MB, 42 MB read
    a run (opengwasdb#599). Unsharded, each group is a run of its own."""
    shards = getattr(array, "shards", None)
    width = None if shards is None else int(shards[1])
    runs: list[tuple[int, int, list[tuple[int, int, list[int]]]]] = []
    for group in groups:
        first, stop, _ = group
        if (
            width is not None
            and runs
            and runs[-1][1] == first
            and runs[-1][0] // width == first // width
        ):
            c0, _, members = runs[-1]
            runs[-1] = (c0, min(stop, n_cols), [*members, group])
        else:
            runs.append((first, min(stop, n_cols), [group]))
    return runs


def reads_in_parallel(reader: DenseGridReader, workers: int | None = None) -> bool:
    """Whether `read_columns` reads `reader`'s bands on several processes."""
    n_bands = -(-reader.n_variants // row_unit(reader._z.array))
    return forkable(banded.worker_count(workers), n_bands)


# ── Z, EAF, SE and the mask ──────────────────────────────────────────────────


def _band_columns(
    reader: DenseGridReader, groups: list[tuple[int, int, list[int]]], band: tuple[int, int]
) -> dict[int, Column]:
    """Rows `band` of each wanted column: one read of each group's window of each plane, the
    band's EAF and SE exceptions, baseline and reference read once for all of them."""
    out: dict[int, Column] = {}
    for part in _band_groups(reader, groups, band):
        out.update(part)
    return out


def _band_groups(
    reader: DenseGridReader,
    groups: list[tuple[int, int, list[int]]],
    band: tuple[int, int],
    kept: KeptExceptions | None = None,
) -> Iterator[dict[int, Column]]:
    """`_band_columns`, a chunk column group at a time: what a spilled hold's worker writes
    as it goes, holding one group's columns of the band, however many groups it reads. The
    band's exceptions are `kept`'s where a walk keeps them (`KeptExceptions`)."""
    r0, r1 = band
    eaf = reader._eaf
    exceptions, se_exceptions = (
        _exceptions_of(reader, band) if kept is None else kept.band(reader, band, groups)
    )
    baseline, reference = eaf.band_baseline(r0, r1)
    for c0, c1, run in shard_runs(reader._z.array, groups, reader.n_analyses):
        raw_z = reader._z.raw_window(r0, r1, c0, c1)
        raw_se = reader._se.raw_window(r0, r1, c0, c1)
        raw_eaf = eaf.raw_windows(r0, r1, c0, c1, want_imputed=True)
        yield from _decoded_groups(
            reader, run, band, (raw_z, raw_se, raw_eaf),
            (exceptions, se_exceptions, baseline, reference),
        )
        del raw_z, raw_se, raw_eaf  # let go of the run before the next is read


def _exceptions_of(reader: DenseGridReader, band: tuple[int, int]) -> tuple[Any, Any]:
    """Rows `band`'s EAF and SE exception tables, every column's, read from the release."""
    r0, r1 = band
    n_analyses = reader.n_analyses
    return (
        reader._eaf.exceptions_between(r0 * n_analyses, r1 * n_analyses),
        reader._se.exceptions_between(r0 * n_analyses, r1 * n_analyses),
    )


class KeptExceptions:
    """The EAF and SE exceptions of a walk's held columns `cols`, read from the release once
    a walk and kept on disk, by row band, for the walk's later holds.

    A band's exceptions are every column's (`exceptions_between`): on the splice's staged
    release the EAF table is 2.02 B entries, which each of the Increment's 14 holds read
    again, 40 GB a hold against 1.4 GB of its planes (opengwas/opengwasdb#599). The first
    hold to read a band keeps the entries at `cols` alone, in a file for each chunk column
    group of them, and each later hold reads its own groups' files: the Increment's columns
    hold most of the table's entries, 13 GB kept, which a hold of 64 of 435 columns would
    otherwise read whole. A band's files are each written whole and renamed into place, by
    the one process that reads the band, and the band marked kept last, so a hold never
    reads part of one. The files are removed when the walk ends (`close`). Kept or read, a
    band's lookups find the same entries: the answers are the same."""

    def __init__(self, cols: Sequence[int]) -> None:
        self.cols = frozenset(int(c) for c in cols)
        self._wanted = np.asarray(sorted(self.cols), dtype=np.int64)
        self._directory = tempfile.mkdtemp(prefix="ogquery-exceptions-")

    def band(
        self,
        reader: DenseGridReader,
        band: tuple[int, int],
        groups: Sequence[tuple[int, int, list[int]]],
    ) -> tuple[Any, Any]:
        """Rows `band`'s EAF and SE exceptions in the chunk column groups `groups` (as
        `chunk_groups` gives them) of `cols`: kept, or read and kept."""
        width = int(reader._z.array.chunks[1])
        stem = os.path.join(self._directory, f"{band[0]}-{band[1]}")
        if not os.path.exists(f"{stem}.kept"):
            self._keep(reader, band, width, stem)
        parts: list[tuple[Any, Any]] = []
        for c0, _, _ in groups:
            with open(f"{stem}.{c0 // width}", "rb") as handle:
                parts.append(pickle.load(handle))
        return cast(tuple[Any, Any], tuple(_joined([part[i] for part in parts]) for i in (0, 1)))

    def _keep(
        self, reader: DenseGridReader, band: tuple[int, int], width: int, stem: str
    ) -> None:
        """Rows `band`'s entries at `cols`, read from the release, a file a group."""
        n_analyses = reader.n_analyses
        wanted = self._wanted[self._wanted < n_analyses]
        tables = _exceptions_of(reader, band)
        for group in np.unique(wanted // width).tolist():
            mask = np.zeros(n_analyses, dtype=bool)
            mine = wanted[wanted // width == group]
            mask[mine] = True
            kept = tuple(
                None if table is None else _kept_entries(table, mask, n_analyses)
                for table in tables
            )
            _write_whole(f"{stem}.{group}", kept)
        _write_whole(f"{stem}.kept", None)

    def close(self) -> None:
        shutil.rmtree(self._directory, ignore_errors=True)

    def __enter__(self) -> KeptExceptions:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _write_whole(path: str, value: Any) -> None:
    """`value` pickled to `path`, written under another name and renamed into place."""
    partial = f"{path}.{os.getpid()}"
    with open(partial, "wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(partial, path)


def _joined(tables: list[Any]) -> Any:
    """Several groups' entries of one band as one table, in flat-position order; None
    where the plane has no table."""
    if not tables or tables[0] is None:
        return None
    if len(tables) == 1:
        return tables[0]
    index = np.concatenate([t.index for t in tables])
    value = np.concatenate([t.value for t in tables])
    order = np.argsort(index, kind="stable")
    return SparseExactTable(index=index[order], value=value[order])


def _kept_entries(table: SparseExactTable, mask: np.ndarray, n_analyses: int) -> Any:
    """`table`'s entries in the columns `mask` holds, as a table of its own type."""
    keep = mask[table.index % n_analyses]
    return SparseExactTable(index=table.index[keep], value=table.value[keep])


def _decoded_groups(
    reader: DenseGridReader,
    run: list[tuple[int, int, list[int]]],
    band: tuple[int, int],
    raws: tuple[Any, Any, Any],
    shared: tuple[Any, Any, Any, Any],
) -> Iterator[dict[int, Column]]:
    """Each group of `run`, decoded from the run's raw windows `raws`, one group at a time."""
    r0, r1 = band
    raw_z, raw_se, raw_eaf = raws
    exceptions, se_exceptions, baseline, reference = shared
    eaf = reader._eaf
    for first, stop, cols in run:
        c1 = min(stop, reader.n_analyses)
        at = np.asarray(cols, dtype=np.int64)
        z = reader._z.window(r0, r1, first, c1, at, raw=raw_z)
        read = eaf.read_window(
            r0, r1, first, c1, at, want_imputed=True,
            exceptions=exceptions, baseline=baseline, reference=reference, raw=raw_eaf,
        )
        se = reader._se.window(
            r0, r1, first, c1, at, eaf=read.values, exceptions=se_exceptions, raw=raw_se
        )
        z_by, se_by, eaf_by = (by_column(block) for block in (z, se, read.values))
        flags_by = None if read.imputed is None else by_column(read.imputed)
        out: dict[int, Column] = {}
        for j, col in enumerate(cols):
            out[col] = Column(
                z_by[j], se_by[j], eaf_by[j], None if flags_by is None else flags_by[j]
            )
        yield out


#: Rows a band's block is turned column-major by at a time (`by_column`): a slab of them, in
#: every column of a chunk column group, stays in cache while it is written out.
_TRANSPOSE_ROWS = 512


def by_column(block: Any) -> np.ndarray:
    """`block` (rows by columns) as columns by rows, each column one contiguous row of the
    result: copied a slab of `_TRANSPOSE_ROWS` rows at a time. A column copied out of a
    row-major block alone touches a cache line an element (56% of a hold's worker on the
    splice's staged release, opengwasdb#599); a slab's lines are each read once."""
    block = np.asarray(block)
    out = np.empty(block.shape[::-1], dtype=block.dtype)
    for r in range(0, block.shape[0], _TRANSPOSE_ROWS):
        out[:, r : r + _TRANSPOSE_ROWS] = block[r : r + _TRANSPOSE_ROWS].T
    return out


def read_columns(
    reader: DenseGridReader,
    cols: Sequence[int],
    *,
    workers: int | None = None,
    exceptions: KeptExceptions | None = None,
) -> HeldColumns:
    """Each of `cols`, every row, decoded: by band and chunk column group (module docstring),
    each chunk of each plane read once, on `banded.worker_count(workers)` processes. Each
    band is written into its place as it comes (`HeldColumns`): in memory, or on disk where
    the columns exceed `HELD_BYTES`. Each band's exceptions are `exceptions`' where a walk
    keeps them, which must keep every one of `cols`. The caller closes what it is given."""
    wanted = sorted({int(c) for c in cols})
    if exceptions is not None and not exceptions.cols.issuperset(wanted):
        raise ValueError("a hold reads columns whose exceptions the walk does not keep")
    n_rows = reader.n_variants
    held = HeldColumns(n_rows, wanted)
    if not wanted:
        return held
    width = int(reader._z.array.chunks[1])
    groups = chunk_groups(wanted, width)
    bands = bands_of(n_rows, row_unit(reader._z.array))
    _fill(held, partial(_band_groups, reader, groups, kept=exceptions), bands, workers)
    return held


def _bound(
    read: Callable[[Any, Any, tuple[int, int]], Any], reader: Any, groups: Any
) -> Callable[[tuple[int, int]], Any]:
    def at(band: tuple[int, int]) -> Any:
        return read(reader, groups, band)

    return at


def _fill(
    held: _Held[Any],
    parts: Callable[[tuple[int, int]], Iterator[dict[int, Any]]],
    bands: list[tuple[int, int]],
    workers: int | None,
) -> None:
    """`held` filled band by band, each band in its place, then checked whole (`finished`).
    `parts` reads a band's columns a chunk column group at a time.

    The first band is read here: it says each plane's dtype, and whether the planes spill.
    Spilled, each other band is written into the files by the worker that read it, group by
    group as it reads them (`_Held.write`), and only the cells it wrote come back: a band's
    decoded columns never cross a pipe, which the parent would read a page at a time (47 s
    of a 62-column hold on the splice's staged release, opengwas/opengwasdb#599), and a
    worker holds one group's columns of its band, however many columns the hold holds. Held
    in memory, each band is sent back whole and put in place. `held` is closed if the read
    fails."""

    def read(band: tuple[int, int]) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for part in parts(band):
            out.update(part)
        return out

    try:
        if bands:
            held.put(bands[0][0], read(bands[0]))
        rest = bands[1:]
        if held.spilled:

            def write(band: tuple[int, int]) -> dict[str, int]:
                written: dict[str, int] = {}
                for part in parts(band):
                    for name, cells in held.write(band[0], part).items():
                        written[name] = written.get(name, 0) + cells
                return written

            for _, written in pooled(write, rest, workers):
                held.count(written)
        else:
            for band, found in pooled(read, rest, workers):
                held.put(band[0], found)
        held.finished()
    except BaseException:
        held.close()
        raise


# ── held columns, in memory or on disk ───────────────────────────────────────


#: Bytes of decoded columns a hold keeps in memory: a request whose columns exceed it is
#: written to disk band by band as it is read, and each column read back alone when it is
#: asked. The splice's Increment asks 435 Analyses of 24.4 M rows, 138 GB decoded; a walk of
#: OGS-00011 asks 8 of 13.7 M, 1.4 GB, and holds them in memory (opengwas/opengwasdb#599).
#: Spilled columns go to `tempfile.gettempdir()` (``TMPDIR``), in a directory of their own
#: that the hold removes when it ends.
HELD_BYTES = 4 << 30


#: Bytes a decoded cell of a held column takes, at most: Z, SE and EAF (`float32` each), the
#: mask (one byte) and a `variant_level` Analysis's `n` (`uint32`).
COLUMN_ROW_BYTES = 4 + 4 + 4 + 1 + 4

#: Bytes of decoded columns one hold may write to disk (``TMPDIR``): what its answers read
#: back while the page cache still holds it. The splice's Increment asks 435 Analyses of
#: 24.4 M rows whole, 180 GB: held in one pass, its answers read their columns back from disk,
#: 2,778 s a walk against 1,539 s in batches of 64 columns (opengwas/opengwasdb#599).
SPILL_BYTES = 32 << 30


def hold_batch_columns(reader: DenseGridReader) -> int:
    """The most columns one hold reads together (a walk's batch, `digests._walk`): as many as
    spill within `SPILL_BYTES`. A hold's memory does not bound it: one held in memory is
    within `HELD_BYTES` whole, and a spilled one's workers each hold one chunk column group
    of their band (`_fill`). At least one. On the splice's staged release that is 82
    columns, where its Increment asks 435 whole; a walk of OGS-00011 asks 8."""
    return max(1, SPILL_BYTES // (reader.n_variants * COLUMN_ROW_BYTES))


class _Planes:
    """Named planes of whole columns, one block a plane, each column every row: in memory
    (`np.empty`, its bands written into place), or in a file a plane, laid out column by
    column. Made on the first band, which says each plane's dtype; spilled where the planes
    of every column would exceed `HELD_BYTES`."""

    def __init__(self, n_rows: int, cols: Sequence[int]) -> None:
        self.n_rows = n_rows
        self.cols = list(cols)
        self._at = {col: j for j, col in enumerate(self.cols)}
        self._written: dict[str, int] = {}
        self._memory: dict[str, np.ndarray] = {}
        self._files: dict[str, tuple[BinaryIO, np.dtype[Any]]] = {}
        self._dir: str | None = None
        self.names: tuple[str, ...] | None = None

    @property
    def held_bytes(self) -> int:
        """The bytes held in memory: none when spilled."""
        return sum(block.nbytes for block in self._memory.values())

    @property
    def spilled(self) -> bool:
        return self._dir is not None

    def _make(self, first: dict[str, np.ndarray]) -> None:
        self.names = tuple(first)
        cells = self.n_rows * len(self.cols)
        if cells * sum(values.dtype.itemsize for values in first.values()) > HELD_BYTES:
            self._dir = tempfile.mkdtemp(prefix="ogquery-held-")
            for name, values in first.items():
                handle = open(os.path.join(self._dir, name), "w+b", buffering=0)  # noqa: SIM115
                self._files[name] = (handle, values.dtype)
        else:
            for name, values in first.items():
                self._memory[name] = np.empty((len(self.cols), self.n_rows), dtype=values.dtype)
        self._written = dict.fromkeys(first, 0)

    def put(self, col: int, r0: int, planes: dict[str, np.ndarray]) -> None:
        """Rows `r0`... of column `col` of each plane."""
        self.count(self.write(col, r0, planes))

    def write(self, col: int, r0: int, planes: dict[str, np.ndarray]) -> dict[str, int]:
        """`put`, uncounted: the cells written of each plane, for `count`. A spilled plane is
        written at its offset (`_write_at`), so a forked worker writes its band into the
        parent's files itself, and the parent counts what it says it wrote."""
        if self.names is None:
            self._make(planes)
        if tuple(planes) != self.names:
            raise RuntimeError(f"a band holds planes {tuple(planes)}, another {self.names}")
        j = self._at[col]
        for name, values in planes.items():
            if name in self._memory:
                self._memory[name][j, r0 : r0 + len(values)] = values
            else:
                handle, dtype = self._files[name]
                _write_at(
                    handle,
                    np.ascontiguousarray(values, dtype=dtype),
                    (j * self.n_rows + r0) * dtype.itemsize,
                )
        return {name: len(values) for name, values in planes.items()}

    def count(self, written: Mapping[str, int]) -> None:
        """Cells `write` wrote, of each plane."""
        for name, cells in written.items():
            self._written[name] += cells

    def finished(self) -> None:
        """Every row of every column written, or the read is refused."""
        want = self.n_rows * len(self.cols)
        for name, count in self._written.items():
            if count != want:
                raise RuntimeError(
                    f"a whole-column read wrote {count} cells of {name}, not {want}"
                )

    def column(self, name: str, col: int) -> np.ndarray:
        """Column `col` of plane `name`, every row: a view of the block, or read from disk
        into an array of its own."""
        j = self._at[col]
        if name in self._memory:
            block: np.ndarray = self._memory[name][j]
            return block
        handle, dtype = self._files[name]
        out = np.empty(self.n_rows, dtype=dtype)
        _read_at(handle, out, j * self.n_rows * dtype.itemsize)
        return out

    def gather(self, name: str, col: int, rows: np.ndarray) -> np.ndarray:
        """`rows` of column `col` of plane `name`: indexed in memory, or, spilled, read from
        the file's pages that hold them alone, never the column whole."""
        j = self._at[col]
        if name in self._memory:
            gathered: np.ndarray = self._memory[name][j][rows]
            return gathered
        handle, dtype = self._files[name]
        pages = np.memmap(
            handle.name, dtype=dtype, mode="r", offset=j * self.n_rows * dtype.itemsize,
            shape=(self.n_rows,),
        )
        try:
            return np.array(pages[np.asarray(rows, dtype=np.int64)])
        finally:
            del pages

    def close(self) -> None:
        """Let go of every plane, and remove the files."""
        self._memory = {}
        for handle, _ in self._files.values():
            handle.close()
        self._files = {}
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None


def _write_at(handle: BinaryIO, values: np.ndarray, offset: int) -> None:
    """`values` written at `offset`: by position (`os.pwrite`), which moves no file offset a
    forked process shares; seeking where there is none (a platform without `fork`, where
    one process writes)."""
    view = memoryview(values).cast("B")
    while view:
        if hasattr(os, "pwrite"):
            done = os.pwrite(handle.fileno(), view, offset)
        else:  # pragma: no cover - Windows
            handle.seek(offset)
            done = handle.write(view) or 0
        view, offset = view[done:], offset + done


def _read_at(handle: BinaryIO, out: np.ndarray, offset: int) -> None:
    """`out` filled from `offset`, by position (`os.preadv`) as `_write_at` writes."""
    view = memoryview(out).cast("B")
    while view:
        if hasattr(os, "preadv"):
            done = os.preadv(handle.fileno(), [view], offset)
        else:  # pragma: no cover - Windows
            handle.seek(offset)
            done = handle.readinto(view) or 0  # type: ignore[attr-defined]
        if not done:
            raise RuntimeError("a held column's file ends before the column")
        view, offset = view[done:], offset + done


class _Held(Mapping[int, _T]):
    """Whole columns by number, held (`_Planes`) until `close`."""

    def __init__(self, n_rows: int, cols: Sequence[int]) -> None:
        self._planes = _Planes(n_rows, cols)

    @property
    def held_bytes(self) -> int:
        """The bytes held in memory: none when the columns are on disk."""
        return self._planes.held_bytes

    @property
    def spilled(self) -> bool:
        """Whether the columns are on disk."""
        return self._planes.spilled

    def finished(self) -> None:
        self._planes.finished()

    def _planes_of(self, found: Any) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        raise NotImplementedError

    def put(self, r0: int, found: Any) -> None:
        """A band's columns, from row `r0`, each in its place."""
        for col, planes in self._planes_of(found):
            self._planes.put(col, r0, planes)

    def write(self, r0: int, found: Any) -> dict[str, int]:
        """`put`, uncounted (`_Planes.write`): what a forked worker writes of a spilled hold."""
        written: dict[str, int] = {}
        for col, planes in self._planes_of(found):
            for name, cells in self._planes.write(col, r0, planes).items():
                written[name] = written.get(name, 0) + cells
        return written

    def count(self, written: Mapping[str, int]) -> None:
        self._planes.count(written)

    def close(self) -> None:
        self._planes.close()

    def __enter__(self) -> _Held[_T]:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[int]:
        return iter(self._planes.cols)

    def __len__(self) -> int:
        return len(self._planes.cols)

    def __contains__(self, col: object) -> bool:
        return col in self._planes._at


class HeldColumns(_Held[Column]):
    """`read_columns`' Analyses, each assembled as a `Column` when it is asked."""

    def _planes_of(self, found: dict[int, Column]) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        for col, part in found.items():
            planes = {"z": part.z, "se": part.se, "eaf": part.eaf}
            if part.flags is not None:
                planes["flags"] = np.asarray(part.flags)
            yield col, planes

    def __getitem__(self, col: int) -> Column:
        if col not in self:
            raise KeyError(col)
        planes = self._planes
        flags = planes.column("flags", col) if "flags" in (planes.names or ()) else None
        return Column(
            planes.column("z", col), planes.column("se", col), planes.column("eaf", col), flags
        )


class HeldCodes(_Held[np.ndarray]):
    """`read_n_columns`' raw `n` codes, each column read when it is asked."""

    def _planes_of(
        self, found: dict[int, np.ndarray]
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        for col, codes in found.items():
            yield col, {"n": codes}

    def __getitem__(self, col: int) -> np.ndarray:
        if col not in self:
            raise KeyError(col)
        return self._planes.column("n", col)

    def gather(self, col: int, rows: np.ndarray) -> np.ndarray:
        """`rows` of column `col`'s codes alone (`_Planes.gather`): what a question that
        wants some rows of a held Analysis reads, never the column whole."""
        if col not in self:
            raise KeyError(col)
        return self._planes.gather("n", col, rows)


# ── n ────────────────────────────────────────────────────────────────────────


def _band_n(
    array: Any, groups: list[tuple[int, int, list[int]]], band: tuple[int, int]
) -> Iterator[dict[int, np.ndarray]]:
    """The `n` codes of rows `band` of each wanted column, a chunk column group at a time."""
    r0, r1 = band
    n_cols = int(array.shape[1])
    for c0, c1, run in shard_runs(array, groups, n_cols):
        block = np.asarray(array[r0:r1, c0:c1])
        for _, _, cols in run:
            # The group's wanted columns alone turned column-major: a hold wants a few of
            # the `n` grid's columns, and a run of its groups spans hundreds.
            wanted = by_column(block[:, np.asarray(cols, dtype=np.int64) - c0])
            yield {col: wanted[j] for j, col in enumerate(cols)}


def read_n_columns(
    n_grid: DenseNGrid, cols: Sequence[int], *, workers: int | None = None
) -> HeldCodes:
    """The raw codes of the `n` grid's columns `cols` (its own column numbers, not
    Analyses), every row: by band and chunk column group, each chunk read once, each band
    written into its place as it comes (`HeldCodes`). The caller closes what it is given."""
    wanted = sorted({int(c) for c in cols})
    array = n_grid._array
    held = HeldCodes(int(array.shape[0]), wanted)
    if not wanted:
        return held
    groups = chunk_groups(wanted, int(array.chunks[1]))
    bands = bands_of(int(array.shape[0]), row_unit(array))
    _fill(held, _bound(_band_n, array, groups), bands, workers)
    return held


def _band_cells(
    array: Any, rows: np.ndarray, cols: np.ndarray, width: int, band: tuple[int, int]
) -> np.ndarray:
    """The codes of the cells of `rows` (sorted) and `cols` that fall in rows `band`, in their
    order: each chunk column group holding one read once, as a window of the band, a shard's
    adjacent groups in one read (`shard_runs`)."""
    r0, r1 = band
    lo, hi = np.searchsorted(rows, [r0, r1], side="left")
    at_rows, at_cols = rows[lo:hi], cols[lo:hi]
    out = np.empty(len(at_rows), dtype=array.dtype)
    groups = at_cols // width
    n_cols = int(array.shape[1])
    wanted: list[tuple[int, int, list[int]]] = [
        (g * width, g * width + width, []) for g in np.unique(groups).tolist()
    ]
    for c0, c1, _ in shard_runs(array, wanted, n_cols):
        mine = np.flatnonzero((at_cols >= c0) & (at_cols < c1))
        block = np.asarray(array[r0:r1, c0:c1])
        out[mine] = block[at_rows[mine] - r0, at_cols[mine] - c0]
    return out


def read_n_cells(
    n_grid: DenseNGrid, rows: np.ndarray, cols: np.ndarray, *, workers: int | None = None
) -> np.ndarray:
    """The raw codes of the `n` grid's cells ``(rows[i], cols[i])`` (its own column numbers),
    in their order: by band, each chunk column group of a band holding a cell read once, the
    bands on `banded.worker_count(workers)` processes. For a wide scatter of many cells -- a
    whole-release top-hit answer's -- in place of a coordinate read."""
    array = n_grid._array
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    sorted_rows, sorted_cols = rows[order], cols[order]
    step = row_unit(array)
    held = np.unique(sorted_rows // step)
    bands = [(int(b) * step, min((int(b) + 1) * step, int(array.shape[0]))) for b in held]
    width = int(array.chunks[1])

    def read(band: tuple[int, int]) -> np.ndarray:
        return _band_cells(array, sorted_rows, sorted_cols, width, band)

    out = np.empty(len(rows), dtype=array.dtype)
    for band, codes in pooled(read, bands, workers):
        lo, hi = np.searchsorted(sorted_rows, list(band), side="left")
        out[order[lo:hi]] = codes
    return out


# ── held reads ───────────────────────────────────────────────────────────────


class Holding:
    """What `holding` holds: `release_planes` lets the planes' columns go before the block
    ends, keeping the `n` columns for the questions after it (a walk's top hits)."""

    def __init__(self, reader: DenseGridReader, planes: ExitStack) -> None:
        self._reader, self._planes = reader, planes

    def release_planes(self) -> None:
        self._reader.release()
        self._planes.close()


@contextmanager
def holding(
    reader: DenseGridReader,
    cols: Sequence[int],
    n_grid: DenseNGrid | None = None,
    n_cols: Sequence[int] = (),
    *,
    workers: int | None = None,
    exceptions: KeptExceptions | None = None,
) -> Iterator[Holding]:
    """`reader` answering each of `cols` from one grouped read (`read_columns`), and `n_grid`
    each of its columns `n_cols` (`read_n_columns`), until the block ends: what a walk that
    asks several whole Analyses, each Observed-Only and not, holds while it asks them. The
    planes may be let go sooner (`Holding.release_planes`)."""
    with ExitStack() as held:
        planes = held.enter_context(ExitStack())
        columns = planes.enter_context(
            read_columns(reader, cols, workers=workers, exceptions=exceptions)
        )
        codes = None
        if n_grid is not None:
            codes = held.enter_context(read_n_columns(n_grid, n_cols, workers=workers))
        reader.hold(columns)
        if n_grid is not None and codes is not None:
            n_grid.hold(codes)
        try:
            yield Holding(reader, planes)
        finally:
            reader.release()
            if n_grid is not None:
                n_grid.release()


def holding_analyses(
    q: Any,
    analysis_ids: Sequence[str],
    *,
    workers: int | None = None,
    exceptions: KeptExceptions | None = None,
) -> AbstractContextManager[Holding | None]:
    """`holding` for a query facade asked `analysis_ids` whole: its Dense grid -- a Dense
    release's, or a Hybrid's Dense Component's -- holding their columns, and its `n` grid the
    columns of those of them that are `variant_level`. An Analysis the release does not hold
    is left to refuse when asked; a facade with no Dense grid (a Ragged release, or an adapter
    that is no Store Reader facade) holds nothing, and is asked as it is.

    Holding changes how a column is read, never what it answers: every answer is still the
    facade's own, from the same decoded values (`DenseGridReader._analysis`)."""
    from ogquery.associations.dense import DenseGridReader

    dense = getattr(q, "_dense", None)
    reader = getattr(dense if dense is not None else q, "_grid", None)
    analyses = getattr(q, "_analyses", None)
    if not isinstance(reader, DenseGridReader) or analyses is None:
        return nullcontext()
    from ogquery.analyses import UnknownAnalysisError

    cols: list[int] = []
    for analysis_id in dict.fromkeys(analysis_ids):
        try:
            cols.append(analyses.require_index(analysis_id))
        except UnknownAnalysisError:
            continue
    cols.sort()
    n_grid = getattr(q, "_n_grid", None)
    level = getattr(q, "_variant_level", None)
    n_cols: list[int] = []
    if n_grid is not None and level is not None and cols:
        flagged = np.asarray([c for c in cols if bool(level[c])], dtype=np.int64)
        n_cols = [int(c) for c in n_grid.columns_of(flagged) if c >= 0]
    return holding(reader, cols, n_grid, n_cols, workers=workers, exceptions=exceptions)
