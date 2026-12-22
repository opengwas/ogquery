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

**Parallel by default.** The bands are independent, and decoding is CPU-bound: they are read
on `banded.DEFAULT_WORKERS` forked processes (`ogquery.banded`), each band's columns sent back
and put in place, so the result does not depend on the order the bands finish in.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ogquery import banded
from ogquery.banded import bands_of, forkable, pooled, row_unit

if TYPE_CHECKING:
    from ogquery.associations.dense import DenseGridReader
    from ogquery.associations.dense_n import DenseNGrid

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


def reads_in_parallel(reader: DenseGridReader, workers: int | None = None) -> bool:
    """Whether `read_columns` reads `reader`'s bands on several processes."""
    n_bands = -(-reader.n_variants // row_unit(reader._z.array))
    return forkable(banded.DEFAULT_WORKERS if workers is None else workers, n_bands)


# ── Z, EAF, SE and the mask ──────────────────────────────────────────────────


def _band_columns(
    reader: DenseGridReader, groups: list[tuple[int, int, list[int]]], band: tuple[int, int]
) -> dict[int, Column]:
    """Rows `band` of each wanted column: one read of each group's window of each plane, the
    band's EAF exceptions, baseline and reference read once for all of them."""
    r0, r1 = band
    n_analyses = reader.n_analyses
    eaf = reader._eaf
    exceptions = eaf.exceptions_between(r0 * n_analyses, r1 * n_analyses)
    baseline, reference = eaf.band_baseline(r0, r1)
    out: dict[int, Column] = {}
    for first, stop, cols in groups:
        c1 = min(stop, n_analyses)
        at = np.asarray(cols, dtype=np.int64)
        z = reader._z.window(r0, r1, first, c1, at)
        read = eaf.read_window(
            r0, r1, first, c1, at, want_imputed=True,
            exceptions=exceptions, baseline=baseline, reference=reference,
        )
        se = reader._se.window(r0, r1, first, c1, at, eaf=read.values)
        values = np.asarray(read.values)
        for j, col in enumerate(cols):
            out[col] = Column(
                np.ascontiguousarray(z[:, j]),
                np.ascontiguousarray(se[:, j]),
                np.ascontiguousarray(values[:, j]),
                None if read.imputed is None else np.ascontiguousarray(read.imputed[:, j]),
            )
    return out


def read_columns(
    reader: DenseGridReader, cols: Sequence[int], *, workers: int | None = None
) -> dict[int, Column]:
    """Each of `cols`, every row, decoded: by band and chunk column group (module docstring),
    each chunk of each plane read once, on `workers` processes (`banded.DEFAULT_WORKERS`)."""
    wanted = sorted({int(c) for c in cols})
    if not wanted:
        return {}
    n_rows = reader.n_variants
    width = int(reader._z.array.chunks[1])
    groups = chunk_groups(wanted, width)
    bands = bands_of(n_rows, row_unit(reader._z.array))
    parts: dict[int, list[Column]] = {col: [] for col in wanted}
    read = _bound(_band_columns, reader, groups)
    for _, found in pooled(read, bands, banded.DEFAULT_WORKERS if workers is None else workers):
        for col, part in found.items():
            parts[col].append(part)
    return {col: _joined(pieces, n_rows) for col, pieces in parts.items()}


def _bound(
    read: Callable[[Any, Any, tuple[int, int]], Any], reader: Any, groups: Any
) -> Callable[[tuple[int, int]], Any]:
    def at(band: tuple[int, int]) -> Any:
        return read(reader, groups, band)

    return at


def _joined(pieces: list[Column], n_rows: int) -> Column:
    if not pieces:
        empty = np.empty(0, dtype=np.float32)
        return Column(empty, empty, empty, None)
    masks = [p.flags for p in pieces if p.flags is not None]
    flags = np.concatenate(masks) if masks else None
    out = Column(
        np.concatenate([p.z for p in pieces]),
        np.concatenate([p.se for p in pieces]),
        np.concatenate([p.eaf for p in pieces]),
        flags,
    )
    if len(out.z) != n_rows:
        raise RuntimeError(f"a whole-column read holds {len(out.z)} rows, not {n_rows}")
    return out


# ── n ────────────────────────────────────────────────────────────────────────


def _band_n(array: Any, groups: list[tuple[int, int, list[int]]], band: tuple[int, int]) -> Any:
    r0, r1 = band
    n_cols = int(array.shape[1])
    out: dict[int, np.ndarray] = {}
    for first, stop, cols in groups:
        block = np.asarray(array[r0:r1, first : min(stop, n_cols)])
        for col in cols:
            out[col] = np.ascontiguousarray(block[:, col - first])
    return out


def read_n_columns(
    n_grid: DenseNGrid, cols: Sequence[int], *, workers: int | None = None
) -> dict[int, np.ndarray]:
    """The raw codes of the `n` grid's columns `cols` (its own column numbers, not
    Analyses), every row: by band and chunk column group, each chunk read once."""
    wanted = sorted({int(c) for c in cols})
    if not wanted:
        return {}
    array = n_grid._array
    groups = chunk_groups(wanted, int(array.chunks[1]))
    bands = bands_of(int(array.shape[0]), row_unit(array))
    parts: dict[int, list[np.ndarray]] = {col: [] for col in wanted}
    read = _bound(_band_n, array, groups)
    for _, found in pooled(read, bands, banded.DEFAULT_WORKERS if workers is None else workers):
        for col, codes in found.items():
            parts[col].append(codes)
    return {col: np.concatenate(pieces) for col, pieces in parts.items()}


#: Cells below which a scattered `n` read is one coordinate read (`DenseNGrid.read`): above
#: it, `read_n_cells` reads them by band, as zarr's coordinate read decodes and scatters each
#: chunk's cells one chunk at a time, in one process (75 s for a 110 M-row top-hit answer on
#: OGS-00011, opengwas/opengwasdb#599).
BANDED_CELLS = 1 << 16


def _band_cells(
    array: Any, rows: np.ndarray, cols: np.ndarray, width: int, band: tuple[int, int]
) -> np.ndarray:
    """The codes of the cells of `rows` (sorted) and `cols` that fall in rows `band`, in their
    order: each chunk column group holding one read once, as a window of the band."""
    r0, r1 = band
    lo, hi = np.searchsorted(rows, [r0, r1], side="left")
    at_rows, at_cols = rows[lo:hi], cols[lo:hi]
    out = np.empty(len(at_rows), dtype=array.dtype)
    groups = at_cols // width
    n_cols = int(array.shape[1])
    for group in np.unique(groups).tolist():
        mine = np.flatnonzero(groups == group)
        first = group * width
        block = np.asarray(array[r0:r1, first : min(first + width, n_cols)])
        out[mine] = block[at_rows[mine] - r0, at_cols[mine] - first]
    return out


def read_n_cells(
    n_grid: DenseNGrid, rows: np.ndarray, cols: np.ndarray, *, workers: int | None = None
) -> np.ndarray:
    """The raw codes of the `n` grid's cells ``(rows[i], cols[i])`` (its own column numbers),
    in their order: by band, each chunk column group of a band holding a cell read once, the
    bands on `workers` processes (`banded.DEFAULT_WORKERS`). For a wide scatter of many cells -- a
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
    for band, codes in pooled(read, bands, banded.DEFAULT_WORKERS if workers is None else workers):
        lo, hi = np.searchsorted(sorted_rows, list(band), side="left")
        out[order[lo:hi]] = codes
    return out


# ── held reads ───────────────────────────────────────────────────────────────


@contextmanager
def holding(
    reader: DenseGridReader,
    cols: Sequence[int],
    n_grid: DenseNGrid | None = None,
    n_cols: Sequence[int] = (),
    *,
    workers: int | None = None,
) -> Iterator[None]:
    """`reader` answering each of `cols` from one grouped read (`read_columns`), and `n_grid`
    each of its columns `n_cols` (`read_n_columns`), until the block ends: what a walk that
    asks several whole Analyses, each Observed-Only and not, holds while it asks them."""
    reader.hold(read_columns(reader, cols, workers=workers))
    if n_grid is not None:
        n_grid.hold(read_n_columns(n_grid, n_cols, workers=workers))
    try:
        yield
    finally:
        reader.release()
        if n_grid is not None:
            n_grid.release()


def holding_analyses(
    q: Any, analysis_ids: Sequence[str], *, workers: int | None = None
) -> AbstractContextManager[None]:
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
    return holding(reader, cols, n_grid, n_cols, workers=workers)
