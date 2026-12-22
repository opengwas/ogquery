"""A Dense component's per-variant N grid, read (opengwasdb ADR 0117, ADR 0006).

`DenseNGrid` answers the stored N of elementwise (variant, Analysis) cells of
`variant_level` Analyses, NaN where none is stored, reading only those Analyses' columns of
the `n` grid (`encoding.n_grid`), never a whole row. A Hybrid's Overflow rows are read from
its sequence's `n` plane by the sequence's own reader (`RaggedCSRReader.pair_positions`,
`n_at`). Neither decides what a row's `n` is: `Associations.with_n` does, once per answer.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

from ogquery import banded
from ogquery.associations.dense_columns import read_n_cells
from ogquery.encoding.codec import decode_sample_sizes
from ogquery.encoding.plan import N_GRID_ARRAY, N_MISSING, NGridEncoding

#: A cross of the cells' distinct rows and columns is read whole (`oindex`) when it holds no
#: more than this many times the cells; a scatter wider than that is read point by point.
_CROSS_FACTOR = 4

class KeptN:
    """The `n` each read gave, by the reader that read it (a Dense grid, a Hybrid's Overflow
    sequence), sorted by cell: a later read whose every cell one of them holds is answered
    from it. What a walk's top-hit questions share, so a tier's cells are read once for both
    flags and each Analysis's slice, in both components, however few (opengwasdb#599)."""

    def __init__(self) -> None:
        self._by_reader: dict[object, list[tuple[np.ndarray, np.ndarray]]] = {}

    def find(self, reader: object, cells: np.ndarray) -> np.ndarray | None:
        """What was read of `cells` (each a cell's one int64 key), or None where no read
        kept holds them all."""
        for keys, codes in self._by_reader.get(reader, []):
            slot = np.searchsorted(keys, cells)
            inside = slot < len(keys)
            if inside.all() and np.array_equal(keys[slot], cells):
                found: np.ndarray = codes[slot]
                return found
        return None

    def keep(self, reader: object, cells: np.ndarray, codes: np.ndarray) -> None:
        keys, first = np.unique(cells, return_index=True)
        self._by_reader.setdefault(reader, []).append((keys, np.asarray(codes)[first]))

    def clear(self) -> None:
        self._by_reader.clear()


_KEPT: ContextVar[KeptN | None] = ContextVar("ogquery_kept_n", default=None)


def kept_n() -> KeptN | None:
    """The `KeptN` of the enclosing `keeping_n` block, if any."""
    return _KEPT.get()


@contextmanager
def keeping_n(kept: KeptN) -> Iterator[None]:
    """Every read of stored N in the block (`DenseNGrid.read`, a Hybrid's Overflow) answered
    from `kept` where it can, and kept there where it reads."""
    token = _KEPT.set(kept)
    try:
        yield
    finally:
        _KEPT.reset(token)


class DenseNGrid:
    """A Dense component's `n` grid: `[n_variants x k]`, column `j` the Analysis
    `n_grid.analysis_index[j]` (spec §6a). Opened only where the plan declares it; a
    declared grid that is absent, or not `n_variants` by `k` `uint32`, is refused on opening.
    """

    def __init__(self, group: Any, n_grid: NGridEncoding, n_variants: int, *, source: str):
        self._source = source
        if N_GRID_ARRAY not in group:
            raise ValueError(
                f"{source}: the manifest declares an n grid (encoding.n_grid) but the "
                f"component carries no {N_GRID_ARRAY} array (ADR 0117)"
            )
        self._array = group[N_GRID_ARRAY]
        want = (int(n_variants), len(n_grid.analysis_index))
        if tuple(self._array.shape) != want:
            raise ValueError(
                f"{source}: the n grid has shape {tuple(self._array.shape)}, not {want} "
                "(n_variants by one column per Analysis encoding.n_grid names)"
            )
        if self._array.dtype != np.uint32:
            raise ValueError(f"{source}: the n grid is {self._array.dtype}, not uint32")
        # An unwritten chunk reads as the fill value: any other than N_MISSING would hand a
        # cell the builder never wrote a count it never had (spec §6a).
        if int(self._array.fill_value) != N_MISSING:
            raise ValueError(
                f"{source}: the n grid has fill_value {self._array.fill_value}, not N_MISSING "
                f"({N_MISSING}), so an unwritten cell would read as a count (spec §6a)"
            )
        self._columns = np.asarray(n_grid.analysis_index, dtype=np.int64)
        #: Whole columns' raw codes read together (`hold`), by the grid's column number.
        self._held: Mapping[int, np.ndarray] = {}

    def hold(self, codes: Mapping[int, np.ndarray]) -> None:
        """Answer cells of each column of `codes` (`dense_columns.read_n_columns`, raw codes
        by the grid's column number) from them until `release`, decoded as a read's are."""
        self._held = codes

    def release(self) -> None:
        """Forget every held column."""
        self._held = {}

    def columns_of(self, analyses: np.ndarray) -> np.ndarray:
        """The grid's column of each of `analyses`, -1 for one it holds none for."""
        analyses = np.asarray(analyses, dtype=np.int64)
        at = np.searchsorted(self._columns, analyses)
        inside = at < len(self._columns)
        hit = np.zeros(len(analyses), dtype=bool)
        hit[inside] = self._columns[at[inside]] == analyses[inside]
        return np.where(hit, at, -1)

    @property
    def analysis_index(self) -> np.ndarray:
        """The Analysis each column holds, ascending."""
        return self._columns

    def read(self, rows: np.ndarray, analyses: np.ndarray) -> np.ndarray:
        """The stored N of the cells `(rows[i], analyses[i])`, each Analysis one the grid has
        a column for: a cross of their distinct rows and columns where it is compact, else
        the points alone. Reads only the columns named."""
        rows = np.asarray(rows, dtype=np.int64)
        analyses = np.asarray(analyses, dtype=np.int64)
        if len(rows) == 0:
            return np.empty(0, dtype=np.float64)
        cols = np.searchsorted(self._columns, analyses)
        inside = cols < len(self._columns)
        if not inside.all() or not np.array_equal(self._columns[cols], analyses):
            raise ValueError(f"{self._source}: an Analysis without a column of the n grid")
        ucols, at_col = np.unique(cols, return_inverse=True)
        if self._held and all(int(c) in self._held for c in ucols):
            codes = np.empty(len(rows), dtype=np.uint32)
            gather = getattr(self._held, "gather", None)
            for k, col in enumerate(ucols.tolist()):
                at = at_col == k
                # A held column's rows alone (`HeldCodes.gather`): never a spilled column
                # read whole for a question that wants some of its rows.
                codes[at] = (
                    gather(col, rows[at]) if gather is not None else self._held[col][rows[at]]
                )
            return decode_sample_sizes(codes, "uint32", source=self._source)
        kept = _KEPT.get()
        cells = rows * len(self._columns) + cols if kept is not None else None
        if kept is not None and cells is not None:
            found = kept.find(self, cells)
            if found is not None:
                return decode_sample_sizes(found, "uint32", source=self._source)
        codes = self._codes(rows, cols, ucols, at_col)
        if kept is not None and cells is not None:
            kept.keep(self, cells, codes)
        return decode_sample_sizes(codes, "uint32", source=self._source)

    def _codes(
        self, rows: np.ndarray, cols: np.ndarray, ucols: np.ndarray, at_col: np.ndarray
    ) -> np.ndarray:
        """The raw codes of the cells `(rows[i], cols[i])` (`read`), read from the store."""
        urows, at_row = np.unique(rows, return_inverse=True)
        if len(urows) * len(ucols) <= _CROSS_FACTOR * len(rows):
            span = int(urows[-1]) - int(urows[0]) + 1
            if span <= _CROSS_FACTOR * len(urows):
                lo = int(urows[0])
                block = self._array.oindex[slice(lo, lo + span), ucols]
                codes: np.ndarray = np.asarray(block)[urows[at_row] - lo, at_col]
                return codes
            crossed: np.ndarray = np.asarray(self._array.oindex[urows, ucols])[at_row, at_col]
            return crossed
        if len(rows) >= banded.BANDED_CELLS:
            scattered: np.ndarray = read_n_cells(self, rows, cols)
            return scattered
        return np.asarray(self._array.vindex[rows, cols])
