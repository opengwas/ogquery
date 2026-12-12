"""The stored per-variant N of a Dense or Hybrid release's cells (opengwasdb ADR 0117, ADR 0006).

Two readers, one per place a 0.4.0 release keeps a flagged Analysis's N, each answering the
same question -- the stored N of elementwise (variant, Analysis) cells, NaN where none is
stored -- for the cells of `variant_level` Analyses only:

- `DenseNGrid`, a Dense component's `n` grid (`encoding.n_grid`): one column per flagged
  Analysis, so a read touches only those columns, never a whole row;
- `OverflowN`, a Hybrid's Ragged Overflow `n` plane (the root's `encoding.n`), gathered at
  the cells' flat positions.

Neither decides what a row's `n` is: `Associations.with_n` does, once per answer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ogquery.encoding.plan import N_GRID_ARRAY, N_MISSING, NGridEncoding
from ogquery.guard import CellSpaces

#: A cross of the cells' distinct rows and columns is read whole (`oindex`) when it holds no
#: more than this many times the cells; a scatter wider than that is read point by point.
_CROSS_FACTOR = 4


def decode_n_codes(codes: np.ndarray, *, source: str) -> np.ndarray:
    """N codes as `float64` counts, NaN for `N_MISSING` (spec §6a); a code array that is not
    `uint32` is a damaged release, refused."""
    codes = np.asarray(codes)
    if codes.dtype != np.uint32:
        raise ValueError(f"{source}: n codes are {codes.dtype}, not the declared uint32")
    out = codes.astype(np.float64)
    out[codes == N_MISSING] = np.nan
    return out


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
        self._columns = np.asarray(n_grid.analysis_index, dtype=np.int64)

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
        urows, at_row = np.unique(rows, return_inverse=True)
        ucols, at_col = np.unique(cols, return_inverse=True)
        if len(urows) * len(ucols) <= _CROSS_FACTOR * len(rows):
            span = int(urows[-1]) - int(urows[0]) + 1
            if span <= _CROSS_FACTOR * len(urows):
                lo = int(urows[0])
                block = self._array.oindex[slice(lo, lo + span), ucols]
                codes = np.asarray(block)[urows[at_row] - lo, at_col]
            else:
                codes = np.asarray(self._array.oindex[urows, ucols])[at_row, at_col]
        else:
            codes = np.asarray(self._array.vindex[rows, cols])
        return decode_n_codes(codes, source=self._source)


class OverflowN:
    """A Hybrid's Ragged Overflow `n` plane, read at the cells' flat positions: their
    Analyses' segments are binary-searched (`RaggedCSRReader.pair_positions`) and the plane
    is gathered there. A cell the Overflow does not hold has no stored N (NaN)."""

    def __init__(self, structure: Any, group: Any, *, source: str):
        self._source = source
        self._structure = structure
        if "n" not in group:
            raise ValueError(
                f"{source}: the manifest declares an n plane but the Overflow carries no n "
                "array (ADR 0067)"
            )
        self._array = group["n"]
        length = int(structure.sequence_length)
        if tuple(self._array.shape) != (length,):
            raise ValueError(
                f"{source}: the n plane has shape {tuple(self._array.shape)}, not ({length},) "
                "(one code per row of the sequence)"
            )

    def read(self, rows: np.ndarray, analyses: np.ndarray, *, spaces: CellSpaces) -> np.ndarray:
        """The stored N of the cells `(rows[i], analyses[i])`, rows in the Overflow's
        (the Hybrid's shared) numbering."""
        out = np.full(len(rows), np.nan, dtype=np.float64)
        if len(rows) == 0:
            return out
        slots, positions = self._structure.pair_positions(
            np.asarray(rows), np.asarray(analyses), expect_spaces=spaces
        )
        if len(slots):
            unique, at = np.unique(positions, return_inverse=True)
            codes = np.asarray(self._array.oindex[unique])[at]
            out[slots] = decode_n_codes(codes, source=self._source)
        return out
