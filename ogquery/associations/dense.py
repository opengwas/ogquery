"""The Dense grid adapter: a Dense Store Release, or a Hybrid's Dense Component."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, NamedTuple

import numpy as np

from ogquery.associations.cells import Cells, require_within, window_region
from ogquery.associations.dense_columns import Column, read_columns, reads_in_parallel
from ogquery.associations.record import (
    Associations,
    Inspection,
    InvalidAssociations,
    State,
    Status,
    classify,
    mask_required,
    non_canonical,
    resolve_mask,
)
from ogquery.encoding.plan import StoreEncoding
from ogquery.encoding.planes import DenseEafPlane, DenseSePlane, DenseZPlane
from ogquery.enums import CompletionState
from ogquery.guard import CellSpaces, ReleaseIdentity, require_cells
from ogquery.manifest import ReleaseScope, group_release


class _Grid(NamedTuple):
    """One region decoded as a grid: `rows` × `cols`, or elementwise for pairs."""

    rows: np.ndarray
    cols: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    flags: np.ndarray | None
    #: Whether rows are emitted Analysis-major (columns outer).
    analysis_major: bool
    #: Whether `rows[i]` pairs with `cols[i]` rather than spanning a grid.
    elementwise: bool


def _contiguous(rows: np.ndarray) -> bool:
    """Whether `rows` is one ascending run, which reads as a band, not a block."""
    return bool(len(rows)) and int(rows[-1]) - int(rows[0]) + 1 == len(rows) and bool(
        np.all(np.diff(rows) == 1)
    )


class DenseGridReader:
    """Reads associations from a `n_variants × n_analyses` grid.

    A grid stores no association at a missing cell, so `read` returns the
    region's present cells (ADR 0020) -- except for `pairs`, which answers every
    cell it names. Each region is one read of each of Z, the imputed mask, EAF
    and SE, with the EAF read handed to SE decoding (#253).

    Z is read before the frequency plane. The order is measured, not cosmetic:
    reading EAF first made a one-variant PheWAS 23% slower on OGS-00016
    (44.2 ms against 35.9 ms, the same chunk reads in another order).
    """

    carries_n = False

    def __init__(
        self,
        group: Any,
        encoding: StoreEncoding,
        *,
        source: str,
        requires_mask: bool | None = None,
        identity: ReleaseIdentity | None = None,
        _scope: ReleaseScope | None = None,
    ) -> None:
        #: What the cells are numbered in, learned from the release whose manifest describes
        #: this group (`manifest.group_spaces`), never from a caller: the release's Analyses,
        #: and its own variant axis or, on a Hybrid's Dense Component, the Hybrid's panel rows.
        #: `identity=` only where no manifest is reachable.
        self.spaces, manifest = group_release(group, explicit=identity, _scope=_scope)
        self._group = group
        self._encoding = encoding
        self._source = source
        # Checked before any plane opens, so the refusal names the mask.
        required = mask_required(requires_mask, group.attrs.get("completion_state"), source)
        # What the release's manifest records settles it too: a caller's `requires_mask=False`
        # never lets a grid the manifest marks Reference-Completed read as observed.
        required = required or (
            manifest is not None
            and manifest.completion_state is CompletionState.REFERENCE_COMPLETED
        )
        #: Whether the mask is a 0.4.0 completed component's `r2_pred` codes, not 0.3.x's 0/1
        #: `imputed` flags: the release's format and completion state say, and the arrays
        #: must agree (`resolve_mask`); a caller cannot say.
        mask, self.scored = resolve_mask(
            group,
            required=required,
            format_version=None if manifest is None else manifest.format_version,
            source=source,
        )
        #: The array holding the mask (`imputed` or `r2_pred`), None for neither.
        self.mask_name = mask
        self.has_imputed = mask is not None
        self._z = DenseZPlane.open(group, encoding)
        self._se = DenseSePlane.open(group, encoding)
        # Opened on first use: a top-hit index carrying its decoded EAF must not
        # touch the much larger frequency plane.
        self._eaf_plane: DenseEafPlane | None = None
        #: Whole columns already read together (`hold`), by Analysis index.
        self._held: Mapping[int, Column] = {}

    @classmethod
    def open(
        cls,
        group: Any,
        encoding: StoreEncoding,
        *,
        source: str = "Dense grid",
        requires_mask: bool | None = None,
        identity: ReleaseIdentity | None = None,
        _scope: ReleaseScope | None = None,
    ) -> DenseGridReader:
        """A Reference-Completed grid without its imputed mask is refused rather than
        read as all-observed (spec §15). Whether the grid is completed is the
        group's own `completion_state` record unless the caller says
        (`requires_mask`); a grid that records none is refused."""
        return cls(
            group,
            encoding,
            source=source,
            requires_mask=requires_mask,
            identity=identity,
            _scope=_scope,
        )

    @property
    def n_variants(self) -> int:
        return int(self._z.shape[0])

    @property
    def n_analyses(self) -> int:
        return self._z.n_analyses

    @property
    def _eaf(self) -> DenseEafPlane:
        if self._eaf_plane is None:
            self._eaf_plane = DenseEafPlane.open(self._group, self._encoding)
        return self._eaf_plane

    @property
    def scan_window(self) -> int:
        """Cells one window holds unless a scan says: a shard's rows of the Z plane
        (a chunk's, unsharded), so each window reads one shard of each plane."""
        array = self._z.array
        return int((getattr(array, "shards", None) or array.chunks)[0])

    # ── whole columns read together (opengwas/ogquery#58) ────────────────────

    def hold(self, columns: Mapping[int, Column]) -> None:
        """Answer each Analysis of `columns` (`dense_columns.read_columns`, by Analysis index)
        from them, not from a read of its own, until `release`: a caller asking several whole
        Analyses, each Observed-Only and not, reads each chunk once."""
        self._held = columns

    def release(self) -> None:
        """Forget every held column: each Analysis is read alone again."""
        self._held = {}

    # ── the interface ───────────────────────────────────────────────────────

    def windows(
        self,
        cells: Cells | None = None,
        *,
        max_cells: int | None = None,
        expect_spaces: CellSpaces | None = None,
    ) -> Iterator[Cells]:
        """An `analysis` or `analyses` region -- or, with none, the whole grid -- as
        consecutive `cross` regions of at most `max_cells` cells each. A region names
        Analyses, so it is read only in the spaces it came from (`expect_spaces`, required
        with a region); the whole grid names none.

        For a scan that must not hold a whole Analysis at once: each cell of the
        region comes once, in the region's order, so the windows' reads joined are
        the region's read. A window is a run of one Analysis's variants, since a
        grid region is variants × Analyses and cannot hold the end of one Analysis
        and the start of the next. `max_cells` defaults to `scan_window`. The
        region is checked when this is called, before any window is cut
        (`window_region`).
        """
        if cells is not None:
            require_cells(self.spaces, expect_spaces, "the region")
        region, step = window_region(
            cells,
            max_cells,
            default=self.scan_window,
            n_analyses=self.n_analyses,
            source=self._source,
        )
        return self._windows(region, step)

    def _windows(self, region: Cells, step: int) -> Iterator[Cells]:
        assert region.ai is not None
        n = self.n_variants
        for analysis in region.ai:
            for lo in range(0, n, step):
                rows = np.arange(lo, min(lo + step, n), dtype=np.int64)
                yield Cells.cross(rows, [int(analysis)])

    def z(self, cells: Cells, *, expect_spaces: CellSpaces) -> np.ndarray:
        """Decoded Z of a `cross` region -- a window -- for a scan that thresholds Z
        alone: every cell, a missing one as NaN, in the region's order.

        A non-canonical marker is refused here, as every read refuses one (spec §15):
        a NaN clears no cutoff, so a scan that compared it would drop the cell.
        """
        require_cells(self.spaces, expect_spaces, "the cells")
        if cells.kind != "cross" or cells.vi is None or cells.ai is None:
            raise TypeError(f"Z alone is read for a window, not a {cells.kind!r} region")
        require_within(
            cells, self._source, n_analyses=self.n_analyses, n_variants=self.n_variants
        )
        rows, cols = cells.vi, cells.ai
        if len(rows) == 0 or len(cols) == 0:
            return np.empty(0, dtype=np.float32)
        z: np.ndarray = np.asarray(self._z.block(rows.tolist(), cols.tolist())).T.ravel()
        odd = non_canonical(z)
        if odd.any():
            raise InvalidAssociations(
                self._source,
                np.tile(rows, len(cols))[odd],
                np.repeat(cols, len(rows))[odd],
                np.full(int(odd.sum()), State.NON_CANONICAL, dtype=np.int8),
            )
        return z

    def read(
        self, cells: Cells, *, observed_only: bool = False, expect_spaces: CellSpaces
    ) -> Associations:
        """The region's associations; raises `InvalidAssociations` on a §15-invalid cell."""
        require_cells(self.spaces, expect_spaces, "the cells")
        grid = self._decode(cells)
        state = classify(grid.z, grid.se, grid.flags, scored=self.scored)
        if np.any(state > State.IMPUTED):
            bad = state > State.IMPUTED
            rows, cols = self._coordinates(grid, bad)
            raise InvalidAssociations(self._source, rows, cols, self._values(grid, state, bad))
        keep = np.ones(state.shape, dtype=bool) if grid.elementwise else state != Status.MISSING
        if observed_only:
            keep &= state != Status.IMPUTED
        rows, cols, values = self._selected(grid, keep)
        return Associations(
            rows,
            cols,
            values(grid.z),
            values(grid.se),
            values(grid.eaf),
            values(state),
            variant_space=self.spaces.variant,
            analysis_space=self.spaces.analysis,
            r2_code=(
                values(grid.flags) if self.scored and grid.flags is not None else None
            ),
        )

    def inspect(self, cells: Cells, *, expect_spaces: CellSpaces) -> Inspection:
        """Every cell of the region, decoded and classified; never raises on one."""
        require_cells(self.spaces, expect_spaces, "the cells")
        grid = self._decode(cells)
        every = np.ones(np.shape(grid.z), dtype=bool)
        rows, cols = self._coordinates(grid, every)
        return Inspection.of(
            rows,
            cols,
            self._values(grid, grid.z, every),
            self._values(grid, grid.se, every),
            self._values(grid, grid.eaf, every),
            None if grid.flags is None else self._values(grid, grid.flags, every),
            scored=self.scored,
        )

    # ── decoding ────────────────────────────────────────────────────────────

    def _decode(self, cells: Cells) -> _Grid:
        require_within(cells, self._source, n_analyses=self.n_analyses, n_variants=self.n_variants)
        decode = {
            "analysis": self._analysis,
            "analyses": self._analyses,
            "variants": self._variants,
            "cross": self._cross,
            "pairs": self._pairs,
        }.get(cells.kind)
        if decode is None:
            raise TypeError(f"a Dense grid cannot read a {cells.kind!r} region")
        return decode(cells)

    def _analysis(self, cells: Cells) -> _Grid:
        """One column, every variant, in variant order: held (`hold`); read by band, the bands
        on `banded.worker_count()` processes, where they can be (`reads_in_parallel`); else read
        as one column, which is faster than its bands read one after another."""
        col = int(cells.analysis_index)
        column = self._held.get(col)
        if column is None and reads_in_parallel(self):
            with read_columns(self, [col]) as read:
                column = read[col]
        if column is None:
            z = self._z.column(col)
            eaf = self._eaf.read_column(col, want_imputed=True)
            se = self._se.column(col, eaf=eaf.values)
            column = Column(z, se, np.asarray(eaf.values), eaf.imputed)
        return _Grid(
            np.arange(len(column.z), dtype=np.int64),
            np.array([col], dtype=np.int64),
            column.z[:, None],
            column.se[:, None],
            column.eaf[:, None],
            None if column.flags is None else np.asarray(column.flags)[:, None],
            analysis_major=True,
            elementwise=False,
        )

    def _analyses(self, cells: Cells) -> _Grid:
        """Every variant of each Analysis named, Analysis-major, in one read of each
        plane: an `analysis` region apiece would read every chunk the Analyses
        share once per Analysis."""
        assert cells.ai is not None
        return self._cross(Cells.cross(np.arange(self.n_variants), cells.ai))

    def _variants(self, cells: Cells) -> _Grid:
        """Whole rows, variant-major; one row reads as a row, several as a band or block."""
        rows = cells.vi
        assert rows is not None
        if len(rows) == 1:
            row = int(rows[0])
            z = self._z.row(row)[None, :]
            eaf = self._eaf.read_row(row, want_imputed=True)
            se = self._se.row(row, eaf=eaf.values)[None, :]
            values = np.asarray(eaf.values)[None, :]
            flags = None if eaf.imputed is None else np.asarray(eaf.imputed)[None, :]
        else:
            z = self._z.rows(rows)
            block = self._eaf.read_rows(rows, want_imputed=True)
            se = (
                self._se.band(int(rows[0]), int(rows[-1]) + 1, eaf=block.values)
                if _contiguous(rows)
                else self._se.rows(rows, eaf=block.values)
            )
            values, flags = np.asarray(block.values), block.imputed
        cols = np.arange(self.n_analyses, dtype=np.int64)
        return _Grid(rows, cols, z, se, values, flags, analysis_major=False, elementwise=False)

    def _cross(self, cells: Cells) -> _Grid:
        """`rows × cols` by orthogonal reads, emitted Analysis-major."""
        rows, cols = cells.vi, cells.ai
        assert rows is not None and cols is not None
        if len(rows) == 0 or len(cols) == 0:
            empty = np.empty((len(rows), len(cols)), dtype=np.float32)
            return _Grid(rows, cols, empty, empty, empty, None, True, False)
        z = self._z.block(rows.tolist(), cols.tolist())
        block = self._eaf.read_block(rows, cols, want_imputed=True)
        se = self._se.block(rows.tolist(), cols.tolist(), eaf=block.values)
        return _Grid(rows, cols, z, se, np.asarray(block.values), block.imputed, True, False)

    def _pairs(self, cells: Cells) -> _Grid:
        """The cells `(rows[i], cols[i])`, elementwise."""
        rows, cols = cells.vi, cells.ai
        assert rows is not None and cols is not None
        z = self._z.points(rows, cols)
        points = self._eaf.read_points(rows, cols, want_imputed=True)
        se = self._se.points(rows, cols, eaf=points.values)
        return _Grid(rows, cols, z, se, np.asarray(points.values), points.imputed, False, True)

    @classmethod
    def _selected(
        cls, grid: _Grid, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
        """`_coordinates` of the selected cells, and `_values` of each plane asked of them.
        One whole column -- a whole-Analysis read -- finds its selected rows once, and takes
        each plane's at them: the mask is not searched again a plane (0.2 s each on a 24 M-row
        column, opengwas/opengwasdb#599). The values are the same either way."""
        if grid.elementwise or not grid.analysis_major or np.shape(mask)[1] != 1:
            rows, cols = cls._coordinates(grid, mask)
            return rows, cols, lambda values: cls._values(grid, values, mask)
        at = np.flatnonzero(mask[:, 0])

        def values(plane: np.ndarray) -> np.ndarray:
            taken: np.ndarray = np.asarray(plane)[:, 0][at]
            return taken

        return grid.rows[at], grid.cols[np.zeros(len(at), dtype=np.intp)], values

    @staticmethod
    def _coordinates(grid: _Grid, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The variant and Analysis index of each selected cell, in emission order."""
        if grid.elementwise:
            return grid.rows[mask], grid.cols[mask]
        if grid.analysis_major:
            c, r = np.nonzero(mask.T)
        else:
            r, c = np.nonzero(mask)
        return grid.rows[r], grid.cols[c]

    @staticmethod
    def _values(grid: _Grid, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """`values` at the selected cells, in the order `_coordinates` gives."""
        values = np.asarray(values)
        if grid.elementwise or not grid.analysis_major:
            out: np.ndarray = values[mask]
            return out
        transposed: np.ndarray = values.T[mask.T]
        return transposed
