"""Reading a Ragged association sequence: Zarr-backed Compressed Sparse Row storage (§11).

The structure of a Ragged component's sequence -- its offsets, spans, variant
index, imputed mask and pair search -- and the plane decodes beneath it. Writing
one is `opengwasdb.layouts.ragged.zarr_csr`'s.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import zarr

from ogquery import arrays as store_arrays
from ogquery import banded
from ogquery.arrays import array_length
from ogquery.banded import pooled
from ogquery.encoding.codec import (
    StoreDecoder,
    ZOverflowTable,
    positions_at,
    positions_flat,
)
from ogquery.encoding.plan import SCORE_ARRAY, StoreEncoding, mask_array_name
from ogquery.encoding.planes import EafRead, RaggedEafPlane, RaggedSePlane
from ogquery.guard import (
    CellSpaces,
    IndexSpace,
    ReleaseIdentity,
    require_cells,
    require_space,
)
from ogquery.manifest import StoreManifest, data_scope

RAGGED_ZARR_PATH = "data.zarr/ragged"


class UnheldSequencePair(ValueError):
    """A (variant, Analysis) pair a Hybrid's by-variant index names that its Overflow
    sequence does not hold, so the pair's N cannot be read (spec §11; ADR 0006 §6): a
    damaged release, which the command line refuses (exit 3) naming the pairs."""


def decode_n_of_members(
    decode: Callable[[np.ndarray], np.ndarray],
    codes: np.ndarray,
    analysis_index: np.ndarray | int,
    members: np.ndarray | None,
) -> np.ndarray:
    """Stored N codes decoded (`decode`), each row's by its Analysis (`analysis_index`, per row
    or one for all). With `members` (bool, by `analysis_index`) only a member Analysis's rows
    are decoded and every other row is NaN: an answer proof that keeps some Analyses
    (`_StoreQueryBase._answering_only`) drops the rest before deriving anything from them, so
    their codes are never read as N, and a damaged one cannot refuse the kept rows' answer
    (opengwasdb ADR 0112 §8b). A member's code is decoded, and refused, as it always is."""
    codes = np.asarray(codes)
    if members is None:
        return decode(codes)
    keep = np.broadcast_to(
        np.asarray(members, dtype=bool)[np.asarray(analysis_index, dtype=np.int64)], codes.shape
    )
    out = np.full(codes.shape, np.nan, dtype=np.float64)
    if keep.any():
        out[keep] = decode(codes[keep])
    return out


#: Association-array chunks one scan window spans. A window of a single chunk
#: makes a whole-store scan issue one zarr read per chunk, which measured ~5x
#: slower than the batched whole-array read it replaces on OGS-00011's
#: Overflow (132.9 s against 27.3 s for off-axis PheWAS, #252); a handful of
#: chunks amortises the per-read overhead while peak memory stays bounded by
#: the window (8 x 200,000 int32 = 6.4 MB) and not by the array.
SCAN_WINDOW_CHUNKS = 8


class RaggedCSRReader:
    """An association sequence's structure (§11), and the plane decodes beneath it.

    What is public is structure, for code that walks the sequence itself: the
    offsets and spans, the variant index, the imputed mask and the pair search.
    Associations are read through `ogquery.associations.CsrReader`,
    which applies the presence rule (ADR 0070). The decode members here serve it
    and one other caller, the Ragged Top-Hit harvest (`layouts/ragged/top_hits.py`).
    """

    def __init__(
        self,
        store_path: str | Path,
        encoding: StoreEncoding | None = None,
        *,
        identity: ReleaseIdentity | None = None,
    ):
        # The numbering of this sequence's cells: its release's variant axis and Analyses,
        # learned from the release's manifest, which must describe the `data.zarr` read
        # (`manifest.data_scope`; `identity=` only where no manifest is reachable).
        spaces, manifest = data_scope(store_path, explicit=identity)
        if encoding is None:
            # The plan is read from the release's manifest, never inferred from the
            # array's dtype: a store that disagrees with its own manifest must fail
            # validation, not decode as whatever the bytes happen to look like.
            encoding = (manifest or StoreManifest.load(Path(store_path))).encoding
        self._open(store_path, encoding, spaces)

    @classmethod
    def _discovered(
        cls, store_path: str | Path, encoding: StoreEncoding, spaces: CellSpaces
    ) -> RaggedCSRReader:
        """Opened by a reader that has already learned `spaces` from this release's
        manifest (`CsrReader`, by `manifest.data_scope`), so the manifest is read once."""
        reader = cls.__new__(cls)
        reader._open(store_path, encoding, spaces)
        return reader

    def _open(self, store_path: str | Path, encoding: StoreEncoding, spaces: CellSpaces) -> None:
        self.spaces = spaces
        path = Path(store_path) / RAGGED_ZARR_PATH
        self._path = path
        self._root = store_arrays.open_group(path)
        self._offsets: zarr.Array = self._root["offsets"]
        self._offsets_cache: np.ndarray | None = None
        self._variant_index: zarr.Array = self._root["variant_index"]
        self._z: zarr.Array = self._root["z"]
        self._codec = StoreDecoder(encoding, z_overflow=ZOverflowTable.open(self._root))
        # Every EAF read goes through the plane, which gathers the per-variant
        # baseline (and, on a Reference-Completed release, the panel frequency
        # for imputed cells) onto the cells being read. Absent on stores whose
        # sources report no frequency at all -- those read back as all-NaN.
        # Opened once: a membership test or `root[name]` reads the array's
        # metadata from the store every time (#244).
        mask = mask_array_name(self._root, f"{path}")
        self._imputed_array: zarr.Array | None = None if mask is None else self._root[mask]
        #: The mask array holds `r2_pred` codes (a 0.4.0 completed component), not 0/1 flags.
        self.scored = mask == SCORE_ARRAY
        self.mask_name = mask
        self._eaf_plane = RaggedEafPlane.open(
            self._root, encoding, imputed=self._imputed_array, scored=self.scored
        )
        self._se_plane = RaggedSePlane.open(self._root, encoding, self._eaf_plane)
        # The plan, not the array's presence, says whether there is a plane: one
        # declared and missing is a damaged release, not a release without N.
        if encoding.n is not None and "n" not in self._root:
            raise ValueError(
                f"{path}: the manifest declares an n plane but the component carries no "
                "n array (ADR 0067)"
            )
        self._n: zarr.Array | None = self._root["n"] if encoding.n is not None else None
        if self._n is not None and encoding.n is not None:
            # Checked from the arrays' metadata, on opening: a plane the sequence does not
            # line up with would hand one row's N to another (ADR 0006 §6).
            if self._n.dtype != np.dtype(encoding.n.dtype):
                raise ValueError(
                    f"{path}: the n plane is {self._n.dtype}, not the declared {encoding.n.dtype}"
                )
            length = tuple(self._variant_index.shape)
            if tuple(self._n.shape) != length:
                raise ValueError(
                    f"{path}: the n plane has shape {tuple(self._n.shape)}, not {length} "
                    "(one code per row of the sequence)"
                )

    @property
    def n_analyses(self) -> int:
        return int(self._root.attrs.get("n_analyses", array_length(self._offsets) - 1))

    @property
    def n_associations(self) -> int:
        return int(self._root.attrs.get("n_associations", array_length(self._variant_index)))

    # ── structure: where the associations sit, for code that walks the sequence ──

    @property
    def offsets(self) -> np.ndarray:
        """Every Analysis's start in the flat sequence, plus its end (int64).

        One entry per Analysis, not per association, so it is the one array a
        caller may hold whole; read once and kept.
        """
        if self._offsets_cache is None:
            self._offsets_cache = np.asarray(self._offsets[:], dtype=np.int64)
        return self._offsets_cache

    @property
    def sequence_length(self) -> int:
        """How many rows the flat association arrays hold."""
        return array_length(self._variant_index)

    def span(self, analysis_index: int, *, expect_space: IndexSpace) -> tuple[int, int]:
        """The `[start, end)` slice of the flat arrays one Analysis occupies."""
        require_space(self.spaces.analysis, expect_space, "an analysis index")
        offsets = self._offsets[analysis_index : analysis_index + 2]
        return int(offsets[0]), int(offsets[1])

    def variant_index(self, start: int, end: int) -> np.ndarray:
        """`variant_index[start:end]`, as int32."""
        return np.asarray(self._variant_index[int(start) : int(end)], dtype=np.int32)

    def analysis_index_at(self, positions: np.ndarray) -> np.ndarray:
        """The Analysis each flat position belongs to, from the offsets."""
        positions = np.asarray(positions, dtype=np.int64)
        return np.searchsorted(self.offsets[1:], positions, side="right").astype(np.int32)

    @property
    def has_imputed(self) -> bool:
        """Whether the sequence carries an imputed mask or an `r2_pred` score plane."""
        return self._imputed_array is not None

    def imputed_at(self, positions: np.ndarray) -> np.ndarray:
        """The imputed mask (or, when `scored`, the `r2_pred` codes) at flat positions, as
        stored (uint8)."""
        positions = np.asarray(positions, dtype=np.int64)
        return np.asarray(self._require_imputed().oindex[positions], dtype=np.uint8)

    def _require_imputed(self) -> zarr.Array:
        if self._imputed_array is None:
            raise ValueError("this sequence carries no imputed mask; ask has_imputed first")
        return self._imputed_array

    @property
    def can_report_frequencies(self) -> bool:
        """Whether an EAF read can return anything but NaN (issue #113)."""
        return self._eaf_plane.can_report_frequencies

    def z_slice(self, start: int, end: int) -> np.ndarray:
        """Decoded `z[start:end]`, as `CsrReader` reads it."""
        return self._codec.decode_z(self._z[start:end], positions=positions_flat(int(start)))

    def z_at(self, positions: np.ndarray) -> np.ndarray:
        """Decoded z at arbitrary flat CSR positions.

        Read through `oindex[positions]`, so the chunks a hit touches bound the
        work. Slicing the whole plane first (`self._z[:]`) decoded and held every
        z in the component -- about 6.2 GB on OGS-00011's Overflow -- for a
        handful of rows, on every off-axis PheWAS, lookup and region query
        (`HybridStoreQuery._overflow_by_variants`, #252).
        """
        positions = np.asarray(positions, dtype=np.int64)
        if len(positions) == 0:
            return np.empty(0, dtype=np.float32)
        return self._codec.decode_z(
            np.asarray(self._z.oindex[positions]), positions=positions_at(positions)
        )

    def se_slice(
        self,
        start: int,
        end: int,
        *,
        eaf: np.ndarray | None = None,
        analysis_index: int | None = None,
        expect_space: IndexSpace | None = None,
    ) -> np.ndarray:
        """Decoded `se[start:end]`; callers may supply a pre-read frequency
        block and a known Analysis (#253). The Analysis selects its SE coefficients, so
        it is read only in the space it came from (`expect_space`, required with one)."""
        if analysis_index is not None:
            require_space(self.spaces.analysis, expect_space, "an analysis index")
        return self._se_plane.slice(start, end, analysis_index=analysis_index, eaf=eaf)

    def se_at(self, positions: np.ndarray, *, eaf: np.ndarray | None = None) -> np.ndarray:
        """Decoded SE at arbitrary CSR ordinals."""
        positions = np.asarray(positions, dtype=np.int64)
        offsets = np.asarray(self._offsets[:], dtype=np.int64)
        analyses = np.searchsorted(offsets[1:], positions, side="right").astype(np.int64)
        return self._se_plane.at(positions, analysis_index=analyses, eaf=eaf)

    @property
    def association_chunk(self) -> int:
        """Length of the association arrays' own inner chunk.

        The scan paths read in windows built from this, so a window never reads
        a chunk twice and peak memory is one window whatever the component's
        cell count (#252). Read from the array rather than restated, so a
        sharded 0.2.0 array's inner chunk is honoured too.
        """
        return max(1, int(self._variant_index.chunks[0]))

    @property
    def scan_window(self) -> int:
        """Elements one scan window spans: `SCAN_WINDOW_CHUNKS` inner chunks."""
        return self.association_chunk * SCAN_WINDOW_CHUNKS

    def variant_index_at(self, positions: np.ndarray) -> np.ndarray:
        """Variant indices at arbitrary flat CSR positions."""
        positions = np.asarray(positions, dtype=np.int64)
        if len(positions) == 0:
            return np.empty(0, dtype=np.int32)
        return np.asarray(self._variant_index.oindex[positions], dtype=np.int32)

    def _scan_chunk(self, chunk: int, cache: dict[int, np.ndarray], total: int) -> np.ndarray:
        """One inner chunk of `variant_index`, read once and kept for the search.

        A chunk read decompresses the whole inner chunk whatever the element
        asked for, so caching it is what makes a binary search cost O(log)
        chunk reads rather than O(log) re-reads.
        """
        cached = cache.get(chunk)
        if cached is None:
            size = self.association_chunk
            start = chunk * size
            cached = np.asarray(
                self._variant_index[start : min(start + size, total)], dtype=np.int32
            )
            cache[chunk] = cached
        return cached

    def _segment_tail(
        self, chunk: int, lo: int, hi: int, cache: dict[int, np.ndarray], total: int
    ) -> int:
        """The last row of `chunk` that belongs to the segment `[lo, hi)`."""
        data = self._scan_chunk(chunk, cache, total)
        size = self.association_chunk
        offset = min(hi, (chunk + 1) * size) - 1 - chunk * size
        return int(data[offset])

    def _chunk_lower_bound(
        self, lo: int, hi: int, target: int, cache: dict[int, np.ndarray], total: int
    ) -> int:
        """First chunk in the segment whose last segment row is >= `target`.

        The halving touches O(log) chunks, which is the whole point of the
        search: the segment is never read whole.
        """
        size = self.association_chunk
        low, high = lo // size, (hi - 1) // size
        while low < high:
            mid = (low + high) // 2
            if self._segment_tail(mid, lo, hi, cache, total) < target:
                low = mid + 1
            else:
                high = mid
        return low

    def _run_end(
        self, start: int, hi: int, target: int, cache: dict[int, np.ndarray], total: int
    ) -> int:
        """End of the run of `target` starting at `start`, across chunk boundaries."""
        size = self.association_chunk
        end = start
        while end < hi:
            here = end // size
            here_data = self._scan_chunk(here, cache, total)
            here_off = end - here * size
            limit = min(hi - here * size, len(here_data))
            run_end = here_off + int(
                np.searchsorted(here_data[here_off:limit], target, side="right")
            )
            end = here * size + run_end
            if run_end < limit:
                break
        return end

    def segment_positions(
        self, wanted: np.ndarray, *, analysis_index: int, expect_spaces: CellSpaces
    ) -> np.ndarray:
        """Flat CSR positions in one Analysis whose variant is in `wanted`.

        A genuine bounded binary search over the Analysis's sorted segment
        (#252). `_chunk_lower_bound` finds the chunk whose last *segment* row
        first reaches the target -- O(log) chunk reads -- and the target is
        located inside it with `searchsorted` on that chunk's segment part. A
        lookup is therefore proportional to the number of requested variants
        and not to the requested Analysis's size. The chunk's tail is taken
        from the segment, never from the chunk's full extent: the tail of a
        chunk may hold the next Analysis's rows, whose variant indices are
        unrelated.

        A duplicate variant is found by walking the equal run forward
        (`_run_end`); every chunk it spans is read at most once through the
        cache. The writer accepts a non-decreasing sequence, but a release that
        held a repeat inside one Analysis's segment is invalid (§11), so this
        scan is a defensive read of a store validation refuses, not a shape a
        builder produces. The returned positions are ascending and in segment
        order, matching `analysis()` row for row.
        """
        require_cells(self.spaces, expect_spaces, "cached indices")
        wanted = np.unique(np.asarray(wanted, dtype=np.int32))
        if len(wanted) == 0:
            return np.empty(0, dtype=np.int64)
        lo, hi = self.span(analysis_index, expect_space=self.spaces.analysis)
        if lo >= hi:
            return np.empty(0, dtype=np.int64)
        total = array_length(self._variant_index)
        cache: dict[int, np.ndarray] = {}
        parts: list[np.ndarray] = []
        for value in wanted:
            target = int(value)
            start = self._first_position(lo, hi, target, cache, total)
            if start < 0:
                continue
            parts.append(
                np.arange(start, self._run_end(start, hi, target, cache, total), dtype=np.int64)
            )
        if not parts:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(parts)

    def _first_position(
        self, lo: int, hi: int, target: int, cache: dict[int, np.ndarray], total: int
    ) -> int:
        """The flat position of `target`'s first row in the sorted segment `[lo, hi)`, or -1
        where the segment does not hold it: the bounded search `segment_positions` and a
        sparse `pair_positions` share, O(log) chunk reads through `cache`."""
        size = self.association_chunk
        base = self._chunk_lower_bound(lo, hi, target, cache, total) * size
        data = self._scan_chunk(base // size, cache, total)
        window_lo = max(lo - base, 0)
        window_hi = min(hi - base, len(data))
        offset = window_lo + int(np.searchsorted(data[window_lo:window_hi], target, side="left"))
        if offset >= window_hi or int(data[offset]) != target:
            return -1
        return base + offset

    def _searches_sparsely(self, start: int, end: int, targets: int) -> bool:
        """Whether `targets` variants are placed in the segment `[start, end)` by a bounded
        search each (`_first_position`) rather than by reading the segment whole: where the
        searches' chunk reads at their most, `ceil(log2(chunks)) + 1` each, are fewer than the
        segment's chunks. A gather of many of an Analysis's rows reads it whole, once."""
        size = self.association_chunk
        chunks = (end - 1) // size - start // size + 1
        return targets * (int(np.ceil(np.log2(chunks))) + 1) < chunks

    @property
    def has_eaf(self) -> bool:
        """Whether this component stores EAF at all (ADR 0036)."""
        return self._eaf_plane.has_values

    def eaf_slice_read(self, start: int, end: int, *, want_imputed: bool = False) -> EafRead:
        """`eaf[start:end]` and the imputed mask, in one read (#253)."""
        return self._eaf_plane.read_slice(start, end, want_imputed=want_imputed)

    def eaf_at(self, positions: np.ndarray) -> np.ndarray:
        """EAF at arbitrary flat CSR positions; all-NaN when there is no array.

        For the scanning query paths, which already hold flat positions into
        the concatenated arrays and would otherwise pay `eaf_pairs`'
        per-Analysis searchsorted to recover what they already know.
        """
        return self._eaf_plane.at(positions)

    def eaf_at_read(self, positions: np.ndarray, *, want_imputed: bool = False) -> EafRead:
        """`eaf` and the imputed mask at flat CSR positions, in one read (#252).

        The variant-side scan paths read the frequency once and hand the same
        decoded array to SE decoding and to the result's `eaf` column, with
        #253's correctness rules: the decoded EAF carries the panel substitution
        on imputed cells, and the mask it was substituted under comes back with
        it so Association Status cannot be derived from a different alignment.
        """
        return self._eaf_plane.read_at(positions, want_imputed=want_imputed)

    def eaf_pairs(
        self, variant_index: np.ndarray, analysis_index: np.ndarray, *, expect_spaces: CellSpaces
    ) -> np.ndarray:
        """EAF for elementwise (variant, analysis) pairs (ADR 0036).

        All-NaN when this component stores no `eaf` array -- built before ADR
        0036, or from sources reporting no frequency. A pair whose variant is
        absent from that Analysis stays NaN rather than silently taking a
        neighbour's frequency (`pair_positions`).
        """
        require_cells(self.spaces, expect_spaces, "cached indices")
        out = np.full(len(variant_index), np.nan, dtype=np.float32)
        # The plane's own answer, not `has_eaf`: a release carrying only the
        # panel's frequencies has no `eaf` array and still has frequencies to
        # report on its imputed cells (issue #113).
        if not self._eaf_plane.can_report_frequencies or len(variant_index) == 0:
            return out
        # Resolve every pair to a flat CSR position first, then decode once:
        # the plane needs the position to resolve an exception cell, and a
        # per-Analysis decode would gather the baseline slice by slice.
        slots, positions = self.pair_positions(
            variant_index, analysis_index, expect_spaces=self.spaces
        )
        if len(slots):
            out[slots] = self.eaf_at(positions)
        return out

    @property
    def has_n(self) -> bool:
        """Whether this component stores per-association sample sizes (ADR 0067)."""
        return self._n is not None

    def _require_n(self) -> zarr.Array:
        if self._n is None:
            raise ValueError(
                "this component stores no n plane; a caller asks has_n before reading one"
            )
        return self._n

    def n_slice(
        self,
        start: int,
        end: int,
        *,
        analysis_index: np.ndarray | int | None = None,
        members: np.ndarray | None = None,
    ) -> np.ndarray:
        """Decoded `n[start:end]`, NaN where the build was given no N for the pair. With
        `members`, only the rows of a member Analysis (`analysis_index`) are decoded
        (`decode_n_of_members`)."""
        codes = np.asarray(self._require_n()[int(start) : int(end)])
        if members is None:
            return self._codec.decode_n(codes)
        assert analysis_index is not None
        return decode_n_of_members(self._codec.decode_n, codes, analysis_index, members)

    def n_at(
        self,
        positions: np.ndarray,
        *,
        analysis_index: np.ndarray | None = None,
        members: np.ndarray | None = None,
    ) -> np.ndarray:
        """Decoded `n` at arbitrary flat CSR positions, read through `oindex`; with
        `members`, a member Analysis's rows alone (`decode_n_of_members`)."""
        plane = self._require_n()
        positions = np.asarray(positions, dtype=np.int64)
        if len(positions) == 0:
            return np.empty(0, dtype=np.float64)
        codes = np.asarray(plane.oindex[positions])
        if members is None:
            return self._codec.decode_n(codes)
        assert analysis_index is not None
        return decode_n_of_members(self._codec.decode_n, codes, analysis_index, members)

    def n_pairs(
        self,
        variant_index: np.ndarray,
        analysis_index: np.ndarray,
        *,
        expect_spaces: CellSpaces,
        strict: bool = False,
        members: np.ndarray | None = None,
    ) -> np.ndarray:
        """`n` for elementwise (variant, analysis) pairs, gathered as `eaf_pairs` is; with
        `members`, a member Analysis's pairs alone are decoded (`decode_n_of_members`).

        The top-hit tiers carry no `n` (ADR 0067), so an indexed top-hit query
        resolves each hit back to its CSR cell. A pair the component does not
        hold is NaN, or, `strict`, refused: a Hybrid's Overflow asks only for the
        rows an answer holds, so a pair the sequence lacks is a by-variant entry
        it does not hold, a damaged release (ADR 0006 §6).
        """
        require_cells(self.spaces, expect_spaces, "cached indices")
        self._require_n()
        out = np.full(len(variant_index), np.nan, dtype=np.float64)
        slots, positions = self.pair_positions(
            variant_index, analysis_index, expect_spaces=self.spaces
        )
        if strict and len(slots) != len(variant_index):
            lost = np.setdiff1d(np.arange(len(variant_index)), slots)[:5]
            pairs = ", ".join(
                f"(variant {int(variant_index[i])}, Analysis {int(analysis_index[i])})"
                for i in lost
            )
            raise UnheldSequencePair(
                f"{self._path}: the sequence does not hold {pairs}, which its by-variant "
                "index names, so their N cannot be read (spec §11)"
            )
        if len(slots):
            out[slots] = self.n_at(
                positions, analysis_index=np.asarray(analysis_index)[slots], members=members
            )
        return out

    def pair_positions(
        self,
        variant_index: np.ndarray,
        analysis_index: np.ndarray,
        *,
        expect_spaces: CellSpaces,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(slots, flat positions)` for the pairs this component holds.

        Each Analysis's CSR slice is sorted by variant_index (every builder sorts
        before writing), so each pair is placed at its variant's first row in its
        Analysis's segment. `slots` index the request; a pair whose variant is absent
        from its Analysis has no slot, so a caller leaves it missing.

        A few distinct variants of an Analysis -- a PheWAS's or a lookup's one cell --
        are placed by a bounded search of its segment each, O(log) chunk reads, never
        the segment whole; many are placed by one `searchsorted` over the segment read
        once (`_searches_sparsely`). Both place a pair at the same position.
        """
        require_cells(self.spaces, expect_spaces, "cached indices")
        variant_index = np.asarray(variant_index)
        analysis_index = np.asarray(analysis_index)
        offsets = self._offsets[:]
        # Each Analysis's slots, ascending: one stable sort of the request, never a scan of
        # it per Analysis (opengwas/opengwasdb#599).
        by_analysis = np.argsort(analysis_index, kind="stable")
        analyses, firsts = np.unique(analysis_index[by_analysis], return_index=True)
        edges = np.append(firsts, len(by_analysis))
        groups: list[tuple[int, int, np.ndarray]] = []
        for k, ai in enumerate(analyses.tolist()):
            if ai < 0 or ai + 1 >= len(offsets) or offsets[ai] == offsets[ai + 1]:
                continue
            groups.append(
                (int(offsets[ai]), int(offsets[ai + 1]), by_analysis[edges[k] : edges[k + 1]])
            )

        def place(band: tuple[int, int]) -> tuple[list[np.ndarray], list[np.ndarray]]:
            return self._placed(groups[band[0] : band[1]], variant_index)

        slots: list[np.ndarray] = []
        found: list[np.ndarray] = []
        bands = _group_bands(groups, len(variant_index))
        for _, (placed, positions) in pooled(place, bands, banded.DEFAULT_WORKERS):
            slots.extend(placed)
            found.extend(positions)
        if not slots:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.concatenate(slots), np.concatenate(found)

    def _placed(
        self, groups: list[tuple[int, int, np.ndarray]], variant_index: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """`pair_positions` of some Analyses' requested slots, each Analysis's segment
        `[start, end)` and its `slot`s: the slots held, and their flat positions."""
        total = array_length(self._variant_index)
        cache: dict[int, np.ndarray] = {}
        slots: list[np.ndarray] = []
        found: list[np.ndarray] = []
        for start, end, slot in groups:
            targets, back = np.unique(variant_index[slot], return_inverse=True)
            if self._searches_sparsely(start, end, len(targets)):
                first = np.array(
                    [self._first_position(start, end, int(t), cache, total) for t in targets],
                    dtype=np.int64,
                )[back.ravel()]
                hit = first >= 0
                pos = first - start
            else:
                slice_vi = np.asarray(self._variant_index[start:end])
                pos = np.searchsorted(slice_vi, variant_index[slot])
                in_bounds = pos < len(slice_vi)
                hit = np.zeros(len(slot), dtype=bool)
                hit[in_bounds] = slice_vi[pos[in_bounds]] == variant_index[slot][in_bounds]
            if hit.any():
                slots.append(slot[hit])
                found.append(pos[hit].astype(np.int64) + start)
        return slots, found


def _group_bands(groups: list[tuple[int, int, np.ndarray]], cells: int) -> list[tuple[int, int]]:
    """`pair_positions`' Analyses cut into bands of about equal segment length, for
    `banded.pooled`: one band, read in this process, below `banded.BANDED_CELLS` cells."""
    if not groups:
        return []
    if cells < banded.BANDED_CELLS or len(groups) == 1:
        return [(0, len(groups))]
    sizes = np.cumsum([end - start for start, end, _ in groups])
    n_bands = min(len(groups), 4 * banded.DEFAULT_WORKERS)
    cuts = np.searchsorted(sizes, sizes[-1] * np.arange(1, n_bands) / n_bands, side="right")
    edges = sorted({0, *cuts.tolist(), len(groups)})
    return list(zip(edges[:-1], edges[1:], strict=True))
