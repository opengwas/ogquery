"""Layout-independent query facade (ADR-0006, ADR-0020, ADR-0033).

Three adapter classes share one result contract but not one method set --
`query_release()` / `StoreRelease.query()` dispatch to the right one from
the store manifest: `StoreQuery` (Dense), `RaggedStoreQuery` (Ragged),
`HybridStoreQuery` (Hybrid). See ADR-0033 for the full rationale; in short:

Result shape -- every association-returning method returns an
`ogquery.associations.Associations` record. Read as a mapping it is the
contract ADR 0020 set: ``{"variant_index", "analysis_index", "z", "se", "eaf",
"association_status"}`` as parallel arrays (int32, int32, float32, float32,
float32, object), and ``"beta"`` and ``"pval"`` (float64), which the record
derives from its own ``z`` and ``se`` by `stats.association_statistics` and
nothing else derives again (ADR 0104). A Ragged release carrying per-association sample sizes adds
``"n"`` (float64, NaN where the build was given no N for the pair) to every
result, empty ones included, and a release without the plane never has the key
(ADR 0067). A Dense or Hybrid release that declares per-variant N (a Dense
``encoding.n_grid``; a Hybrid's Dense Component ``n_grid`` and root ``n``) adds ``"n"``
and ``"n_basis"`` to every result, empty ones included: a ``variant_level`` Analysis's
row has its stored N (``stored``) or, where none is stored, its ``sample_size``
(``fallback``); any other Analysis's row its ``sample_size`` (``analysis_level``); NaN
where that is missing too (ADR 0006). One that declares none has neither key.

Ordering -- `analysis()`, `phewas()`, `range_phewas()`, `range_by_analysis()`,
and `lookup()` make no ordering guarantee beyond grouping (rows for one scan
target are contiguous, not sorted); `lookup()` is Analysis-major on every
layout, its rows grouped by Analysis in the order the request first names each.
`top_hits()` returns genomic order -- sorted by `(analysis_index, variant_index)`
-- on every adapter and every internal path (indexed and full-scan fallback
alike), matching the `group.attrs["order"]` the top-hit index itself is built
with; `rank="strength"` orders each Analysis's hits strongest first instead
(`ogquery.ordering.Rank`, #59). Genome order over resolved rows, across
releases, is `ogquery.ordering.genome_key`.

Thresholds (#59) -- `top_hits()` answers any threshold a stored Top-Hit tier
covers: it reads the tightest tier at or above it and cuts at
`z_critical(threshold)` (`ogquery.top_hits.index_tier`). `phewas()` takes a
`threshold` too, cut the same way. What a query means is decided here, once, so
the Data API and a Local Source give one answer.

observed_only / limit -- both apply as filter-then-limit everywhere they are
accepted, on every internal path: `observed_only` narrows the result set
first, `limit` then caps the already-filtered rows -- the answer's under
`rank="genome"`, each Analysis's under `rank="strength"` -- and the answer's
`truncated` says whether it left any out.

Presence (ADR 0070, superseding ADR 0033 §7) -- every read goes through
`ogquery.associations`, so one rule decides presence on every layout and
every method, `top_hits()` included: an association is present exactly when
neither its Z nor its SE carries its plane's missing marker (spec §15). An
infinite SE is a value, returned with its Status: only a release before format
0.2.3 holds one, as a build since issue #338 leaves out an association whose SE is
above 65,504 and counts it (`n_missing_se_out_of_range`, ADR 0068), so a query
reads that association as any other missing one. What a read returns follows
what each layout stores: a Dense grid stores no association at a missing cell,
so Dense results omit them (ADR 0020); a CSR stores a row for every attempted
pair, so Ragged and Ragged Overflow results return such a row labelled
`missing`. A cell spec §15 forbids -- one marker without the other, an imputed
flag outside {0, 1}, a flag on a missing cell, or a non-canonical NaN marker --
is refused with `InvalidAssociations` naming the component and the cell, and a
Reference-Completed component without its imputed mask is refused on opening.

Method availability -- `variants_table()`/`analyses_table()` and
`__enter__`/`__exit__` are present on all three adapters.
`analyses_table()` returns the same shape on every adapter -- every column
of `analyses.tsv` (ADR-0034's unified schema every layout shares), keyed by
`analysis_index`. Ragged rows populate the molecular-QTL columns (tissue,
context, and gene identity carried via `analysis_label`/`trait_ontology_id`,
ADR 0035) that Dense/Hybrid rows mostly leave blank, and leave Dense/Hybrid's
other Trait-identity/effect-scale columns mostly blank in turn; a caller
grouping Ragged Analyses by a shared gene filters this table on
`trait_ontology_id` rather than through a separate lookup. `analysis_label`
reaches a caller as the stored column, blank included -- a release that
supplied no label says so, rather than having one invented for it; a *display*
label is `ogquery.analyses.analysis_label()`'s job, the one
implementation of that fallback (issue #57). `rho()`/`rho_row()`/
`rho_matrix()` (ADR-0025, a Dense storage artifact) are exposed
on `StoreQuery` and on `HybridStoreQuery` (its Dense Component's matrix, refusing an
Overflow-only Analysis by name, #496); `RaggedStoreQuery` has no Rho
Matrix format. `range_by_analysis()` (query by
probe/TSS position) is Ragged-only: it scans `AnalysesIndex`'s already
store-open-time-loaded rows for `trait_chr`/`trait_bp`, which only
Ragged/molecular-QTL releases populate.
"""

from __future__ import annotations

import copy
import logging
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial, wraps
from pathlib import Path
from typing import Any, Literal, NoReturn, Self, cast, overload

import numpy as np

from ogquery import stats as reader_stats
from ogquery.analyses import AnalysesIndex
from ogquery.associations import (
    Associations,
    Cells,
    CsrReader,
    DenseGridReader,
    SubsetReader,
)
from ogquery.associations.dense_n import DenseNGrid, kept_n
from ogquery.clumped_top_hits import (
    ClumpedTopHits,
    TopHitClumper,
    TopHitClumpOptions,
    concatenate,
)
from ogquery.cpra_query import RsidAliasWarning, VariantMissWarning
from ogquery.csr import RaggedCSRReader
from ogquery.encoding.plan import NGridEncoding
from ogquery.enums import CompletionState, PrimaryStorageLayout
from ogquery.format import carries_cpra, carries_variant_aliases
from ogquery.guard import CellSpaces, IndexSpace, require_space
from ogquery.hybrid import dense_to_shared_path, panel_rows
from ogquery.indexed import (
    IndexedSubsetError,
    IndexedSubsetLayoutError,
    rescope_indexed_subset_error,
)
from ogquery.npy_sidecar import load_release_array
from ogquery.opening import reading_release
from ogquery.ordering import Rank, rank_top_hits
from ogquery.panel_axis import AnyVariantAxis, PanelVariantAxis
from ogquery.release import StoreRelease
from ogquery.resolve import resolve_rows
from ogquery.rho import DenseRhoReader, OverflowOnlyAnalysisError
from ogquery.top_hits import (
    CLUMPS_THRESHOLD,
    TierRows,
    TopHitTier,
    TopHitTiers,
    selects_clumps_tier,
)
from ogquery.variant_axis import IdentifierResolution

log = logging.getLogger(__name__)

def _require_tier_mask(tier: TopHitTier, mask_name: str | None, source: str) -> None:
    """A top-hit tier's mask array is the component's kind: its `imputed` flags and its
    `r2_pred` codes are not read for each other."""
    if tier.mask_name is not None and tier.mask_name != mask_name:
        raise ValueError(
            f"{source}: the tier carries {tier.mask_name!r} but the component it indexes "
            f"carries {mask_name!r}"
        )


def _ragged_tier_record(
    tier: TopHitTier,
    analysis_index: int | range | None,
    csr: RaggedCSRReader,
    *,
    source: str,
) -> Associations:
    """A Ragged top-hit tier's rows (all of it, or one Analysis's slice) as a record, without
    `n`: the tiers carry none (ADR 0067), and the facade gathers it for the rows it returns.

    `se` is required -- a Ragged index always wrote it. A field the tier lacks is
    resolved back to each hit's CSR cell: `eaf` from the frequency plane and the
    imputed flags from the sequence's own mask. A tier without `imputed` reads
    all-observed only where the sequence holds no mask, which an opened reader allows
    only on a component that is observed by construction (`CsrReader`'s `requires_mask`).
    """
    rows = tier.read(analysis_index, require=("se",), expect_space=tier.index_space)
    assert rows.se is not None
    vi, ai = rows.variant_index, rows.analysis_index
    eaf = rows.eaf if rows.eaf is not None else csr.eaf_pairs(vi, ai, expect_spaces=csr.spaces)
    _require_tier_mask(tier, csr.mask_name, source)
    imputed = rows.imputed
    if imputed is None and csr.has_imputed:
        imputed = csr.imputed_at(_tier_positions(csr, vi, ai, source))
    found = Associations.from_decoded(
        vi,
        ai,
        rows.z,
        rows.se,
        eaf,
        imputed,
        source=source,
        scored=csr.scored,
    )
    return replace(
        found, variant_space=csr.spaces.variant, analysis_space=csr.spaces.analysis
    )


def _tier_positions(
    csr: RaggedCSRReader, variant_index: np.ndarray, analysis_index: np.ndarray, source: str
) -> np.ndarray:
    """Each tier hit's flat CSR position; a hit the sequence does not hold is refused."""
    slots, positions = csr.pair_positions(
        variant_index, analysis_index, expect_spaces=csr.spaces
    )
    if len(slots) != len(variant_index):
        raise LookupError(
            f"{source}: {len(variant_index) - len(slots):,} top hit(s) name a cell the "
            "association sequence does not hold"
        )
    out = np.empty(len(variant_index), dtype=np.int64)
    out[slots] = positions
    return out


def _empty_rho_result() -> dict[str, np.ndarray]:
    return {
        "analysis_id_a": np.empty(0, dtype=object),
        "analysis_id_b": np.empty(0, dtype=object),
        "rho": np.empty(0, dtype="float32"),
        "n_null": np.empty(0, dtype="int64"),
    }


def _empty_rho_row_result() -> dict[str, np.ndarray]:
    return {
        "analysis_id": np.empty(0, dtype=object),
        "rho": np.empty(0, dtype="float32"),
        "n_null": np.empty(0, dtype="int64"),
    }


def _empty_rho_matrix_result() -> dict[str, np.ndarray]:
    return {
        "analysis_id": np.empty(0, dtype=object),
        "rho": np.empty((0, 0), dtype="float32"),
        "n_null": np.empty((0, 0), dtype="int64"),
    }


def _rho_pairs(reader: DenseRhoReader, resolved: list[tuple[str, int]]) -> dict[str, np.ndarray]:
    """Each pair of `resolved` Analyses' Rho and support, long format; self-pairs excluded."""
    out_a: list[str] = []
    out_b: list[str] = []
    out_rho: list[float] = []
    out_n: list[int] = []
    for x in range(len(resolved)):
        aid_a, idx_a = resolved[x]
        for y in range(x + 1, len(resolved)):
            aid_b, idx_b = resolved[y]
            if idx_a == idx_b:
                continue
            r, n = reader.pair(idx_a, idx_b, expect_space=reader.index_space)
            out_a.append(aid_a)
            out_b.append(aid_b)
            out_rho.append(r)
            out_n.append(n)
    return {
        "analysis_id_a": np.array(out_a, dtype=object),
        "analysis_id_b": np.array(out_b, dtype=object),
        "rho": np.array(out_rho, dtype="float32"),
        "n_null": np.array(out_n, dtype="int64"),
    }


def _rho_ids(ids: tuple[Any, ...]) -> tuple[str, ...]:
    """`rho()`'s Analysis IDs, given positionally or as one iterable of them."""
    if len(ids) == 1 and not isinstance(ids[0], str):
        return tuple(ids[0])
    return tuple(ids)


def _rho_answer(
    reader: DenseRhoReader | None, resolved: list[tuple[str, int]]
) -> dict[str, np.ndarray]:
    """`rho()`'s answer for Analyses already resolved: empty without a matrix."""
    return _empty_rho_result() if reader is None else _rho_pairs(reader, resolved)


def _rho_row_answer(
    reader: DenseRhoReader | None,
    idx: int,
    id_by_index: Mapping[int, Mapping[str, Any]],
    leave_out: frozenset[int] = frozenset(),
) -> dict[str, np.ndarray]:
    """`rho_row()`'s answer for the Analysis at `idx`, against every other but `leave_out`."""
    if reader is None:
        return _empty_rho_row_result()
    rho_vals, n_vals = reader.row(idx, expect_space=reader.index_space)
    others = [i for i in range(reader.n_analyses) if i != idx and i not in leave_out]
    return {
        "analysis_id": np.array([id_by_index[i]["analysis_id"] for i in others], dtype=object),
        "rho": rho_vals[others].astype("float32"),
        "n_null": n_vals[others].astype("int64"),
    }


def _rho_matrix_answer(
    reader: DenseRhoReader | None,
    resolved: list[tuple[str, int]] | None,
    id_by_index: Mapping[int, Mapping[str, Any]],
    leave_out: frozenset[int] = frozenset(),
) -> dict[str, np.ndarray]:
    """`rho_matrix()`'s answer: the Analyses `resolved`, in that order, or with None every
    Analysis but `leave_out`, in `analysis_index` order."""
    if reader is None:
        return _empty_rho_matrix_result()
    if resolved is None:
        resolved = [
            (id_by_index[i]["analysis_id"], i)
            for i in range(reader.n_analyses)
            if i not in leave_out
        ]
    rho_mat, n_mat = reader.matrix(
        [idx for _, idx in resolved], expect_space=reader.index_space
    )
    return {
        "analysis_id": np.array([aid for aid, _ in resolved], dtype=object),
        "rho": rho_mat.astype("float32"),
        "n_null": n_mat.astype("int64"),
    }


def _variants_table(variant_axis: AnyVariantAxis) -> dict[int, dict[str, Any]]:
    """Return all variants keyed by variant_index (`VariantAxis.variants_table`).

    The Store Variant Table's shape is layout-independent, so all three
    adapters share this projection rather than each repeating it. On 0.3.0 it
    is answered from the sidecars, without reading `variants.tsv.gz` (#469).
    """
    return variant_axis.variants_table()


def _variant_rows(variant_axis: AnyVariantAxis, rows: np.ndarray) -> dict[int, dict[str, Any]]:
    """The `variants_table()` rows for `rows` alone, keyed by variant_index, ascending:
    the axis's one projection of a row (`rows_by_indices`), so a 0.3.0 release answers
    from its sidecars, `source_alid` included (#470), and no second index is built."""
    return variant_axis.rows_by_indices(rows, expect_space=variant_axis.index_space)


def _is_completed(store: StoreRelease) -> bool:
    """Whether a release is Reference-Completed, and so must say per cell which are imputed."""
    return store.manifest.completion_state is CompletionState.REFERENCE_COMPLETED


def _scan_csr_hits(reader: CsrReader, region: Cells | None, threshold: float) -> np.ndarray:
    """Flat CSR positions of `region`'s rows -- every row, with None -- clearing
    `threshold`.

    The scan reads Z a window at a time and keeps only what clears the cutoff,
    so peak memory is a window, not the association count (#252): at
    OGS-00011's 3,085,080,783-cell Overflow a whole-array decode held 12.3 GB
    of `variant_index` and 3.1 GB of mask at once. The cutoff is
    `reader_stats.clears_cutoff`, the one the index is built with, so a scan and
    an index agree on the boundary. The reader refuses a non-canonical marker the
    cutoff would otherwise drop.
    """
    hits: list[np.ndarray] = []
    for window in reader.windows(region, expect_spaces=reader.spaces):
        assert window.pos is not None
        mask = reader_stats.clears_cutoff(reader.z(window, expect_spaces=reader.spaces), threshold)
        if mask.any():
            hits.append(window.pos[mask])
    if not hits:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(hits)


def _at_threshold(found: Associations, threshold: float, tier: float) -> Associations:
    """The rows of a tier written for `tier` with two-sided p <= `threshold`: |z| >=
    `z_critical(threshold)` (`reader_stats.clears_cutoff`), the cut the index is built with, so
    a hit is in or out exactly as a tier at `threshold` would hold it (#59). A missing z is out.
    The tier's own threshold cuts nothing."""
    if threshold >= tier:
        return found
    return found.where(reader_stats.clears_cutoff(found.z, threshold))


def _ragged_top_hits(
    tiers: TopHitTiers,
    reader: CsrReader,
    csr: RaggedCSRReader,
    threshold: float,
    analysis_index: int | range | None,
    *,
    observed_only: bool,
    source: str,
) -> Associations:
    """A Ragged component's hits clearing `threshold` -- every Analysis's, with None --
    in genomic order: the rows of its tightest stored tier at or above `threshold`, cut at it
    (`_at_threshold`), or, with no tier that loose, a scan of its CSR (`_scan_csr_hits`), read
    at the hits' flat positions, which ascend in genomic order. The one choice between the
    two, for a Ragged release and a Hybrid's Overflow; both paths apply `observed_only`, and
    the caller `limit`. A Ragged component may scan where a Dense one may not (#483).

    Neither path reads `n` (`reader` reads no plane): the rows are chosen first, by the cut,
    the caller's limit or its clumps, and the facade gathers `n` for those it returns
    (`_StoreQueryBase._finished`), so a row it drops is never decoded (ogquery#66)."""
    chosen = tiers.at_or_above(threshold)
    if chosen is not None:
        stored, tier = chosen
        record = _ragged_tier_record(tier, analysis_index, csr, source=source)
        return _at_threshold(record, threshold, stored).observed_only(observed_only)
    if isinstance(analysis_index, range):
        raise ValueError("a run of Analyses is read from a stored tier, never scanned")
    region = None if analysis_index is None else Cells.analysis(analysis_index)
    positions = _scan_csr_hits(reader, region, threshold)
    if len(positions) == 0:
        return Associations.empty()
    return reader.read(
        Cells.positions(positions), observed_only=observed_only, expect_spaces=reader.spaces
    )


def _stamped[F: Callable[..., Any]](read: F) -> F:
    """A query method whose `Associations` answer is in the facade's index spaces
    (`ogquery.guard`). The readers stamp what they read, and this verifies their stamp,
    never overwrites it: an answer stamped with another space is refused. Only an empty
    answer, which holds no index, may carry none, and is given the facade's.

    The answer also gets its `effective_n` (`_with_scores`) and, on a release declaring
    per-variant N, its `n` (`_with_n`), from the rows it returns (`_finished`). A caller that
    will still select rows from it -- a Hybrid merging its components and applying a limit --
    reads `method.unscored` instead and derives once, from the rows it finally returns."""

    @wraps(read)
    def stamped(self: Any, *args: Any, **kwargs: Any) -> Associations:
        return cast(Associations, self._finished(verified(self, *args, **kwargs)))

    def verified(self: Any, *args: Any, **kwargs: Any) -> Associations:
        found: Associations = read(self, *args, **kwargs)
        where = f"{type(self).__name__}.{read.__name__}'s answer"
        form = self._variant_axis.cpra_normal_form
        if len(found.variant_index) == 0:
            return replace(
                found,
                variant_space=self.variant_space,
                analysis_space=self.analysis_space,
                cpra_normal_form=form,
            )
        require_space(self.variant_space, found.variant_space, f"{where}'s variant_index")
        require_space(self.analysis_space, found.analysis_space, f"{where}'s analysis_index")
        return replace(found, cpra_normal_form=form)

    stamped.unscored = verified  # type: ignore[attr-defined]
    return cast(F, stamped)


def _reading[F: Callable[..., Any]](read: F) -> F:
    """A public read whose release's damage is raised as `UnreadableRelease`, naming the file or
    array whose read failed (`ogquery.opening.reading_release`, ogquery#69): one `try` around
    the call. Outermost, above `_stamped`, so what `_finished` reads is covered too; `wraps`
    keeps `_stamped`'s `unscored`."""

    @wraps(read)
    def reading(self: Any, *args: Any, **kwargs: Any) -> Any:
        with reading_release(self.store.path):
            return read(self, *args, **kwargs)

    return cast(F, reading)


def _require_reader_spaces(facade: Any, spaces: CellSpaces, reader: str) -> None:
    """A reader a facade opened numbers its cells as the facade numbers its indices: the
    reader learned its spaces from the release it opened, the facade from its axis and
    `analyses.tsv`, and an integer one hands the other means the same thing in both."""
    require_space(spaces.variant, facade.variant_space, f"{reader}'s variant rows")
    require_space(spaces.analysis, facade.analysis_space, f"{reader}'s Analyses")


class _StoreQueryBase:
    """What every adapter answers the same way: its tables, result resolution,
    and the context manager. `analyses_table()` returns every `analyses.tsv`
    column keyed by `analysis_index` (ADR-0034's unified schema every layout
    shares); a Hybrid reads the *shared* table (see `HybridStoreQuery`)."""

    _analyses: AnalysesIndex
    _variant_axis: AnyVariantAxis
    _top_hits: TopHitTiers
    store: StoreRelease
    #: Whether each Analysis is `variant_level`, by `analysis_index`, on a release that declares
    #: per-variant N (a Dense or Hybrid one, ADR 0006); None on every other, whose answers
    #: `_with_n` leaves as they are.
    _variant_level: np.ndarray | None = None

    @property
    def _scored(self) -> bool:
        """Whether the release's answers carry `r2_pred` and `effective_n`: its Dense grid or
        Ragged sequence is a 0.4.0 Reference-Completed component's (a Hybrid's: its Dense
        Component's, whose Overflow is observed by construction)."""
        raise NotImplementedError

    def _with_scores(self, found: Associations) -> Associations:
        """An answer with `effective_n` made from each Analysis's reference N
        (`AnalysesIndex.reference_ns`), derived once, after the rows are chosen. An empty
        answer of a scored release still carries the columns; an imputed row of an Analysis
        with no usable reference N is refused by name."""
        if not self._scored:
            return found
        if found.r2_code is None:
            found = found.unscored_as_observed()
        stores_n = self._stores_n
        return found.with_sample_sizes(
            self._analyses.reference_ns(stores_n=stores_n),
            lambda i: self._analyses.describe_reference_n(i, stores_n=stores_n),
            lambda i: self._analyses.analysis_id_of(i),
        )

    @property
    def _stores_n(self) -> bool:
        """Whether the release declares per-variant N: a Dense grid (`encoding.n_grid`), or a
        Ragged or Hybrid root's plane (`encoding.n`). Without it no Analysis keeps any."""
        encoding = self.store.manifest.encoding
        return encoding.n is not None or encoding.n_grid is not None

    def _finished(self, found: Associations) -> Associations:
        """An answer whose rows are chosen, given what is derived from them: `effective_n`
        (`_with_scores`) and `n` (`_with_n`). A facade `_answering_only` some Analyses drops
        every other Analysis's rows first, so nothing is derived from a row it drops."""
        if self._kept_analyses is not None:
            kept = self._kept_analyses[found.analysis_index.astype(np.int64)]
            found = found.take(np.flatnonzero(kept))
        return self._with_n(self._with_scores(found))

    #: Whether each Analysis's rows, by `analysis_index`, are kept by every answer
    #: (`_answering_only`); None on an ordinary facade, which answers every Analysis it is
    #: asked about.
    _kept_analyses: np.ndarray | None = None

    def _answering_only(self, kept: np.ndarray) -> Self:
        """This facade, its every association answer cut to the rows of the Analyses `kept`
        marks (bool, by `analysis_index`) before anything is derived from them: the source
        side of a splice's answer proof (`ogquery.digests.projected_arrays`, opengwasdb ADR
        0112 §8b), which compares only the rows of the Analyses the splice keeps, as the
        projection maps them (`digests._Projector.analyses`). A row of another Analysis --
        one the splice drops -- is never scored, so its Analysis's missing or malformed
        reference N cannot stop the proof; a kept Analysis's imputed row with none is
        refused by name as an ordinary read refuses it.

        The same readers, the same questions; this facade is not changed, and the one
        returned takes no `limit`: a limit before the cut could hide a kept Analysis's row
        that a dropped one displaced."""
        scoped = copy.copy(self)
        scoped._kept_analyses = np.asarray(kept, dtype=bool)
        return scoped

    def _with_n(self, found: Associations) -> Associations:
        """An answer with `n` and `n_basis` (`Associations.with_n`), on a release declaring
        per-variant N, applied once, after the rows are chosen; any other answer as it is.
        Only a `variant_level` Analysis's rows read a stored N (`_stored_n`)."""
        level = self._variant_level
        if level is None:
            return found
        analyses = found.analysis_index.astype(np.int64)
        flagged = level[analyses]
        stored = np.full(found.count, np.nan, dtype=np.float64)
        if flagged.any():
            stored[flagged] = self._stored_n(
                found.variant_index[flagged].astype(np.int64), analyses[flagged]
            )
        return found.with_n(
            stored, variant_level=level, sample_sizes=self._analyses.sample_sizes()
        )

    def _stored_n(self, variant_index: np.ndarray, analysis_index: np.ndarray) -> np.ndarray:
        """The stored N of `variant_level` Analyses' cells, NaN where none is stored."""
        raise NotImplementedError

    @property
    def variant_space(self) -> IndexSpace:
        """What this facade's `variant_index` numbers: the Store, release and axis (a
        Hybrid's shared axis; its Dense Component's panel rows are another). What an entry
        point's `expect_space=` is checked against (`ogquery.guard`)."""
        return self._variant_axis.index_space

    @property
    def analysis_space(self) -> IndexSpace:
        """What this facade's `analysis_index` numbers: the release's Analyses."""
        return self._analyses.index_space

    @property
    def release_id(self) -> str:
        return self.variant_space.release_id

    def close(self) -> None:
        """Close the facade. Its Variant Axis closes too, letting go of every memory map
        of the release's sidecars (`npy_sidecar.release_maps`), so once a facade is closed
        -- or its `with` block left -- the release's files can be replaced or deleted, on
        Windows as elsewhere. The zarr arrays hold no file open between reads."""
        raise NotImplementedError

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _stated_reference_ns(self, reference_ns: Mapping[str, float]) -> Self:
        """This facade, each Analysis `reference_ns` names read at the reference N stated for
        it (`AnalysesIndex.state_reference_ns`, which refuses one the release contradicts);
        closed and the refusal raised where it is refused (`query_release`)."""
        try:
            self._analyses.state_reference_ns(reference_ns, stores_n=self._stores_n)
        except BaseException:
            self.close()
            raise
        return self

    def variants_table(self) -> dict[int, dict[str, Any]]:
        """Return all variants keyed by variant_index."""
        return _variants_table(self._variant_axis)

    def _phewas_target(self, identifier: str) -> tuple[int | None, IdentifierResolution]:
        """The one row `identifier` names (the lowest, where an rsID names several, as
        `VariantAxis.index_of` chooses), and the diagnostics of a miss that is never bare
        (spec §4.0), and of a merged rsid's translation: resolved as `lookup` resolves, so no query
        drops them."""
        resolved = self._variant_axis.resolve_identifiers([identifier])
        found = resolved.indices
        return (int(found.min()) if len(found) else None), resolved

    def _joined(
        self, read: Callable[..., Associations], items: Iterable[str], **options: Any
    ) -> Associations:
        """`read(item, **options)` for each of `items`, the answers joined in the order asked:
        what `phewas` over several variants and `analysis` over several Analyses return."""
        parts = [read(item, **options) for item in items]
        return Associations.concat(
            parts, with_n=bool(parts) and all(part.n is not None for part in parts)
        )

    def _analyses_joined(self, analysis_ids: Sequence[str], **options: Any) -> Associations:
        """`analysis` over several Analyses: each one's rows read unscored and joined in the
        order asked, so the caller's `_stamped` derives `effective_n` and `n` once, from the
        joined rows, as it does for one Analysis (`_finished`). A part read through the
        stamped method would carry `n` already, which `Associations.with_n` refuses to apply
        twice (opengwas/ogquery#66)."""
        read = type(self).analysis.unscored  # type: ignore[attr-defined]
        return self._joined(partial(read, self), analysis_ids, **options)

    def variant_count(self) -> int:
        """The number of variants in the release (the Variant Axis's length)."""
        return int(self._variant_axis.n_variants)

    def variants(self, identifiers: list[str]) -> dict[int, dict[str, Any]]:
        """The `variants_table()` rows for rsIDs or ALIDs, keyed by variant_index.

        Every row a multi-allelic rsID names is returned, as `lookup` resolves it; an
        identifier the release lacks is absent, not an error.
        """
        axis = self._variant_axis
        resolved = axis.resolve_identifiers(identifiers)
        rows = _variant_rows(axis, resolved.indices)
        for miss in resolved.misses:
            log.warning("%s", VariantMissWarning(miss))
            warnings.warn(VariantMissWarning(miss), stacklevel=2)
        for alias in resolved.aliases:
            log.warning("%s", RsidAliasWarning(alias))
            warnings.warn(RsidAliasWarning(alias), stacklevel=2)
        return rows

    def variants_in_range(self, chromosome: str, start: int, end: int) -> dict[int, dict[str, Any]]:
        """The `variants_table()` rows at a position in ``[start, end]`` on `chromosome`,
        keyed by variant_index: the rows `range_phewas` reads."""
        axis = self._variant_axis
        return _variant_rows(axis, axis.range_indices(chromosome, start, end))

    def analyses_table(self) -> dict[int, dict[str, str]]:
        """Return all analyses keyed by analysis_index -- every analyses.tsv column."""
        return self._analyses.all()

    def _analysis_index(self, analysis_id: str) -> int:
        """`analysis_id`'s Store-local index; an Analysis the release does not hold raises
        `UnknownAnalysisError` (spec §19), never an empty answer."""
        return self._analyses.require_index(analysis_id)

    def _rho_resolved(self, ids: Iterable[str]) -> list[tuple[str, int]]:
        """Each of `ids` with its `analysis_index`, resolved once: an unknown one raises
        `UnknownAnalysisError` first, then one the Rho Matrix holds no Rho for raises
        `OverflowOnlyAnalysisError` (`_rho_leave_out`)."""
        resolved = [(aid, self._analysis_index(aid)) for aid in ids]
        leave_out = self._rho_leave_out()
        for aid, index in resolved:
            if index in leave_out:
                raise OverflowOnlyAnalysisError(aid)
        return resolved

    def _rho_leave_out(self) -> frozenset[int]:
        """The Analyses this release's Rho Matrix holds no Rho for: none, but on a Hybrid."""
        return frozenset()

    @_reading
    @_stamped
    def phewas(
        self, identifier: str | Sequence[str], *, threshold: float = 1.0,
        observed_only: bool = False,
    ) -> Associations:
        """One or more variants across every Analysis, in request order, with two-sided p <=
        `threshold`, |z| >= `z_critical(threshold)`, the cut a Top-Hit tier is built with (#59).

        `threshold` is in (0, 1]; at 1, the default, nothing is cut and a missing association
        stays, and below 1 a missing z is out. The answer carries the diagnostics of each
        miss or merged rsID's translation.
        """
        if not 0 < threshold <= 1:
            raise ValueError(f"a PheWAS threshold is a p-value in (0, 1], not {threshold!r}")
        if isinstance(identifier, str):
            found = self._phewas_read(identifier, observed_only=observed_only)
        else:
            found = self._joined(self._phewas_read, identifier, observed_only=observed_only)
        # Every association is a hit at 1: what a tier written for 1 would hold.
        return _at_threshold(found, threshold, 1.0)

    def _phewas_read(self, identifier: str, *, observed_only: bool) -> Associations:
        raise NotImplementedError

    def _optional_analysis_index(self, analysis_id: str | None) -> int | None:
        """`_analysis_index`, or None for no Analysis (every Analysis's top hits)."""
        return None if analysis_id is None else self._analysis_index(analysis_id)

    @overload
    def top_hits(
        self,
        *,
        analysis_id: str | None = None,
        analysis_ids: Sequence[str] | None = None,
        threshold: float = 5e-8,
        limit: int | None = None,
        rank: Rank = "genome",
        observed_only: bool = False,
        clump: Literal[False] = False,
        clump_options: TopHitClumpOptions | None = None,
    ) -> Associations: ...

    @overload
    def top_hits(
        self,
        *,
        analysis_id: str | None = None,
        analysis_ids: Sequence[str] | None = None,
        threshold: float = 5e-8,
        limit: int | None = None,
        rank: Rank = "genome",
        observed_only: bool = False,
        clump: Literal[True],
        clump_options: TopHitClumpOptions | None = None,
    ) -> ClumpedTopHits: ...

    @overload
    def top_hits(
        self,
        *,
        analysis_id: str | None = None,
        analysis_ids: Sequence[str] | None = None,
        threshold: float = 5e-8,
        limit: int | None = None,
        rank: Rank = "genome",
        observed_only: bool = False,
        clump: bool,
        clump_options: TopHitClumpOptions | None = None,
    ) -> Associations | ClumpedTopHits: ...

    @_reading
    def top_hits(
        self,
        *,
        analysis_id: str | None = None,
        analysis_ids: Sequence[str] | None = None,
        threshold: float = 5e-8,
        limit: int | None = None,
        rank: Rank = "genome",
        observed_only: bool = False,
        clump: bool = False,
        clump_options: TopHitClumpOptions | None = None,
    ) -> Associations | ClumpedTopHits:
        """Top Hits at two-sided p <= `threshold`, optionally clumped using the Analysis's
        LD Store. Give `analysis_id` for one Analysis or `analysis_ids` for several in
        Analysis order. With neither, the query covers every Analysis.

        The hits are read from the tightest stored Top-Hit tier at or above `threshold`
        (`ogquery.top_hits.index_tier`) and cut at it, |z| >= `z_critical(threshold)`, so
        any threshold a tier covers is answered exactly. A Dense or Hybrid release refuses
        one looser than every tier it stores (`UnstoredThresholdError`); a Ragged one scans
        its sequence instead.

        `rank` orders them and says what `limit` keeps (`ogquery.ordering.Rank`):
        ``"genome"``, genomic order and the answer's first `limit` rows; ``"strength"``, each
        Analysis's strongest first and each Analysis's `limit` strongest. `observed_only`
        applies before the limit. The answer's `truncated` says whether the limit left
        any hit out. A clumped result is in genomic order and applies the limit to complete
        clumps and individual rows outside any clump. Without explicit LD options a tighter
        threshold filters the stored Clumps and recounts their members (#50).
        """
        if limit is not None and self._kept_analyses is not None:
            raise ValueError(
                "a facade answering only some Analyses takes no limit: the limit would apply "
                "before their rows are cut from the others (`_answering_only`)"
            )
        if analysis_ids is not None and analysis_id is not None:
            raise ValueError("give analysis_id or analysis_ids, not both")
        ids = [analysis_id] if analysis_ids is None else self._in_analysis_order(analysis_ids)
        if not clump:
            if clump_options is not None:
                raise ValueError("clump_options requires clump=True")
            found = self._several_top_hits(ids, threshold, observed_only)
            return self._finished(rank_top_hits(found, limit=limit, rank=rank))
        if rank != "genome":
            raise ValueError(
                'a clumped answer is in genomic order: rank="strength" needs clump=False'
            )
        clumped = self._clumped_rows(ids, threshold, clump_options)._finish(
            observed_only=observed_only, limit=limit
        )
        return self._finished_clumps(clumped)

    def _clumped_rows(
        self, ids: Sequence[str | None], threshold: float, options: TopHitClumpOptions | None
    ) -> ClumpedTopHits:
        """The clumped answer for `ids` (None for every Analysis), its rows chosen and nothing
        derived from them: `_finished_clumps` derives, once a caller has chosen the rows it
        returns (`ogquery.clumped_top_hits.stored_clumps_of`)."""
        parts = [self._clumped_top_hits(one, threshold, options) for one in ids]
        return concatenate(parts, parts[0].associations)

    def _finished_clumps(self, clumped: ClumpedTopHits) -> ClumpedTopHits:
        """`clumped` with `effective_n` and `n` derived from its rows (`_finished`). A facade
        `_answering_only` some Analyses drops the others' rows first, from every column of the
        clumped answer, so its rows and its clump details stay aligned."""
        if self._kept_analyses is not None:
            kept = self._kept_analyses[clumped.associations.analysis_index.astype(np.int64)]
            clumped = clumped._take(np.flatnonzero(kept))
        return replace(clumped, associations=self._finished(clumped.associations))

    def _in_analysis_order(self, analysis_ids: Sequence[str]) -> list[str | None]:
        """`analysis_ids` once each, in Analysis order; an unknown one raises
        `UnknownAnalysisError`; an empty list is refused, not read as every Analysis."""
        if not analysis_ids:
            raise ValueError("analysis_ids is empty: leave it out for every Analysis")
        found = {self._analysis_index(one): one for one in analysis_ids}
        return [found[index] for index in sorted(found)]

    def _several_top_hits(
        self, ids: list[str | None], threshold: float, observed_only: bool,
    ) -> Associations:
        """Join the unscored rows before ranking and limiting. Only the final rows need
        `effective_n`."""
        parts = [
            self._top_hits_associations.unscored(  # type: ignore[attr-defined]
                self, analysis_id=one, threshold=threshold, observed_only=observed_only,
            )
            for one in ids
        ]
        return parts[0] if len(parts) == 1 else Associations.concat(
            parts, with_n=parts[0].n is not None,
        )

    def _top_hits_associations(
        self,
        *,
        analysis_id: str | None = None,
        analyses: range | None = None,
        threshold: float,
        observed_only: bool = False,
    ) -> Associations:
        """Every hit at `threshold`, in genomic order, `observed_only` applied (`top_hits`): of
        one Analysis, of a run of adjacent ones by index (`analyses`, which a stored tier
        answers as one slice; #84), or of them all."""
        raise NotImplementedError

    def _clump_tiers(self) -> tuple[TopHitTiers, ...]:
        return (self._top_hits,)

    def _clump_writer_order(self, rows: Associations) -> np.ndarray | None:
        """The order the writer of the stored Clumps numbered each Analysis's rows in, None for
        the genomic order `rows` are in."""
        return None

    def _clumped_top_hits(
        self, analysis_id: str | None, threshold: float, options: TopHitClumpOptions | None,
    ) -> ClumpedTopHits:
        if threshold < CLUMPS_THRESHOLD and options in (None, TopHitClumpOptions()):
            # The stored Clumps are the 5e-8 tier's; a stricter threshold keeps their hits at it.
            # With LD options named the hits at the threshold are clumped as they are.
            return self._clumped_top_hits(
                analysis_id, CLUMPS_THRESHOLD, options
            ).at_threshold(threshold)
        if analysis_id is None:
            analyses = sorted(self._analyses.items())
        else:
            index = self._analysis_index(analysis_id)
            analysis = self._analyses.by_id(analysis_id)
            assert analysis is not None
            analyses = [(index, analysis)]
        tiers = (
            [tiers.clumps_tier() for tiers in self._clump_tiers()]
            if selects_clumps_tier(threshold) else []
        )
        # Unscored: `top_hits` scores the rows it returns, after `observed_only` and `limit`.
        associations = self._top_hits_associations.unscored(  # type: ignore[attr-defined]
            self, analysis_id=analysis_id, threshold=threshold,
        )
        parts = []
        clumper = TopHitClumper(self.store, self._variant_axis, options)
        for index, analysis in analyses:
            rows = associations
            if analysis_id is None:
                bounds = np.searchsorted(associations.analysis_index, [index, index + 1])
                rows = associations.take(slice(*bounds))
            clumps = [
                tier.clumps(index, expect_space=self.analysis_space) if tier is not None else None
                for tier in tiers
            ]
            # The stored Clumps are of the tier's every row of this Analysis: they answer only
            # when the cut at `threshold` left that slice whole (#59). Otherwise the rows are
            # clumped on the fly, as the stored configuration records.
            stored_rows = sum(len(part.lead) for part in clumps if part is not None)
            parts.append(clumper.clump_analysis(
                rows, clumps, analysis, writer_order=self._clump_writer_order(rows),
                whole=stored_rows == rows.count,
            ))
        return concatenate(parts, associations)

    def resolve(
        self, result: Mapping[str, np.ndarray], *, include_variant_info: bool = False
    ) -> Iterator[dict[str, object]]:
        """Resolve a raw (index-keyed) result to human-readable rows (issue #104);
        see `ogquery.resolve.resolve_rows`.

        This is how a Top Hit gets its public identity. `result` is one this query returned
        (stamped with this release's spaces); any other is refused. Each row carries
        `chromosome`, `position` and a key whose column name states the convention: `alid`
        with `effect_allele` and `other_allele` at 0.3.0, `cpra` with `ref` and `alt` at
        0.4.0. `include_variant_info=True` adds `rsid` and `source_alid` (`source_cpra` at
        0.4.0). A variant index outside the release's space is refused."""
        return resolve_rows(
            self._analyses, self._variant_axis, result, include_variant_info=include_variant_info
        )


def _variant_level(analyses: AnalysesIndex, n_grid: NGridEncoding, source: str) -> np.ndarray:
    """Whether each Analysis is `variant_level` (`AnalysesIndex.variant_level`), refusing a
    release whose `n` grid and scopes disagree (spec §8, `dense_sample_size.scope`): a
    column for an Analysis that is not `variant_level`, or one that is with no column. Its
    answers would otherwise read one Analysis's N as another's, or invent none."""
    flagged = analyses.variant_level()
    rows = analyses.all()

    def named(index: int) -> str:
        row = rows.get(index)
        return f"{index} ({row['analysis_id']})" if row else f"{index} (no Analysis)"

    columns = set(n_grid.analysis_index)
    level = set(np.flatnonzero(flagged).tolist())
    for index in sorted(columns - level):
        raise ValueError(
            f"{source}: the n grid has a column for Analysis {named(index)}, which is not "
            "sample_size_scope=variant_level (spec §8)"
        )
    for index in sorted(level - columns):
        raise ValueError(
            f"{source}: Analysis {named(index)} is sample_size_scope=variant_level but has "
            "no column of the n grid (spec §8)"
        )
    return flagged


def _refuse_flagged_without_n(analyses: AnalysesIndex, store: StoreRelease, source: str) -> None:
    """A 0.4.0 Dense or Hybrid release that declares no per-variant N states every
    Analysis's scope all the same, read by the one parser (`AnalysesIndex.variant_level`,
    which refuses one that is neither), and holds no `variant_level` Analysis (spec §8): one
    that does has lost its N, and answering with its `sample_size` would read as N it never
    had (ADR 0006 §6). A 0.3-series release writes its scopes as its manifest gave them,
    with no N to keep, so it is not asked."""
    if not carries_cpra(store.manifest.format_version):
        return
    rows = analyses.all()
    for index in np.flatnonzero(analyses.variant_level()).tolist():
        raise ValueError(
            f"{source}: Analysis {index} ({rows[index]['analysis_id']}) is "
            "sample_size_scope=variant_level, but the release declares no per-variant N "
            "(encoding.n_grid, or a Hybrid's encoding.n): its N is missing (spec §8)"
        )


class StoreQuery(_StoreQueryBase):
    """Public query object that hides the physical store layout — Dense stores."""

    def __init__(
        self,
        store: StoreRelease,
        *,
        variant_axis: AnyVariantAxis | None = None,
        analyses: AnalysesIndex | None = None,
        _component: bool = False,
    ):
        """`variant_axis` and `analyses`, when given, are read in place of the release's
        own and are not closed with it: a Hybrid hands its Dense Component its shared
        Analyses and its shared axis seen in panel rows (#472). `_component` says the
        query is a Hybrid's Dense Component's, whose answers the Hybrid gives `n`, once,
        merged (`HybridStoreQuery`)."""
        self.store = store
        scope = store._scope
        self._analyses = (
            analyses
            if analyses is not None
            else AnalysesIndex(store.path, table=store.analyses_path, _scope=scope)
        )
        self._root = store.arrays()
        # The Store Variant Table, with a 0.2 release's `index.sqlite`
        # `variant_aliases` for an rsid the rsid index does not hold; both closed
        # with the axis. A 0.3.0 release has neither the table nor the fallback.
        self._owns_axis = variant_axis is None
        self._variant_axis = (
            variant_axis
            if variant_axis is not None
            else store.variant_axis(aliases=carries_variant_aliases(store.manifest.format_version))
        )
        # Every association read goes through the grid reader: the store's
        # declared encoding (ADR 0037) and the presence rule (ADR 0070) are
        # applied there, once, rather than at each result site.
        self._grid = DenseGridReader.open(
            self._root,
            store.manifest.encoding,
            source=f"Dense Store Release {store.path}",
            requires_mask=_is_completed(store),
            _scope=scope,
        )
        _require_reader_spaces(self, self._grid.spaces, f"Dense Store Release {store.path}")
        #: Its Indexed Variant Subsets, by name, as each is first asked (`_subset`).
        self._subsets: dict[str, SubsetReader] = {}
        self._rho_reader: DenseRhoReader | None = (
            DenseRhoReader(self._root["rho"], self._grid.n_analyses, _scope=scope)
            if "rho" in self._root
            else None
        )
        self._top_hits = store.top_hit_tiers(self._root)
        n_grid = store.manifest.encoding.n_grid
        self._n_grid: DenseNGrid | None = None
        if not _component:
            source = f"Dense Store Release {store.path}"
            if store.manifest.encoding.n is not None:
                raise ValueError(
                    f"{source}: it declares an n plane (encoding.n), which only a Ragged "
                    "component keeps; a Dense release keeps its N in encoding.n_grid (spec §6a)"
                )
            if n_grid is None:
                _refuse_flagged_without_n(self._analyses, store, source)
            else:
                self._n_grid = self._open_n_grid()
                self._variant_level = _variant_level(self._analyses, n_grid, source)

    @property
    def _scored(self) -> bool:
        return self._grid.scored

    def _open_n_grid(self) -> DenseNGrid | None:
        """The `n` grid this grid's plan declares (`encoding.n_grid`), opened and checked
        against the grid, or None for none: a Hybrid reads its Dense Component's. Private: the
        grid's `read` takes rows and Analyses with no index space, so only the facade asks it,
        with an answer's verified rows (`_stored_n`)."""
        declared = self.store.manifest.encoding.n_grid
        if declared is None:
            return None
        return DenseNGrid(
            self._root, declared, self._grid.n_variants, source=f"Dense grid {self.store.path}"
        )

    def _stored_n(self, variant_index: np.ndarray, analysis_index: np.ndarray) -> np.ndarray:
        assert self._n_grid is not None
        return self._n_grid.read(variant_index, analysis_index)

    def close(self) -> None:
        if self._owns_axis:
            self._variant_axis.close()

    def rho_reader(self) -> DenseRhoReader | None:
        """The Rho Matrix this grid carries (ADR 0025), as opened with the query, or None
        without one: a Hybrid's query answers from its Dense Component's rather than
        loading the packed arrays a second time (#496)."""
        return self._rho_reader

    @_reading
    @_stamped
    def analysis(
        self,
        analysis_id: str | Sequence[str],
        *,
        observed_only: bool = False,
        # Dense may carry one; decode it instead of the primary planes (#265).
        indexed_subset: str | None = None,
    ) -> Associations:
        """Return every present association of one analysis.

        With `indexed_subset`, read the Analysis's full statistics from the
        named Indexed Variant Subset (ADR 0061, issue #265) instead of the
        primary planes. The result is identical to filtering the ordinary
        result to the subset's Variant Indices; an unknown, incomplete, stale or
        invalid subset raises rather than falling back to the slow path.

        Given several Analysis IDs, the answers joined in the order asked.
        """
        if not isinstance(analysis_id, str):
            return self._analyses_joined(
                analysis_id, observed_only=observed_only, indexed_subset=indexed_subset
            )
        if indexed_subset is not None:
            return self._indexed_analysis(analysis_id, indexed_subset, observed_only=observed_only)
        col = self._analysis_index(analysis_id)
        return self._grid.read(
            Cells.analysis(col), observed_only=observed_only, expect_spaces=self._grid.spaces
        )

    def _indexed_analysis(
        self, analysis_id: str, subset_name: str, *, observed_only: bool
    ) -> Associations:
        """One Analysis's full statistics over a named Indexed Variant Subset.

        Precedence: the named subset is resolved and structurally validated
        **before** the Analysis ID is looked up, so a typo'd, stale or corrupt
        selector always fails even when the Analysis is also unknown -- the
        caller explicitly asked for an indexed answer, and an unknown ID does
        not excuse the selector.  A *valid* subset with an unknown Analysis ID
        raises `UnknownAnalysisError`, as the ordinary read does.
        """
        subset = self._subset(subset_name)
        col = self._analysis_index(analysis_id)
        return subset.read(
            Cells.analysis(col), observed_only=observed_only, expect_spaces=subset.spaces
        )

    def _subset(self, name: str) -> SubsetReader:
        """The named Indexed Variant Subset, opened and validated on first use and kept with
        the query, as its other readers are; one that is refused is not kept."""
        subset = self._subsets.get(name)
        if subset is None:
            subset = SubsetReader.open(self.store.path, name)
            _require_reader_spaces(self, subset.spaces, f"Indexed Variant Subset {name!r}")
            if subset.scored != self._grid.scored and self._grid.has_imputed:
                raise ValueError(
                    f"Indexed Variant Subset {name!r} carries "
                    f"{'r2_pred' if subset.scored else 'imputed'} but the grid it indexes carries "
                    f"{'r2_pred' if self._grid.scored else 'imputed'}"
                )
            self._subsets[name] = subset
        return subset

    def _phewas_read(self, identifier: str, *, observed_only: bool) -> Associations:
        """Every association of the one variant `identifier` names (`phewas`)."""
        index, resolved = self._phewas_target(identifier)
        if index is None:
            return replace(
                Associations.empty(), misses=resolved.misses, aliases=resolved.aliases
            )
        read = self._phewas_at(index, observed_only=observed_only)
        return replace(read, misses=resolved.misses, aliases=resolved.aliases)

    def _phewas_at(self, variant_index: int, *, observed_only: bool = False) -> Associations:
        """`phewas` for a variant already named by Store-local Variant Index.

        What a Hybrid asks of its Dense Component, after naming the panel row itself.
        """
        return self._grid.read(
            Cells.variants([variant_index]),
            observed_only=observed_only,
            expect_spaces=self._grid.spaces,
        )

    @_reading
    @_stamped
    def range_phewas(
        self, chromosome: str, start: int, end: int, *, observed_only: bool = False
    ) -> Associations:
        """Return present associations for all variants in a genomic range (regional PheWAS)."""
        return self._range_at(
            self._variant_axis.range_indices(chromosome, start, end), observed_only=observed_only
        )

    def _range_at(self, rows: np.ndarray, *, observed_only: bool = False) -> Associations:
        """`range_phewas` for the rows a range already named, ascending.

        What a Hybrid asks of its Dense Component, after naming the panel rows itself.
        """
        if len(rows) == 0:
            return Associations.empty()
        return self._grid.read(
            Cells.variants(rows), observed_only=observed_only, expect_spaces=self._grid.spaces
        )

    @_reading
    @_stamped
    def lookup(
        self, identifiers: list[str], analysis_ids: list[str], *, observed_only: bool = False
    ) -> Associations:
        """Return present associations for a specific variant × analysis set, Analysis-major."""
        # Row-index resolution only -- no VariantRecord materialisation, no
        # per-identifier variants.tsv.gz open (issue #3).
        resolved = self._variant_axis.resolve_identifiers(identifiers)
        found = self._lookup_at(resolved.indices, analysis_ids, observed_only=observed_only)
        return replace(found, misses=resolved.misses, aliases=resolved.aliases)

    def _lookup_at(
        self, rows: np.ndarray, analysis_ids: list[str], *, observed_only: bool = False
    ) -> Associations:
        """`lookup` for variants already named by Store-local Variant Index.

        What `lookup` does once it has resolved its identifiers, and what a Hybrid
        asks of its Dense Component after naming the panel rows itself.
        """
        cols = [self._analysis_index(aid) for aid in analysis_ids]
        if not len(rows) or not cols:
            return Associations.empty()
        # Surgical orthogonal read: only the chunks intersecting the requested
        # rows × cols, not the full analysis width per row (issue 052).
        return self._grid.read(
            Cells.cross(rows, cols), observed_only=observed_only, expect_spaces=self._grid.spaces
        )

    @_stamped
    def _top_hits_associations(
        self,
        *,
        analysis_id: str | None = None,
        analyses: range | None = None,
        threshold: float = 5e-8,
        observed_only: bool = False,
    ) -> Associations:
        """Return genomic-order top hits, optionally for one analysis.

        A Dense release answers from its Top-Hit Index and never scans the grid
        (#483): the tightest stored tier at or above `threshold`, cut at it; with no tier
        that loose, `UnstoredThresholdError` names the tiers there are, and an unknown
        `analysis_id` raises `UnknownAnalysisError`. A tier without per-Analysis offsets
        still answers one Analysis, by filtering its rows.
        """
        asked = analyses if analyses is not None else self._optional_analysis_index(analysis_id)
        stored, tier = self._top_hits.require_at_or_above(threshold)
        record = self._top_hit_record(
            tier, tier.read(asked, expect_space=tier.index_space)
        )
        return _at_threshold(record, threshold, stored).observed_only(observed_only)

    def _top_hit_record(self, tier: TopHitTier, rows: TierRows) -> Associations:
        """A tier's rows as a record, each field read once.

        A current index carries `se`, `eaf` and, on a release with an imputed
        mask, `imputed`, and the grid is not touched. An older one lacks some,
        and the grid answers them at the hits' own cells in one read, shared
        between SE decoding and the `eaf` column (#253).
        """
        se, eaf, imputed = rows.se, rows.eaf, rows.imputed
        _require_tier_mask(tier, self._grid.mask_name, f"Top-Hit Index of {self.store.path}")
        if se is None or eaf is None or (imputed is None and self._grid.has_imputed):
            cells = self._grid.inspect(
                Cells.pairs(rows.variant_index, rows.analysis_index),
                expect_spaces=self._grid.spaces,
            )
            se = cells.se if se is None else se
            eaf = cells.eaf if eaf is None else eaf
            imputed = cells.flags if imputed is None else imputed
        found = Associations.from_decoded(
            rows.variant_index,
            rows.analysis_index,
            rows.z,
            se,
            eaf,
            imputed,
            source=f"Top-Hit Index of {self.store.path}",
            scored=self._grid.scored,
        )
        return replace(
            found,
            variant_space=self._grid.spaces.variant,
            analysis_space=self._grid.spaces.analysis,
        )

    @_reading
    def rho(self, *ids: str) -> dict[str, np.ndarray]:
        """Long-format pairwise Rho for a set of Analysis IDs (positional, or a
        single iterable of IDs); self-pairs excluded. Empty when the store has
        no Rho Matrix (opt-in, ADR 0025); an unknown ID raises `UnknownAnalysisError`."""
        return _rho_answer(self._rho_reader, self._rho_resolved(_rho_ids(ids)))

    @_reading
    def rho_row(self, analysis_id: str) -> dict[str, np.ndarray]:
        """One Analysis's Rho and support against every other Analysis."""
        ((_, idx),) = self._rho_resolved([analysis_id])
        return _rho_row_answer(self._rho_reader, idx, self._analyses.all())

    @_reading
    def rho_matrix(self, ids: list[str] | None = None) -> dict[str, np.ndarray]:
        """Wide-format Rho: the full symmetric matrix (diagonal 1.0), or the
        dense submatrix for a given vector of Analysis IDs, in that order."""
        resolved = None if ids is None else self._rho_resolved(ids)
        return _rho_matrix_answer(self._rho_reader, resolved, self._analyses.all())


def _analysis_major(found: Associations, requested: list[int]) -> Associations:
    """`found`'s rows grouped by Analysis, in the order `requested` first names each.

    Within an Analysis the rows keep their order, so a Hybrid lookup lists the
    Dense Component's rows before the Overflow's -- each component's own order --
    and every layout's `lookup()` is Analysis-major (ADR 0070).
    """
    if not found.count:
        return found
    order = list(dict.fromkeys(requested))
    rank = np.full(max(order, default=0) + 1, len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return found.take(np.argsort(rank[found.analysis_index], kind="stable"))


def _refuse_indexed_subset(store_path: Path, layout: str, subset_name: str) -> NoReturn:
    """Refuse a subset selector on a layout that cannot carry one (ADR 0061).

    A caller who explicitly names a subset must never be answered from the
    primary path (issue #265): silently ignoring the selector would look like a
    successful indexed query while reading the slow matrix underneath.
    """
    raise IndexedSubsetLayoutError(
        f"release {store_path} has {layout} layout; an Indexed Variant Subset "
        f"({subset_name!r}) is Dense-only and cannot be used here"
    )


class RaggedStoreQuery(_StoreQueryBase):
    """Public query object that hides the physical store layout — Ragged stores."""

    def __init__(self, store: StoreRelease):
        self.store = store
        # Only a Dense component declares an `n` grid; a Ragged release's N is its `n`
        # plane's, so one that declares a grid is refused, not read without it (spec §6a).
        if store.manifest.encoding.n_grid is not None:
            raise ValueError(
                f"Ragged Store Release {store.path}: it declares an n grid (encoding.n_grid), "
                "which only a Dense component declares; a Ragged release keeps its N in "
                "encoding.n (spec §6a)"
            )
        self._variant_axis = store.variant_axis(aliases=False)
        self._reader = CsrReader.open(
            store.path,
            store.manifest.encoding,
            source=f"Ragged Store Release {store.path}",
            requires_mask=_is_completed(store),
        )
        # Absence is an error: a release without the variant index is refused
        # with an instruction to build it (ADR 0060).
        self._reader.open_variant_index(self._variant_axis.n_variants)
        self._csr = self._reader.structure
        #: The Top-Hit reads' reader: the same, reading no `n` plane (`_ragged_top_hits`).
        self._hit_reader = self._reader.without_n()
        self._analyses = AnalysesIndex(store.path)
        _require_reader_spaces(self, self._reader.spaces, f"Ragged Store Release {store.path}")
        self._top_hits = store.top_hit_tiers()
        # Every result carries `n` exactly when the release has the plane, so a
        # caller can tell "no sample sizes here" from "no rows" (ADR 0067).
        self._has_n = self._reader.carries_n

    @property
    def _scored(self) -> bool:
        return self._reader.scored

    def _empty(self) -> Associations:
        return Associations.empty(with_n=self._has_n)

    def close(self) -> None:
        self._variant_axis.close()

    @_reading
    @_stamped
    def analysis(
        self,
        analysis_id: str | Sequence[str],
        *,
        observed_only: bool = False,
        # Ragged carries no Indexed Variant Subsets; a selector is refused (#265).
        indexed_subset: str | None = None,
    ) -> Associations:
        """All associations for one analysis (analysis_id lookup).

        Indexed Variant Subsets are Dense-only (ADR 0061), so a
        selector naming one is refused rather than ignored (#265). Given several Analysis IDs,
        the answers joined in the order asked.
        """
        if not isinstance(analysis_id, str):
            return self._analyses_joined(
                analysis_id, observed_only=observed_only, indexed_subset=indexed_subset
            )
        if indexed_subset is not None:
            _refuse_indexed_subset(self.store.path, "Ragged", indexed_subset)
        idx = self._analysis_index(analysis_id)
        return self._reader.read(
            Cells.analysis(idx), observed_only=observed_only, expect_spaces=self._reader.spaces,
            n_members=self._kept_analyses,
        )

    @_reading
    @_stamped
    def range_phewas(
        self, chromosome: str, start: int, end: int, *, observed_only: bool = False
    ) -> Associations:
        """All associations where the variant falls in [start, end] (regional PheWAS).

        Read from the by-variant index (ADR 0060): the block spanning the
        range's variants, filtered to them when they are not contiguous.
        """
        variant_indices = self._variant_axis.range_indices(chromosome, start, end)
        if len(variant_indices) == 0:
            return self._empty()
        return self._reader.read(
            Cells.variants(variant_indices),
            observed_only=observed_only,
            expect_spaces=self._reader.spaces,
            n_members=self._kept_analyses,
        )

    def _analysis_indices_in_range(self, chromosome: str, start: int, end: int) -> list[int]:
        """Analysis indices whose Trait position falls in [start, end] --
        analyses.tsv's own trait_chr/trait_bp columns are the sole source of
        truth for this (ADR-0034, issue #69); this scans the already
        store-open-time-loaded AnalysesIndex rather than a second,
        independently-shaped tabix-indexed position file."""
        matches = []
        for index, row in self._analyses.items():
            bp = row.get("trait_bp") or ""
            if row.get("trait_chr") == chromosome and bp and start <= int(bp) <= end:
                matches.append(index)
        return matches

    @_reading
    @_stamped
    def range_by_analysis(
        self, chromosome: str, start: int, end: int, *, observed_only: bool = False
    ) -> Associations:
        """All associations for analyses whose probe/TSS falls in [start, end]."""
        analysis_indices = self._analysis_indices_in_range(chromosome, start, end)
        if not analysis_indices:
            return self._empty()
        return self._reader.read(
            Cells.analyses(analysis_indices),
            observed_only=observed_only,
            expect_spaces=self._reader.spaces,
            n_members=self._kept_analyses,
        )

    def _phewas_read(self, identifier: str, *, observed_only: bool) -> Associations:
        """Every association of the one variant `identifier` names (`phewas`)."""
        index, resolved = self._phewas_target(identifier)
        if index is None:
            return replace(self._empty(), misses=resolved.misses, aliases=resolved.aliases)
        read = self._reader.read(
            Cells.variants([index]), observed_only=observed_only,
            expect_spaces=self._reader.spaces, n_members=self._kept_analyses,
        )
        return replace(read, misses=resolved.misses, aliases=resolved.aliases)

    @_stamped
    def _top_hits_associations(
        self,
        *,
        analysis_id: str | None = None,
        analyses: range | None = None,
        threshold: float = 5e-8,
        observed_only: bool = False,
    ) -> Associations:
        """Associations passing a significance threshold, in genomic order
        (analysis_index, then variant_index) -- the "analysis_index,
        variant_index" order the top-hit index itself is built in (see
        ``group.attrs["order"]`` in ``layouts/*/top_hits.py``), observed_only applied.

        Uses the precomputed top-hit index when one is at or above the threshold (fast
        path, cut at it); falls back to a full CSR scan otherwise. The two paths return
        the same shape of answer for the same call.
        """
        return _ragged_top_hits(
            self._top_hits,
            self._hit_reader,
            self._csr,
            threshold,
            analyses if analyses is not None else self._optional_analysis_index(analysis_id),
            observed_only=observed_only,
            source=f"Top-Hit Index of {self.store.path}",
        )

    def _with_n(self, found: Associations) -> Associations:
        """A Top-Hit answer, read without `n` (`_ragged_top_hits`), given its plane's `n` for
        the rows it returns, once they are chosen; every other read carries the plane's `n`
        as it reads, and is as it is. A release without the plane has no `n` to give."""
        if not self._has_n or found.n is not None:
            return found
        n = self._csr.n_pairs(
            found.variant_index, found.analysis_index, expect_spaces=self._reader.spaces
        )
        return replace(found, n=n)

    @_reading
    @_stamped
    def lookup(
        self, identifiers: list[str], analysis_ids: list[str], *, observed_only: bool = False
    ) -> Associations:
        """Associations for a specific variant × analysis set, Analysis-major.

        Each requested Analysis's sorted segment is binary-searched for the
        wanted variants (O(log) chunk reads), rather than the Analysis being
        decoded whole and `np.isin`-ed. The cost is the requested variants and
        Analyses, not the store and not the requested Analyses' sizes (#252).
        Requested Analysis order and duplicates carry through; a request that
        resolves nothing yields the empty result.
        """
        analyses = [self._analysis_index(aid) for aid in analysis_ids]
        resolved = self._variant_axis.resolve_identifiers(identifiers)
        if not len(resolved.indices):
            return replace(self._empty(), misses=resolved.misses, aliases=resolved.aliases)
        wanted = np.array(sorted({int(i) for i in resolved.indices}), dtype=np.int32)
        read = self._reader.read(
            Cells.cross(wanted, analyses),
            observed_only=observed_only,
            expect_spaces=self._reader.spaces,
            n_members=self._kept_analyses,
        )
        return replace(read, misses=resolved.misses, aliases=resolved.aliases)


class HybridStoreQuery(_StoreQueryBase):
    """Query facade for a Hybrid store (ADR 0026).

    A thin integration layer: it dispatches to the nested Dense Component's
    ``StoreQuery`` (on-panel variants) and to the Ragged Overflow reader
    (off-panel variants), remaps the Dense Component's panel-local
    ``variant_index`` onto the shared variant index space, and concatenates. A
    variant is in exactly one component (on-panel xor off-panel), so results are
    a plain union with no dedup.
    """

    def __init__(self, store: StoreRelease):
        self.store = store
        scope = store._scope
        self._dense_store = store._dense_component_for_query()
        component_identity = self._dense_store._scope.identity
        if component_identity != scope.identity:
            raise ValueError(
                f"the Dense Component at {self._dense_store.path} is "
                f"{component_identity}, not the Hybrid's "
                f"{scope.identity}: its Analysis indices would be a different "
                "release's"
            )
        self._dense_to_shared = load_release_array(dense_to_shared_path(store.path)).astype(
            "int32"
        )
        # The Overflow at store/data.zarr/ragged.
        # The Overflow is observed by construction (ADR 0026): it never carries an
        # imputed mask, even in a Reference-Completed release, so it reads without one.
        # It reads no `n` plane: a Hybrid's `n` is `_with_n`'s, which gathers the plane at its
        # flagged Analyses' rows alone (`_overflow_n`, through the sequence reader's
        # `n_pairs`), so an unflagged one reads no N (#66).
        self._overflow = CsrReader.open(
            store.path,
            store.manifest.encoding,
            source=f"Ragged Overflow of {store.path}",
            requires_mask=False,
            _scope=scope,
            read_n=False,
        )
        self._csr = self._overflow.structure
        self._analyses = AnalysesIndex(store.path, _scope=scope)  # shared analyses.tsv
        # The shared union table; `variant_aliases` as for a Dense release.
        shared = store.own_variant_axis(
            aliases=carries_variant_aliases(store.manifest.format_version)
        )
        self._variant_axis = shared
        # The Dense Component reads the shared Analyses and the shared axis in its
        # panel rows, on every format: an identifier, a range and a resolved row are
        # each answered once, by the shared indexes (#472). It never opens an axis of
        # its own, which a 0.3.0 Dense Component does not carry and a 0.2 one may let
        # fall out of step with the shared table (#481).
        self._dense = StoreQuery(
            self._dense_store,
            variant_axis=PanelVariantAxis(shared, self._dense_to_shared),
            analyses=self._analyses,
            _component=True,
        )
        self._overflow.open_variant_index(self._variant_axis.n_variants)
        _require_reader_spaces(self, self._overflow.spaces, f"Ragged Overflow of {store.path}")
        self._top_hits = store.top_hit_tiers()  # overflow's own tiers
        # The Dense Component's Rho Matrix, as its query opened it: read once (#496).
        self._rho_reader = self._dense.rho_reader()
        # Per-variant N, one half per component (spec §6a): the Dense Component's grid and
        # the root's Overflow plane, both declared or neither, and each only where it lives.
        n_grid, n_plane = self._dense_store.manifest.encoding.n_grid, store.manifest.encoding.n
        if store.manifest.encoding.n_grid is not None:
            raise ValueError(
                f"Hybrid Store Release {store.path}: its root declares an n grid "
                "(encoding.n_grid), which only its Dense Component declares (spec §6a)"
            )
        if self._dense_store.manifest.encoding.n is not None:
            raise ValueError(
                f"Hybrid Store Release {store.path}: its Dense Component declares an n plane "
                "(encoding.n), which only its root's Overflow declares (spec §6a)"
            )
        if (n_grid is None) != (n_plane is None):
            raise ValueError(
                f"Hybrid Store Release {store.path} declares "
                f"{'an n grid in its Dense Component' if n_grid else 'an n plane at its root'} "
                "and not the other half: a Hybrid keeps its N in both components or "
                "neither (spec §6a, hybrid.plan)"
            )
        self._n_grid: DenseNGrid | None = None
        if n_grid is None:
            _refuse_flagged_without_n(self._analyses, store, f"Hybrid Store Release {store.path}")
        else:
            # The Overflow's plane was checked when its sequence opened (`RaggedCSRReader`).
            self._n_grid = self._dense._open_n_grid()
            self._variant_level = _variant_level(
                self._analyses, n_grid, f"Hybrid Store Release {store.path}"
            )

    @property
    def _scored(self) -> bool:
        return self._dense._scored

    def close(self) -> None:
        self._dense.close()
        self._variant_axis.close()

    # ── shared tables ────────────────────────────────────────────────────────
    # `analyses_table()`, `variants_table()` and `resolve()` are the base
    # class's, over the *shared* tables this facade opened, on every format.
    # Before 0.3.0 a Hybrid release also carried a copy of each under `dense/`:
    # its `analyses.tsv` counted only that component's on-panel top hits, so it
    # undercounted `n_hits_*` for any Analysis with off-panel hits (issue #107),
    # and a completed release's variant table lost rsIDs the shared one kept
    # (#481). From 0.3.0 neither copy ships (#472). Results resolve against the
    # shared variant table, the `variant_index` space they are remapped into.

    # ── Rho Matrix (ADR 0025; a Hybrid's is its Dense Component's, #496) ──────
    # Read from the Dense Component, whose grid the matrix is estimated over; it reads
    # no variant. An Analysis with no observed association there -- an Overflow-only
    # Analysis, which the matrix records -- has no Rho: naming one is refused
    # (`OverflowOnlyAnalysisError`), and a row or the whole matrix holds the other
    # Analyses only, so no answer carries its NaN. Without a Rho Matrix these return the
    # same empty result StoreQuery returns for a Dense store with none.
    def rho_reader(self) -> DenseRhoReader | None:
        """The Rho Matrix this Hybrid answers from, its Dense Component's as that component's query
        opened it, or None without one (as `StoreQuery.rho_reader`)."""
        return self._rho_reader

    def _rho_leave_out(self) -> frozenset[int]:
        if self._rho_reader is None:
            return frozenset()
        return self._rho_reader.overflow_only(source=f"Rho Matrix of {self._dense_store.path}")

    @_reading
    def rho(self, *ids: str) -> dict[str, np.ndarray]:
        return _rho_answer(self._rho_reader, self._rho_resolved(_rho_ids(ids)))

    @_reading
    def rho_row(self, analysis_id: str) -> dict[str, np.ndarray]:
        ((_, idx),) = self._rho_resolved([analysis_id])
        return _rho_row_answer(self._rho_reader, idx, self._analyses.all(), self._rho_leave_out())

    @_reading
    def rho_matrix(self, ids: list[str] | None = None) -> dict[str, np.ndarray]:
        resolved = None if ids is None else self._rho_resolved(ids)
        return _rho_matrix_answer(
            self._rho_reader, resolved, self._analyses.all(), self._rho_leave_out()
        )

    # ── dispatch helpers ─────────────────────────────────────────────────────
    def _remap_dense(self, result: Associations) -> Associations:
        """A Dense Component result with its panel-local variant_index made shared."""
        return result.remap_variants(
            self._dense_to_shared, variant_space=self._variant_axis.index_space
        )

    def _panel_split(self, shared_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(on_panel, rows)` for shared variant indices (`hybrid.panel_rows`, the one
        search of the panel map, which the Dense Component's axis asks too)."""
        return panel_rows(self._dense_to_shared, shared_indices)

    def _overflow_read(self, cells: Cells, *, observed_only: bool) -> Associations:
        """The Overflow's rows for a region, without `n`: its reader reads no plane, and a
        Hybrid's `n` is `_with_n`'s, for the merged rows."""
        found = self._overflow.read(
            cells, observed_only=observed_only, expect_spaces=self._overflow.spaces
        )
        return found.unscored_as_observed() if self._scored else found

    def _stored_n(self, variant_index: np.ndarray, analysis_index: np.ndarray) -> np.ndarray:
        """A panel row's from the Dense Component's grid, an Overflow row's from its plane:
        a Dense row and an Overflow row answer by the one rule (`_with_n`)."""
        assert self._n_grid is not None
        on_panel, rows = self._panel_split(variant_index)
        out = np.empty(len(variant_index), dtype=np.float64)
        out[on_panel] = self._n_grid.read(rows[on_panel], analysis_index[on_panel])
        off = np.flatnonzero(~on_panel)
        if len(off):
            out[off] = self._overflow_n(variant_index[off], analysis_index[off])
        return out

    def _overflow_n(self, variant_index: np.ndarray, analysis_index: np.ndarray) -> np.ndarray:
        """The stored N of Overflow rows, gathered by the sequence's own reader. Every row an
        answer holds is a pair the sequence holds (a missing one too), so the gather is
        strict: a pair it does not hold is a damaged release, refused rather than given no N.
        Within a walk's top hits (`keeping_n`), a gather is kept, and answers the cells it
        holds again: the other flag's, an Analysis's slice."""
        kept = kept_n()
        cells = (
            (np.asarray(variant_index, dtype=np.int64) << 32)
            | np.asarray(analysis_index, dtype=np.int64)
            if kept is not None
            else None
        )
        if kept is not None and cells is not None:
            found = kept.find(self._csr, cells)
            if found is not None:
                return found
        n = self._csr.n_pairs(
            variant_index, analysis_index, expect_spaces=self._overflow.spaces, strict=True
        )
        if kept is not None and cells is not None:
            kept.keep(self._csr, cells, n)
        return n

    def _clump_tiers(self) -> tuple[TopHitTiers, ...]:
        return (self._dense._top_hits, self._top_hits)

    def _clump_writer_order(self, rows: Associations) -> np.ndarray:
        """Each Analysis's Dense Component rows, then its Overflow's."""
        on_panel, _ = self._panel_split(rows.variant_index)
        return np.lexsort((~on_panel, rows.analysis_index))

    # ── public query surface ─────────────────────────────────────────────────
    @_reading
    @_stamped
    def analysis(
        self,
        analysis_id: str | Sequence[str],
        *,
        observed_only: bool = False,
        # Delegated to the nested Dense Component's index; never the overflow (#271).
        indexed_subset: str | None = None,
    ) -> Associations:
        """All associations for one analysis (analysis_id lookup) across both components.

        With a selector, the answer comes from the nested Dense Component's
        Indexed Variant Subset and covers its on-panel variants only: the index
        is built against that self-contained Dense release (issue #271), its
        panel-local `variant_index` is remapped through `dense_to_shared.npy`,
        and the Ragged Overflow is never read or concatenated. An unknown,
        stale, incomplete, corrupt or unsupported selector raises rather than
        falling back to either ordinary path, and the failure names the Hybrid
        root the caller passed -- not the internal `<root>/dense` -- while
        preserving the exception subclass. Given several Analysis IDs, the answers joined in
        the order asked.
        """
        if not isinstance(analysis_id, str):
            return self._analyses_joined(
                analysis_id, observed_only=observed_only, indexed_subset=indexed_subset
            )
        if indexed_subset is not None:
            try:
                return self._remap_dense(
                    self._dense.analysis.unscored(  # type: ignore[attr-defined]
                        self._dense,
                        analysis_id,
                        observed_only=observed_only,
                        indexed_subset=indexed_subset,
                    )
                )
            except IndexedSubsetError as exc:
                # The nested Dense facade scopes the failure to `<root>/dense`
                # because that is the Store it opened; re-point it at the
                # Hybrid root the operator named, replacing rather than
                # prepending the prefix (issue #271 review).
                raise rescope_indexed_subset_error(
                    self.store.path, self._dense.store.path, exc
                ) from exc
        index = self._analysis_index(analysis_id)
        # Unscored: `effective_n` is derived once, from the merged rows this facade returns
        # (`_finished`), not first by the Dense Component, before a scope drops its rows.
        dense = self._remap_dense(
            self._dense.analysis.unscored(  # type: ignore[attr-defined]
                self._dense, analysis_id, observed_only=observed_only
            )
        )
        overflow = self._overflow_read(Cells.analysis(index), observed_only=observed_only)
        return Associations.concat([dense, overflow])

    def _phewas_read(self, identifier: str, *, observed_only: bool) -> Associations:
        """Every association of the one variant `identifier` names (`phewas`)."""
        index, resolved = self._phewas_target(identifier)
        if index is None:
            return replace(
                Associations.empty(), misses=resolved.misses, aliases=resolved.aliases
            )
        on_panel, rows = self._panel_split(np.array([index], dtype=np.int64))
        if on_panel[0]:
            dense = self._remap_dense(
                self._dense._phewas_at(int(rows[0]), observed_only=observed_only)
            )
            return replace(dense, misses=resolved.misses, aliases=resolved.aliases)
        overflow = self._overflow_read(Cells.variants([index]), observed_only=observed_only)
        return replace(overflow, misses=resolved.misses, aliases=resolved.aliases)

    @_reading
    @_stamped
    def range_phewas(
        self, chromosome: str, start: int, end: int, *, observed_only: bool = False
    ) -> Associations:
        # One range, asked of the shared axis; its panel rows are the Dense Component's.
        shared_idx = np.asarray(self._variant_axis.range_indices(chromosome, start, end))
        on_panel, rows = self._panel_split(shared_idx)
        dense = self._remap_dense(
            self._dense._range_at(rows[on_panel], observed_only=observed_only)
        )
        off_panel = shared_idx[~on_panel]
        if not len(off_panel):
            return dense
        overflow = self._overflow_read(Cells.variants(off_panel), observed_only=observed_only)
        return Associations.concat([dense, overflow])

    @_reading
    @_stamped
    def lookup(
        self, identifiers: list[str], analysis_ids: list[str], *, observed_only: bool = False
    ) -> Associations:
        # Resolved once, against the shared Variant Axis: an identifier its index
        # holds never reaches a Dense Component whose own index lacks it (an
        # off-panel variant), which on a 0.2 release would consult `variant_aliases`.
        requested = [self._analysis_index(aid) for aid in analysis_ids]
        resolved = self._variant_axis.resolve_identifiers(identifiers)
        shared = np.unique(resolved.indices).astype(np.int64)
        on_panel, rows = self._panel_split(shared)
        panel_rows = rows[on_panel]
        dense = self._remap_dense(
            self._dense._lookup_at(panel_rows, analysis_ids, observed_only=observed_only)
        )
        off_panel = [int(i) for i in shared[~on_panel]]
        if not off_panel:
            return replace(dense, misses=resolved.misses, aliases=resolved.aliases)
        # Each requested Analysis's sorted segment is binary-searched for the
        # wanted variants, in ascending Analysis order (#252).
        overflow = self._overflow_read(
            Cells.cross(off_panel, sorted(set(requested))), observed_only=observed_only
        )
        return replace(
            _analysis_major(Associations.concat([dense, overflow]), requested),
            misses=resolved.misses,
            aliases=resolved.aliases,
        )

    @_stamped
    def _top_hits_associations(
        self,
        *,
        analysis_id: str | None = None,
        analyses: range | None = None,
        threshold: float = 5e-8,
        observed_only: bool = False,
    ) -> Associations:
        """Genomic-order top hits of both components, from their stored tiers.

        The Dense Component answers from its tightest tier at or above `threshold`, cut at
        it, and cannot scan, so a threshold looser than every tier raises
        `UnstoredThresholdError` here too, rather than the Overflow answering alone with
        part of the answer (#483). The Overflow reads its own tier at or above the
        threshold, cut, or scans when it has none.
        """
        asked = analyses if analyses is not None else self._optional_analysis_index(analysis_id)
        # Unscored: `top_hits` limits the merged rows, and an Analysis's sample_size is judged
        # only for the rows returned (`_with_scores`).
        dense = self._dense._top_hits_associations.unscored(  # type: ignore[attr-defined]
            self._dense,
            analysis_id=analysis_id,
            analyses=analyses,
            threshold=threshold,
            observed_only=observed_only,
        )
        overflow = _ragged_top_hits(
            self._top_hits,
            self._overflow,
            self._csr,
            threshold,
            asked,
            observed_only=False,
            source=f"Ragged Overflow Top-Hit Index of {self.store.path}",
        )
        if self._scored:
            overflow = overflow.unscored_as_observed()
        merged = Associations.concat(
            [self._remap_dense(dense), overflow.observed_only(observed_only)]
        )
        return merged.in_genomic_order()


def query_release(
    store: StoreRelease, *, reference_ns: Mapping[str, float] | None = None
) -> StoreQuery | RaggedStoreQuery | HybridStoreQuery:
    """The layout-independent query facade over an opened release, by its layout. A release
    whose arrays or metadata are damaged raises `UnreadableRelease` here or at the read that
    meets the damage (`_reading`).

    `reference_ns`, by `analysis_id`, states the reference N an Analysis's completion
    applied, where the release records none (opengwasdb#599): its imputed rows'
    `effective_n` is made from it. A stated N the release contradicts is refused
    (`AnalysesIndex.state_reference_ns`), and an Analysis not named keeps what the release
    gives, never a value filled in."""
    with reading_release(store.path):
        if store.manifest.primary_layout is PrimaryStorageLayout.RAGGED:
            query: StoreQuery | RaggedStoreQuery | HybridStoreQuery = RaggedStoreQuery(store)
        elif store.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
            query = HybridStoreQuery(store)
        else:
            query = StoreQuery(store)
    return query if reference_ns is None else query._stated_reference_ns(reference_ns)
