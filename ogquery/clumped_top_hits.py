"""Clumps on the Top-Hit Query's associations (opengwasdb#419, ADR 0106)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ogquery.assembly import normalise_build
from ogquery.associations import Associations, Status
from ogquery.clump_identity import legacy_clump_keys
from ogquery.guard import ANALYSIS, IndexSpace, require_space
from ogquery.ld.format import InputError, REncoding, require_ld_joinable
from ogquery.ld.genotypes.layout import ChromosomeSamples, chromosome_samples
from ogquery.panel_axis import AnyVariantAxis
from ogquery.release import StoreRelease
from ogquery.stats import clears_cutoff
from ogquery.top_hits import (
    ANCESTRY_STORE_ENTRY_KEYS,
    CLUMPS_KB,
    CLUMPS_THRESHOLD,
    CLUMPS_UNASSIGNED_AS,
    CLUMPS_WRITTEN_KB,
    MT_STORES,
    Y_STORES,
    MalformedClumps,
    TierClumps,
)

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase
    from ogquery.ld import LDStore

# The lead markers of a clump, as opengwasdb's `clumps.py` stores them (opengwasdb ADR 0106): a
# row with none of these has a lead index >= 0. `CLUMP_MARKERS` names each as opengwasdb and
# ogdb-api do, and is the one owner of the labels `_result` gives the three a row can carry.
ABSENT = -1  # the row's variant is not in the LD Store
IMPUTED = -2  # the row is imputed, so it is not clumped
AMBIGUOUS = -3  # an observed reference-first indel whose reverse on the Store Release's Variant
#                 Axis shares its sorted key (§6)
NOT_CLUMPED = -4  # every row of an Analysis that was not clumped (§7)
CLUMP_MARKERS: Mapping[int, str] = MappingProxyType(
    {ABSENT: "absent", IMPUTED: "imputed", AMBIGUOUS: "ambiguous", NOT_CLUMPED: "not_clumped"}
)
_HAPLOID_STORES = {"Y": Y_STORES, "MT": MT_STORES}


class ClumpUnavailable(ValueError):
    """A Top-Hit Query cannot find an LD Store for the requested Analysis."""


@dataclass(frozen=True)
class TopHitClumpOptions:
    """Select an open LD Store, ancestry defaults or different clumping settings.

    The caller owns the handles. If no explicit setting is supplied, choose the LD Store's
    t_far and the stored Clumps' window, the settings used to build them; with no stored
    Clumps to follow, `CLUMPS_KB`. Each result names the window it used.
    Y and MT are answered by their own ancestry mappings. Without a corresponding store,
    their rows are marked absent from LD.
    """

    ld_store: LDStore | None = None
    ld_stores: Mapping[str, LDStore] = field(default_factory=dict)
    r2: float | None = None
    kb: float | None = None
    ld_stores_y: Mapping[str, LDStore] = field(default_factory=dict)
    ld_stores_mt: Mapping[str, LDStore] = field(default_factory=dict)


@dataclass(frozen=True)
class ClumpConfiguration:
    """The LD Store identity and clumping settings behind one row."""

    name: str
    kind: str
    format_version: str
    samples_sha256: str | None
    provenance_sha256: str
    r2: float
    kb: float


@dataclass(frozen=True, eq=False)
class ClumpedTopHits:
    """Clumped associations in genomic order and per-row Clumps details.

    `lead_variant_index` is in the associations' Variant Index space. It is -1 for a row
    outside any clump, whose r is NaN. A lead names its own index. The status says whether
    a row is a lead, a member, absent from the LD Store, ambiguous, or imputed.
    """

    associations: Associations
    lead_variant_index: np.ndarray
    r: np.ndarray
    clump_status: np.ndarray
    source: np.ndarray
    ld_store: tuple[ClumpConfiguration | None, ...]

    @property
    def n_in_clump(self) -> np.ndarray:
        """Each row's clump's size, its lead included: the rows of this answer, of its Analysis,
        that name the same lead. 0 for a row in no clump."""
        counts = np.zeros(len(self.lead_variant_index), dtype=np.int64)
        clumped = np.flatnonzero(self.lead_variant_index >= 0)
        if len(clumped):
            keys = np.column_stack(
                (self.associations.analysis_index[clumped], self.lead_variant_index[clumped])
            )
            _, inverse, size = np.unique(
                keys, axis=0, return_inverse=True, return_counts=True,
            )
            counts[clumped] = size[inverse.ravel()]
        return counts

    def at_threshold(self, threshold: float) -> ClumpedTopHits:
        """The answer kept to the hits at p <= `threshold`, stored Clumps' tier read at a stricter
        one. Every hit's lead is stronger than the hit (`_check_stored_rows`), so a lead passes
        any cutoff its members do and every row keeps its lead and its r. `n_in_clump` counts
        what is left, so this is what clumping the hits at `threshold` from scratch gives."""
        kept = clears_cutoff(self.associations.z, threshold)
        result = self._take(np.flatnonzero(kept))
        stranded = (result.lead_variant_index >= 0) & ~np.isin(
            result.lead_variant_index, result.associations.variant_index
        )
        if stranded.any():  # unreachable for Clumps `_check_stored_rows` passed
            raise MalformedClumps("a stored clump's lead is weaker than its member")
        return result

    def _take(self, rows: np.ndarray) -> ClumpedTopHits:
        return ClumpedTopHits(
            self.associations.take(rows),
            self.lead_variant_index[rows],
            self.r[rows],
            self.clump_status[rows],
            self.source[rows],
            tuple(self.ld_store[i] for i in rows),
        )

    def _finish(self, *, observed_only: bool, limit: int | None) -> ClumpedTopHits:
        """Apply filters to completed clumps. A limit keeps every member of a selected lead, and
        the answer's `truncated` says whether it left any clump or lone row out (#59)."""
        result = self
        if observed_only:
            result = result._take(np.flatnonzero(result.associations.status != Status.IMPUTED))
        if limit is None:
            return result
        assoc = result.associations
        group = np.where(
            result.lead_variant_index >= 0, result.lead_variant_index, assoc.variant_index,
        )
        _, first, indices = np.unique(
            np.column_stack((assoc.analysis_index, group)), axis=0,
            return_index=True, return_inverse=True,
        )
        kept = result._take(np.flatnonzero(np.isin(indices, np.argsort(first)[:limit])))
        return replace(
            kept, associations=replace(kept.associations, truncated=len(first) > limit),
        )


def concatenate(parts: Sequence[ClumpedTopHits], empty: Associations) -> ClumpedTopHits:
    """Join Analysis slices in query order, using the ordinary answer's index spaces."""
    if not parts:
        return _result(empty, np.empty(0, dtype=np.int32), np.empty(0), "stored", ())
    if len(parts) == 1:
        return parts[0]
    return ClumpedTopHits(
        Associations.concat([part.associations for part in parts], with_n=empty.n is not None),
        np.concatenate([part.lead_variant_index for part in parts]),
        np.concatenate([part.r for part in parts]),
        np.concatenate([part.clump_status for part in parts]),
        np.concatenate([part.source for part in parts]),
        tuple(chain.from_iterable(part.ld_store for part in parts)),
    )


def stored_clumps_of(
    query: _StoreQueryBase, analysis_ids: Sequence[str], threshold: float
) -> tuple[ClumpedTopHits | None, list[str]]:
    """The stored Clumps' answer at `threshold` for each of `analysis_ids`, in Analysis order,
    asked one Analysis at a time: an Analysis with none stored (`ClumpUnavailable`) is returned
    by ID in the second place and answers nothing, and does not hide the others'. None where
    none of them has any. An unknown Analysis raises `UnknownAnalysisError`.

    Its rows are chosen and nothing is derived from them (`_StoreQueryBase._clumped_rows`):
    no `n` or `effective_n`, on any layout. A caller labels other rows with its clump details
    (`with_stored_leads`), or chooses the rows it returns (`clump_leads`) and derives from
    those alone (`_StoreQueryBase._finished_clumps`), so a row it does not return, a member
    counted in its lead's `n_in_clump`, is never decoded and cannot refuse the answer."""
    index = {row["analysis_id"]: i for i, row in query.analyses_table().items()}
    parts, missing = [], []
    for one in sorted(set(analysis_ids), key=lambda each: index.get(each, -1)):
        try:
            parts.append(query._clumped_rows([one], threshold, None))
        except ClumpUnavailable:
            missing.append(one)
    return (concatenate(parts, parts[0].associations) if parts else None), missing


def clump_leads(answer: ClumpedTopHits) -> tuple[ClumpedTopHits, np.ndarray]:
    """The Clump Leads of `answer` and the hits no clump holds (absent from the LD Store,
    imputed, ambiguous): every row but a member, so a strong hit with no LD is never hidden. The
    second is each remaining row's `n_in_clump`, counted before the members went."""
    sizes = answer.n_in_clump
    kept = np.flatnonzero(answer.clump_status != "member")
    return answer._take(kept), sizes[kept]


def with_stored_leads(hits: Associations, stored: ClumpedTopHits | None) -> ClumpedTopHits:
    """Every row of `hits` with the lead the `stored` Clumps give it, a hit no stored clump holds
    (one `stored` does not hold, or all of them with no `stored`) in no clump: no lead, no r,
    no LD Store. `stored` is the Clumps' answer at the Clumps' tier or a stricter one, so it
    holds every hit `hits` has at or below that tier."""
    n = hits.count
    lead = np.full(n, NOT_CLUMPED, dtype=np.int32)
    r = np.full(n, np.nan)
    configurations: list[ClumpConfiguration | None] = [None] * n
    if stored is not None and stored.associations.count:
        def key(a: Associations) -> np.ndarray:
            analysis = a.analysis_index.astype(np.int64)
            keys: np.ndarray = (analysis << 32) | a.variant_index.astype(np.int64)
            return keys

        held = key(stored.associations)
        order = np.argsort(held)
        at = np.searchsorted(held[order], key(hits)).clip(max=len(held) - 1)
        row = order[at]
        found = held[row] == key(hits)
        lead[found] = stored.lead_variant_index[row[found]]
        r[found] = stored.r[row[found]]
        for i in np.flatnonzero(found):
            configurations[i] = stored.ld_store[row[i]]
    public = np.where(lead >= 0, lead, -1).astype(np.int32)
    labels = np.full(n, CLUMP_MARKERS[NOT_CLUMPED], dtype=object)
    if stored is not None and stored.associations.count:
        labels[found] = stored.clump_status[row[found]]
    return ClumpedTopHits(
        hits, public, r, labels, np.full(n, "stored", dtype=object), tuple(configurations),
    )


def _result(
    associations: Associations,
    lead: np.ndarray,
    r: np.ndarray,
    source: str,
    configurations: tuple[ClumpConfiguration | None, ...],
) -> ClumpedTopHits:
    """Convert slice offsets and markers into the public shared-index result."""
    clumped = lead >= 0
    public_lead = np.full(len(lead), -1, dtype=np.int32)
    public_lead[clumped] = associations.variant_index[lead[clumped]]
    labels = np.full(len(lead), "member", dtype=object)
    labels[lead == np.arange(len(lead))] = "lead"
    for marker in (ABSENT, IMPUTED, AMBIGUOUS):
        labels[lead == marker] = CLUMP_MARKERS[marker]
    return ClumpedTopHits(
        associations, public_lead, r, labels, np.full(len(lead), source, dtype=object),
        configurations,
    )


def stored_configuration(entry: Mapping[str, Any], kb: float) -> ClumpConfiguration:
    """What the rows clumped by a recorded LD resource were clumped with."""
    return ClumpConfiguration(
        entry["name"], entry["kind"], entry["format_version"], entry["samples_sha256"],
        entry["provenance_sha256"], float(entry["r2"]), kb,
    )


def _stored_entries(
    attribute: Mapping[str, Any], ancestry: str, reference_assembly: str, where: str,
) -> dict[str, Mapping[str, Any]]:
    """Read configuration and identity, ignoring the recorded location and row counts."""
    entries: dict[str, Mapping[str, Any]] = {}
    for chrom, key in (("", "ld_stores"), *_HAPLOID_STORES.items()):
        stores = attribute.get(key, {})
        if not isinstance(stores, Mapping):
            raise MalformedClumps(f"{where}: stored Clumps {key} must be an object")
        if ancestry in stores:
            entry = stores[ancestry]
            if not isinstance(entry, Mapping) or not ANCESTRY_STORE_ENTRY_KEYS <= entry.keys():
                raise MalformedClumps(f"{where}: malformed stored Clumps {key} for {ancestry!r}")
            entries[chrom] = _checked_stored_entry(
                entry, reference_assembly, f"{where}: {key}[{ancestry!r}]",
            )
    if "" not in entries and entries:
        raise MalformedClumps(
            f"{where}: haploid Clumps without a primary LD Store for {ancestry!r}"
        )
    return entries


class _Recorded(NamedTuple):
    """What the stored Clumps' attribute records of how they were made: the Clumping Window,
    kb, and the ancestry Unassigned Analyses were clumped as, if any."""

    kb: int
    unassigned_as: str | None


def _recorded(attribute: Mapping[str, Any], where: str) -> _Recorded:
    """The stored Clumps' `_Recorded` configuration.

    The window is one opengwasdb has written (`CLUMPS_WRITTEN_KB`), else `MalformedClumps`
    names it. `unassigned_as` is a non-empty string, else none, as opengwasdb reads it back
    (its `_recorded_configuration`); absent, from before it was recorded, is none."""
    kb = attribute.get("kb")
    if kb not in CLUMPS_WRITTEN_KB:
        raise MalformedClumps(
            f"{where}: stored Clumps window kb {kb!r} is not one of {list(CLUMPS_WRITTEN_KB)}"
        )
    unassigned_as = attribute.get(CLUMPS_UNASSIGNED_AS)
    return _Recorded(
        int(kb), unassigned_as if isinstance(unassigned_as, str) and unassigned_as else None,
    )


def _held_clumps(
    parts: Sequence[TierClumps | None], where: str,
) -> tuple[list[TierClumps], _Recorded | None]:
    """An Analysis's stored Clumps in every component that holds them, and their recorded
    configuration, parsed once; None for an Analysis read with no stored Clumps. A Hybrid's
    components must all hold them and record the same configuration."""
    held = [part for part in parts if part is not None]
    if not held:
        return held, None
    if len(held) != len(parts):
        raise MalformedClumps(f"{where}: stored Clumps missing from a Hybrid component")
    recorded = _recorded(held[0].attribute, where)
    if any(_recorded(part.attribute, where) != recorded for part in held[1:]):
        raise MalformedClumps(f"{where}: stored Clumps configurations disagree across components")
    return held, recorded


def _checked_stored_entry(
    entry: Mapping[str, Any], reference_assembly: str, where: str,
) -> Mapping[str, Any]:
    r2, t_far = entry["r2"], entry["t_far"]
    if (
        type(r2) not in (int, float) or type(t_far) not in (int, float)
        or not 0 <= r2 <= 1 or r2 != t_far
    ):
        raise MalformedClumps(f"{where}: stored r2 {r2!r} must equal t_far {t_far!r} in [0, 1]")
    assembly = entry["reference_assembly"]
    try:
        matches = isinstance(assembly, str) and (
            normalise_build(assembly) == normalise_build(reference_assembly)
        )
    except ValueError:
        matches = False
    if not matches:
        raise MalformedClumps(
            f"{where}: LD Store reference_assembly {assembly!r} must match the Store Release's "
            f"{reference_assembly!r}"
        )
    return {
        name: entry[name] for name in ANCESTRY_STORE_ENTRY_KEYS
        if name not in ("location", "reference_assembly")
    }


def _read_stored_clumps(
    associations: Associations,
    held: Sequence[TierClumps],
    *,
    writer_order: np.ndarray | None,
    loci: tuple[np.ndarray, np.ndarray],
    ancestry: str,
    kb: int,
    reference_assembly: str,
    where: str,
) -> _StoredClumps | None:
    """Read all held parts of an Analysis together (`_held_clumps`), at their stored window
    `kb`. Hybrid offsets address the writer's order."""
    if not held:
        return None
    entries = _stored_entries(held[0].attribute, ancestry, reference_assembly, where)
    if any(
        _stored_entries(part.attribute, ancestry, reference_assembly, where) != entries
        for part in held[1:]
    ):
        raise MalformedClumps(f"{where}: stored Clumps configurations disagree across components")
    lead = np.concatenate([part.lead for part in held])
    codes = np.concatenate([part.r for part in held])
    rows = associations if writer_order is None else associations.take(writer_order)
    if len(lead) != rows.count:
        raise MalformedClumps(
            f"{where}: stored Clumps and Top-Hit associations have different lengths"
        )
    if not entries:
        if np.any(lead != NOT_CLUMPED) or np.any(codes != REncoding.reserved_code):
            raise MalformedClumps(f"{where}: stored Clumps without an LD Store for {ancestry!r}")
        return None
    chromosomes, positions = loci
    if writer_order is not None:
        chromosomes, positions = chromosomes[writer_order], positions[writer_order]
    _check_stored_rows(rows, lead, codes, chromosomes, positions, kb, where)
    r = np.full(len(lead), np.nan)
    configurations = np.full(len(lead), None, dtype=object)
    for mask, configuration in _decode_stored_rows(entries, lead, codes, r, chromosomes, kb, where):
        configurations[mask] = configuration
    answer = _result(rows, lead, r, "stored", tuple(configurations))
    return _StoredClumps(
        answer if writer_order is None else answer._take(np.argsort(writer_order)),
        {chrom: stored_configuration(entry, kb) for chrom, entry in entries.items()},
    )


@dataclass(frozen=True)
class _StoredClumps:
    result: ClumpedTopHits
    configurations: dict[str, ClumpConfiguration]


def _check_stored_rows(
    rows: Associations,
    lead: np.ndarray,
    codes: np.ndarray,
    chromosomes: np.ndarray,
    positions: np.ndarray,
    kb: int,
    where: str,
) -> None:
    clumped = lead >= 0
    leads = lead[clumped]
    if np.any((lead < AMBIGUOUS) | (lead >= rows.count)):
        raise MalformedClumps(f"{where}: stored Clumps lead offsets or markers are out of range")
    if np.any(lead[leads] != leads) or np.any(chromosomes[clumped] != chromosomes[leads]):
        raise MalformedClumps(
            f"{where}: a stored Clump Lead does not lead itself on its chromosome"
        )
    if np.any(rows.status[clumped] != Status.OBSERVED):
        raise MalformedClumps(f"{where}: only observed Top Hits can belong to a stored clump")
    if np.any(np.abs(positions[leads] - positions[clumped]) >= kb * 1_000):
        raise MalformedClumps(f"{where}: a stored member is outside the {kb:,} kb window")
    z_lead = np.abs(rows.z[leads])
    z_member = np.abs(rows.z[clumped])
    later = rows.variant_index[leads] > rows.variant_index[clumped]
    if np.any((z_lead < z_member) | ((z_lead == z_member) & later)):
        raise MalformedClumps(
            f"{where}: a stored lead is weaker than its member by |z|, then Store Variant Index"
        )
    if np.any((lead == IMPUTED) != (rows.status == Status.IMPUTED)):
        raise MalformedClumps(f"{where}: stored Clumps markers disagree with imputed Top Hits")
    if np.any(codes[~clumped] != REncoding.reserved_code):
        raise MalformedClumps(f"{where}: stored Clumps assign an r code to a row without a lead")


def _decode_stored_rows(
    entries: Mapping[str, Mapping[str, Any]], lead: np.ndarray, codes: np.ndarray, r: np.ndarray,
    chromosomes: np.ndarray, kb: int, where: str, within: np.ndarray | None = None,
) -> Iterator[tuple[np.ndarray, ClumpConfiguration]]:
    """Judge the r codes of the rows clumped by `entries`, one ancestry's stores, and decode them
    into `r`; for each store, the mask of its rows and its configuration. `within` masks that
    ancestry's rows, all of them by default."""
    haploid = np.isin(chromosomes, list(_HAPLOID_STORES))
    primary = entries[""]
    for chrom, mask in (("", ~haploid), *((name, chromosomes == name) for name in _HAPLOID_STORES)):
        if within is not None:
            mask = mask & within
        clumped = np.flatnonzero(mask & (lead >= 0))
        entry = entries.get(chrom)
        if entry is None:
            if len(clumped):
                raise MalformedClumps(
                    f"{where}: stored Clumps have no LD Store for chromosome {chrom}"
                )
            continue
        if entry["r_scale"] != primary["r_scale"] or not REncoding.admits(entry["r_scale"]):
            raise MalformedClumps(f"{where}: stored Clumps have an invalid r scale")
        configuration = stored_configuration(entry, kb)
        encoding = REncoding(entry["r_scale"])
        try:
            r[clumped] = encoding.dequantise(codes[clumped])
        except ValueError as exc:
            raise MalformedClumps(f"{where}: stored Clumps have invalid r codes: {exc}") from exc
        own = lead[clumped] == clumped
        if np.any(codes[clumped[own]] != encoding.scale):
            raise MalformedClumps(f"{where}: a stored Clump Lead does not have r = 1")
        if np.any(r[clumped[~own]] ** 2 <= configuration.r2):
            raise MalformedClumps(
                f"{where}: a stored member's r² must exceed the LD Store's r2 {configuration.r2}"
            )
        yield mask, configuration


class StoredLeads(NamedTuple):
    """The Clump Leads of a run of adjacent Analyses, read from their stored Clumps together
    (`read_stored_leads`). `leads` are association rows, nothing derived from them, and `sizes`
    each one's clump's size. `counts` holds, by `COUNTS` name, one number for each Analysis."""

    leads: Associations
    sizes: np.ndarray
    counts: dict[str, np.ndarray]


#: What a clumped answer counts of an Analysis's hits: all of them, its leads, and those no clump
#: holds, by marker.
COUNTS = ("hits", "leads", *CLUMP_MARKERS.values())


def judged_stores(
    attribute: Mapping[str, Any], reference_assembly: str, where: str,
) -> dict[str, dict[str, Mapping[str, Any]]]:
    """Every ancestry's LD resources that stored Clumps record, by chromosome class (`""`, `Y`,
    `MT`), each judged as reading its rows judges it (`_stored_entries`): one lacking a field is
    `MalformedClumps`, never a resource that merely differs from the one a request names."""
    named = {ancestry for key in ("ld_stores", *_HAPLOID_STORES.values())
             for ancestry in attribute.get(key) or {}}
    return {
        ancestry: _stored_entries(attribute, ancestry, reference_assembly, where)
        for ancestry in sorted(named)
    }


def read_stored_leads(
    query: _StoreQueryBase,
    run: range,
    ancestries: Sequence[str | None],
    *,
    threshold: float,
    observed_only: bool,
) -> StoredLeads:
    """The stored Clumps' leads at `threshold`, for `run`, adjacent Analyses clumped as
    `ancestries`, None for one not asked for, whose rows are dropped before anything is judged or
    counted: what `top_hits(clump=True)` answers of each, its leads kept and the rest counted,
    without a Python step for each hit (#84).

    Every slice is read once for the whole run and judged by the checks one Analysis's is
    (`_check_stored_rows`, `_decode_stored_rows`)."""
    where = f"{query.store.path}, Analyses {run.start}-{run.stop - 1}"
    tiers = [tiers.clumps_tier() for tiers in query._clump_tiers()]
    held, recorded = _held_clumps(
        [None if t is None else t.clumps(run, expect_space=query.analysis_space) for t in tiers],
        where,
    )
    assert recorded is not None, "a run is read once its release's Clumps are found (`recorded`)"
    rows = query._top_hits_associations.unscored(  # type: ignore[attr-defined]
        query, analyses=run, threshold=CLUMPS_THRESHOLD,
    )
    lead = np.concatenate([part.lead for part in held])
    codes = np.concatenate([part.r for part in held])
    order = query._clump_writer_order(rows)
    if order is not None:
        rows = rows.take(order)
    # Each component's Clumps are its tier's, by Analysis: joined, as the writer numbered them.
    owner = np.concatenate([
        np.repeat(np.arange(len(run)), np.diff(tier.offsets()[run.start : run.stop + 1]))
        for tier in tiers if tier is not None
    ])
    if len(held) > 1:
        joined = np.argsort(owner, kind="stable")
        lead, codes, owner = lead[joined], codes[joined], owner[joined]
    if not np.array_equal(owner, rows.analysis_index - run.start):
        raise MalformedClumps(
            f"{where}: stored Clumps and Top-Hit associations have different lengths"
        )
    asked = np.array([ancestry is not None for ancestry in ancestries])
    if not asked.all():  # whole Analyses, and an Analysis's offsets address its own slice
        within = np.flatnonzero(asked[owner])
        rows, lead, codes, owner = rows.take(within), lead[within], codes[within], owner[within]
    sizes = np.bincount(owner, minlength=len(run))
    if np.any(lead >= sizes[owner]):
        raise MalformedClumps(f"{where}: stored Clumps lead offsets or markers are out of range")
    clumped = lead >= 0
    # An Analysis's offsets address its own slice: moved to the run's.
    lead = np.where(clumped, lead + (np.cumsum(sizes) - sizes)[owner], lead).astype(np.int64)
    chromosomes, positions = query._variant_axis.loci_by_indices(
        rows.variant_index, expect_space=query.variant_space
    )
    _check_stored_rows(rows, lead, codes, chromosomes, positions, recorded.kb, where)
    clumped_as = np.array([ancestry or "" for ancestry in ancestries])[owner]
    r = np.full(len(lead), np.nan)
    assembly = query.store.manifest.reference_assembly
    for ancestry in sorted({ancestry for ancestry in ancestries if ancestry is not None}):
        entries = _stored_entries(held[0].attribute, ancestry, assembly, where)
        if any(_stored_entries(part.attribute, ancestry, assembly, where) != entries
               for part in held[1:]):
            raise MalformedClumps(
                f"{where}: stored Clumps configurations disagree across components"
            )
        for _ in _decode_stored_rows(entries, lead, codes, r, chromosomes, recorded.kb, where,
                                     within=clumped_as == ancestry):
            pass
    kept = np.ones(len(lead), dtype=bool)
    if threshold < CLUMPS_THRESHOLD:
        # Every hit's lead is stronger than the hit, so it stays wherever a member does
        # (`ClumpedTopHits.at_threshold`).
        kept = clears_cutoff(rows.z, threshold)
        if np.any(kept & clumped & ~kept[np.where(clumped, lead, 0)]):
            raise MalformedClumps(f"{where}: a stored clump's lead is weaker than its member")
    if observed_only:
        kept &= rows.status != Status.IMPUTED
    leads = np.flatnonzero(kept & (lead == np.arange(len(lead))))

    def count(which: np.ndarray) -> np.ndarray:
        return np.bincount(owner[which], minlength=len(run))

    return StoredLeads(
        rows.take(leads),
        np.bincount(lead[kept & clumped], minlength=len(lead))[leads],
        {"hits": count(kept), "leads": count(leads),
         **{name: count(kept & (lead == marker)) for marker, name in CLUMP_MARKERS.items()}},
    )


@dataclass(frozen=True)
class _LDRequest:
    store: LDStore
    configuration: ClumpConfiguration
    encoding: REncoding


class TopHitClumper:
    """Select an Analysis's stored Clumps or run the same LD query over its Top Hits."""

    def __init__(
        self, release: StoreRelease, axis: AnyVariantAxis, options: TopHitClumpOptions | None,
    ) -> None:
        self.release = release
        self.axis = axis
        self.options = options if options is not None else TopHitClumpOptions()
        self._requests: dict[tuple[LDStore, float, str | None], _LDRequest] = {}

    def clump_analysis(
        self,
        associations: Associations,
        parts: Sequence[TierClumps | None],
        analysis: Mapping[str, str],
        *,
        writer_order: np.ndarray | None,
        whole: bool,
    ) -> ClumpedTopHits:
        """One Analysis's Top Hits, clumped: by its stored Clumps (`parts`) where they answer,
        else on the fly. `whole` says whether `associations` are the stored Clumps' rows, every
        row of the tier's slice; when not -- a tighter threshold cut some -- the stored Clumps
        only say how to clump (their window, and the ancestry an Unassigned Analysis is
        clumped as), and the rows are clumped on the fly (#59)."""
        require_space(self.axis.index_space, associations.variant_space, "Top-Hit variants")
        require_space(
            IndexSpace(self.release.manifest.identity, ANALYSIS),
            associations.analysis_space,
            "Top-Hit Analyses",
        )
        where = f"{self.release.path}, Analysis {analysis['analysis_id']!r}"
        held, recorded = _held_clumps(parts, where)
        # opengwasdb's lookup (its `clumped_ancestries`): the Analysis's own Assigned
        # Ancestry, else the ancestry the stored Clumps record Unassigned Analyses as.
        assigned = analysis.get("assigned_ancestry", "").strip()
        unassigned_as = None if recorded is None else recorded.unassigned_as
        ancestry = assigned or (unassigned_as or "")
        kb = CLUMPS_KB if recorded is None else recorded.kb
        stored = _read_stored_clumps(
            associations, held, writer_order=writer_order,
            loci=self.axis.loci_by_indices(
                associations.variant_index, expect_space=self.axis.index_space,
            ),
            ancestry=ancestry, kb=kb,
            reference_assembly=self.release.manifest.reference_assembly, where=where,
        ) if whole else None
        primary = self.options.ld_store or self.options.ld_stores.get(ancestry)
        secondary = {
            chrom: store for chrom, stores in (
                ("Y", self.options.ld_stores_y), ("MT", self.options.ld_stores_mt),
            )
            if (store := stores.get(ancestry)) is not None
        }
        if primary is None:
            if stored is not None and not secondary and self._uses_stored_settings(stored):
                return stored.result
            if not ancestry:
                raise ClumpUnavailable(
                    f"{where}: no Assigned Ancestry, no {CLUMPS_UNASSIGNED_AS} recorded by "
                    "stored Clumps, and no LD Store named"
                )
            kind = "Assigned Ancestry" if assigned else f"{CLUMPS_UNASSIGNED_AS} ancestry"
            raise ClumpUnavailable(f"{where}: no LD Store available for {kind} {ancestry!r}")

        requests = {"": self._request(primary, kb)}
        held_haploid = _held_haploid(primary)
        _require_primary_store(primary, held_haploid)
        for chrom, store in secondary.items():
            request = self._request(store, kb)
            _require_haploid_store(chrom, request, requests[""])
            requests[chrom] = request
        # A Genotype Store reading Y or MT from its own mask is also their store (opengwasdb
        # ADR 0113, decision 7), as the stored Clumps record it; a store named for them wins,
        # and the primary's mask of a chromosome it does not serve is never judged.
        for chrom, samples in held_haploid.items():
            if chrom not in requests:
                _require_males_only_y(primary, samples)
                requests[chrom] = self._request(primary, kb, samples)
        if stored is not None and stored.configurations == {
            chrom: request.configuration for chrom, request in requests.items()
        }:
            return stored.result
        identity = self.axis.identity_by_indices(
            associations.variant_index, expect_space=self.axis.index_space,
        )
        return self._compute(associations, identity, requests)

    def _uses_stored_settings(self, stored: _StoredClumps) -> bool:
        return all(
            (self.options.r2 is None or self.options.r2 == entry.r2)
            and (self.options.kb is None or self.options.kb == entry.kb)
            for entry in stored.configurations.values()
        )

    def _request(
        self, store: LDStore, stored_kb: float, held: ChromosomeSamples | None = None,
    ) -> _LDRequest:
        """`store`'s request at the options' settings, else its t_far and `stored_kb`. With
        `held`, the request for that chromosome of `store` (`_held_haploid`), whose identity is
        the chromosome's own: its mask's `samples_sha256`, and r2 its t_far."""
        key = (store, stored_kb, None if held is None else held.chromosome)
        if key not in self._requests:
            require_ld_joinable(self.release, store)
            record = store.provenance
            assembly = record["reference_assembly"]
            reference = self.release.manifest.reference_assembly
            if normalise_build(assembly) != normalise_build(reference):
                raise InputError(
                    f"LD Store {store.release_id!r} uses reference assembly {assembly!r}; "
                    f"Store Release {self.release.release_id!r} uses {reference!r}"
                )
            if store.kind is None:
                raise InputError("clumping requires an LD Store opened by ogquery.ld.open")
            t_far = store.t_far if held is None else store.t_far_of(held.chromosome)
            r2 = t_far if self.options.r2 is None else self.options.r2
            kb = stored_kb if self.options.kb is None else self.options.kb
            panel = record["panel"]
            samples = panel["samples_sha256"] if held is None else held.samples_sha256
            configuration = ClumpConfiguration(
                panel["id"], store.kind, record["format_version"], samples,
                provenance_sha256(record), r2, kb,
            )
            self._requests[key] = _LDRequest(
                store, configuration, REncoding.of(record["encoding"]),
            )
        return self._requests[key]

    def _compute(
        self, rows: Associations, identity: Mapping[str, np.ndarray],
        requests: Mapping[str, _LDRequest],
    ) -> ClumpedTopHits:
        if "cpra" in identity:
            lookup = [str(key) for key in identity["cpra"]]
            swapped = np.zeros(rows.count, dtype=bool)
            ambiguous = np.zeros(rows.count, dtype=bool)
        else:
            lookup, swapped, ambiguous = legacy_clump_keys(self.axis, identity["alid"].tolist())
        lead = np.full(rows.count, ABSENT, dtype=np.int32)
        r = np.full(rows.count, np.nan)
        observed = rows.status == Status.OBSERVED
        lead[rows.status == Status.IMPUTED] = IMPUTED
        lead[observed & ambiguous] = AMBIGUOUS
        configurations: list[ClumpConfiguration | None] = [None] * rows.count
        chromosomes = identity["chromosome"]
        haploid = np.isin(chromosomes, list(_HAPLOID_STORES))
        for chrom, request in requests.items():
            applies = chromosomes == chrom if chrom else ~haploid
            eligible = np.flatnonzero(applies & observed & ~ambiguous)
            local_lead, local_r = self._compute_component(
                rows, request, eligible, lookup, swapped,
            )
            present = local_lead >= 0
            lead[eligible[present]] = local_lead[present]
            r[eligible] = local_r
            for index in np.flatnonzero(applies):
                configurations[index] = request.configuration
        return _result(rows, lead, r, "computed", tuple(configurations))

    def _compute_component(
        self, rows: Associations, request: _LDRequest, eligible: np.ndarray,
        lookup: list[str], swapped: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        names = [lookup[index] for index in eligible]
        # Descending |z|, with ties by Store Variant Index, before LD-local ordering.
        rank = np.lexsort((rows.variant_index[eligible], -np.abs(rows.z[eligible])))
        score = np.empty(len(rank), dtype=np.float64)
        score[rank] = len(rank) - np.arange(len(rank))
        configuration = request.configuration
        # LD judges settings even when this Analysis has no eligible rows.
        offset = {name: i for i, name in enumerate(names)}
        if len(offset) != len(names):
            raise InputError("the Top-Hit slice holds duplicate unambiguous LD lookup keys")
        found = request.store.clump(
            names, score, r2=configuration.r2, kb=configuration.kb, release=self.release,
        )
        present = np.array([offset[name] for name in found.alid], dtype=np.intp)
        leaders = eligible[np.array([offset[name] for name in found.lead], dtype=np.intp)]
        sign = np.where(swapped[eligible[present]] != swapped[leaders], -1, 1)
        lead = np.full(len(eligible), ABSENT, dtype=np.int32)
        lead[present] = leaders
        r = np.full(len(eligible), np.nan)
        r[present] = request.encoding.dequantise(request.encoding.quantise(found.r * sign))
        return lead, r


def provenance_sha256(record: Mapping[str, Any]) -> str:
    """The digest stored Clumps name an LD resource by: its provenance record's, as sorted JSON."""
    text = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _held_haploid(store: LDStore) -> dict[str, ChromosomeSamples]:
    """The Y and MT a Genotype Store of 0.3.0 or later reads each from its own sample mask, by
    chromosome: given as an ancestry's LD Store, it is also that ancestry's Y and MT Store
    (opengwasdb ADR 0113, decision 7; its `held_haploid`). None for an LD Store or an earlier
    Genotype Store, whose every chromosome shares one sample axis. Where it serves Y, its Y
    mask must be males only (`_require_males_only_y`)."""
    if store.kind != "genotype_store":
        return {}
    masked = chromosome_samples(dict(store.provenance)) or {}
    return {chrom: masked[chrom] for chrom in _HAPLOID_STORES if chrom in masked}


def _require_males_only_y(store: LDStore, held: ChromosomeSamples) -> None:
    """A Y mask recording a female, or unknown sexes, cannot serve Y, as opengwasdb refuses it
    (its `held_haploid`); any other chromosome's mask passes."""
    if held.chromosome == "Y" and held.females != 0:
        raise InputError(
            f"Genotype Store {store.release_id!r} reads Y from a mask recording females "
            f"{held.females!r}; Y is read from males only (opengwasdb ADR 0109, ADR 0113)"
        )


def _require_primary_store(store: LDStore, held: Mapping[str, ChromosomeSamples]) -> None:
    """A primary store may hold Y or MT only from its own mask (`_held_haploid`)."""
    ploidy = store.provenance["variant_filters"].get("ploidy")
    if ploidy is not None and set(ploidy["chromosomes"]) & (_HAPLOID_STORES.keys() - held):
        raise InputError(
            f"LD Store {store.release_id!r} holds Y or MT. Supply it in the corresponding "
            "ancestry mapping and use an LD Store outside Y and MT as the primary store."
        )


def _require_haploid_store(chrom: str, request: _LDRequest, primary: _LDRequest) -> None:
    store = request.store
    ploidy = store.provenance["variant_filters"].get("ploidy")
    if ploidy is None or ploidy["chromosomes"] != [chrom]:
        raise InputError(f"LD Store {store.release_id!r} must record chromosome {chrom} alone")
    if chrom == "Y" and ploidy["females"] != 0:
        raise InputError(f"Y Store {store.release_id!r} must record no female samples")
    if request.encoding != primary.encoding:
        raise InputError(
            f"LD Store {store.release_id!r} on chromosome {chrom} must use the primary r scale"
        )
