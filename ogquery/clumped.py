"""Clumped top hits as the Data API answers them (ogquery#84; ADR 0002, amended).

`answer` is one call, as a Local Source makes it: some Analyses' **Clump Leads** at a threshold,
strongest first, and a report of how each Analysis was clumped.

    with open_release(path).query() as query:
        found = answer(query, ["a", "b"], threshold=5e-8)       # stored Clumps, no LD resource
        rows = list(query.resolve(found.leads))                 # beside found.clump_size
        found.reports["a"].n_unclumped                          # hits the LD resource lacks

It is four public stages, so the Data API can run them in different processes; what passes between
the first three is frozen dataclasses of plain values (pickle, or JSON through
`dataclasses.asdict`):

    clumps = recorded(query)                                    # once per release
    resource = describe(ld_store, name="hgdp1kgp-v2-EUR-k10")   # once per open LD resource
    planned = plan({"a": "EUR"}, clumps, ld=resource)           # Refusal: a 422
    found = read(query, planned, ld_store=ld_store)             # Refusal: a failed job

**Stored or computed** is `plan`'s decision, for each Analysis. Its release's stored Clumps answer
it where the threshold selects their tier (5e-8 or stricter), they record an LD resource for its
Assigned Ancestry (or for the ancestry they record Unassigned Analyses as), and the request asks
for that configuration: with no LD resource named, an `r2` or `kb` given equals the recorded one;
with one named, it is the recorded resource, its Y and MT included, at the recorded settings. They
are then read as stored, a stricter threshold keeping the hits at it. Every other Analysis is
clumped on the fly in the LD resource named (`ld`), else its own ancestry's (`ld_by_ancestry`), and
with neither the request is refused, naming the Analyses (`Refusal.analyses`): never another
ancestry's LD, never an empty answer.

On the fly, an unset `r2` is each chromosome's own t_far. An unset `kb` is the window the release
records, where the threshold selects its Clumps' tier, else 8,000 (`CLUMPS_KB`), capped at the
resource's far_bp; a `kb` given past far_bp is refused, never clipped.

Clumps that are not laid out as the Store spec says raise `MalformedClumps`: they are never passed
over for LD computed in their place. The API's load limits (Analyses and hits in a request), its LD
registry and its catalogue numbers are the API's, not here.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from ogquery.associations import Associations
from ogquery.clumped_top_hits import (
    COUNTS,
    ClumpConfiguration,
    TopHitClumpOptions,
    _held_clumps,
    _held_haploid,
    provenance_sha256,
    read_stored_leads,
)
from ogquery.ld.format import InputError, Refusal, RefusalReason, require_ld_joinable
from ogquery.ld.query.requests import Limits, Window, default_window, limits_of, window_of
from ogquery.opening import reading_release
from ogquery.ordering import strongest_first
from ogquery.top_hits import (
    CLUMPS_KB,
    CLUMPS_THRESHOLD,
    MT_STORES,
    Y_STORES,
    MalformedClumps,
    selects_clumps_tier,
)

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase
    from ogquery.ld import LDStore

Source = Literal["stored", "computed"]

#: What `Recorded.configuration` keeps of the stored Clumps' `clumps` attribute, and of each LD
#: resource it records: what the Data API reports.
CONFIGURATION_KEYS: Final = (
    "configuration", "threshold", "score", "ties", "kb", "join", "opengwasdb", "created_at",
)
RESOURCE_KEYS: Final = (
    "name", "kind", "format_version", "samples_sha256", "provenance_sha256", "k", "r2", "t_far",
    "t_partner", "near_bp", "far_bp", "reference_assembly", "n",
)
#: The attribute's stores by chromosome class: "" is every chromosome but Y and MT.
_STORES: Final = {"": "ld_stores", "Y": Y_STORES, "MT": MT_STORES}
#: The most tier rows read together: a shard of a tier's arrays. A run of adjacent Analyses is cut
#: at it, so a request holds one run's hits at a time and every run's leads.
RUN_ROWS: Final = 1 << 20
#: The most rows of Analyses not asked for that a run reads through to reach the next one asked for.
#: A run costs zarr's fixed work on each of the tier's eight arrays, about 30 ms on OGS-00012, where
#: 65,536 rows cost about that; two runs closer than this are read sooner as one.
GAP_ROWS: Final = 1 << 16


# -- the release's Clumps, and an LD resource -------------------------------------------------


@dataclass(frozen=True)
class Recorded:
    """The Clumping Configuration a release's stored Clumps record: `configuration` as the Data API
    reports it, the window `kb`, and the ancestry Unassigned Analyses were clumped as, if any."""

    configuration: Mapping[str, Any]
    kb: int
    unassigned_as: str | None = None

    def ancestry_of(self, assigned: str) -> str:
        """The ancestry an Analysis of the Assigned Ancestry `assigned` was clumped as."""
        return assigned or self.unassigned_as or ""

    def stores(self, ancestry: str) -> dict[str, Mapping[str, Any]]:
        """The LD resources recorded for `ancestry`, by chromosome class (`""`, `Y`, `MT`); none
        where the Clumps do not cover it."""
        found = {
            chrom: self.configuration.get(key, {}).get(ancestry) for chrom, key in _STORES.items()
        }
        return {chrom: entry for chrom, entry in found.items() if entry} if found[""] else {}

    def configurations(self, ancestry: str) -> dict[str, ClumpConfiguration]:
        """`stores`, each as what its rows were clumped with."""
        return {
            chrom: ClumpConfiguration(
                entry["name"], entry["kind"], entry["format_version"], entry["samples_sha256"],
                entry["provenance_sha256"], float(entry["r2"]), self.kb,
            )
            for chrom, entry in self.stores(ancestry).items()
        }


def recorded(query: _StoreQueryBase) -> Recorded | None:
    """What the stored Clumps of the release `query` reads record, None where it declares none.
    Clumps not laid out as the Store spec says raise `MalformedClumps`."""
    if not query.store.manifest.clumps:
        return None
    with reading_release(query.store.path):
        tiers = [tiers.clumps_tier() for tiers in query._clump_tiers()]
        # No Analysis has index -1: its slice is empty, and the attribute is the tier's.
        held, found = _held_clumps(
            [None if tier is None else tier.clumps(-1, expect_space=tier.index_space)
             for tier in tiers],
            str(query.store.path),
        )
    if found is None:
        return None
    attribute = held[0].attribute
    configuration: dict[str, Any] = {key: attribute[key] for key in CONFIGURATION_KEYS}
    configuration["components"] = ["dense", "overflow"] if len(held) > 1 else ["store"]
    for chrom, key in _STORES.items():
        if attribute.get(key) or not chrom:
            configuration[key] = {
                ancestry: {name: entry.get(name) for name in RESOURCE_KEYS}
                for ancestry, entry in sorted(attribute[key].items())
            }
    return Recorded(configuration, found.kb, found.unassigned_as)


@dataclass(frozen=True)
class LDResource:
    """An LD Store or Genotype Store as a plan judges it: its `Limits`, whose name is what reports
    and refusals call it, and the identity stored Clumps record. `samples_sha256` is by chromosome
    class: `""`, and `Y` and `MT` where it reads them from sample masks of their own."""

    limits: Limits
    ancestry: str
    panel: str
    kind: str
    format_version: str
    provenance_sha256: str
    samples_sha256: Mapping[str, str | None]

    def __post_init__(self) -> None:
        if isinstance(self.limits, Mapping):  # as JSON gives it back
            object.__setattr__(self, "limits", Limits(**self.limits))

    def t_far_of(self, chrom: str) -> float:
        return float(self.limits.t_far_of(chrom) if chrom else self.limits.t_far)

    def configurations(self, r2: float | None, kb: float) -> dict[str, ClumpConfiguration]:
        """What clumping in it at `r2` (None: each class's own t_far) and `kb` would record."""
        return {
            chrom: ClumpConfiguration(
                self.panel, self.kind, self.format_version, samples, self.provenance_sha256,
                self.t_far_of(chrom) if r2 is None else r2, kb,
            )
            for chrom, samples in self.samples_sha256.items()
        }


def describe(store: LDStore, name: str | None = None) -> LDResource:
    """The `LDResource` an open store is, called `name`, where it was opened from by default."""
    if store.kind is None:
        raise InputError("clumping requires an LD Store opened by ogquery.ld.open")
    record = store.provenance
    panel = record["panel"]
    own = {chrom: held.samples_sha256 for chrom, held in _held_haploid(store).items()}
    return LDResource(
        limits_of(store._reader, name), str(panel["ancestry"]), panel["id"], store.kind,
        record["format_version"], provenance_sha256(record),
        {"": panel["samples_sha256"], **own},
    )


# -- plan -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Planned:
    """How one Analysis is clumped: from its release's stored Clumps, or on the fly.

    `ancestry` is the one it is clumped as. `ld` says which LD resource a computed one is clumped
    in: `""` for the one named, else the ancestry whose resource it is; None for a stored one.
    `label` and `ld_ancestry` are that resource's name and ancestry, a stored one's the recorded
    resource's. `r2` is the settings' r², `r2_by_chromosome` the chromosomes at another (Y and MT
    read from their own masks), `kb` the window, and `kb_capped` whether the resource's reach
    capped a default."""

    analysis_id: str
    ancestry: str
    source: Source
    ld: str | None
    label: str
    ld_ancestry: str
    r2: float
    r2_by_chromosome: Mapping[str, float]
    kb: float
    kb_capped: bool = False


@dataclass(frozen=True)
class Plan:
    """A request judged: how each Analysis is clumped, and the request's own settings (`r2` and `kb`
    None where it left them out)."""

    analyses: tuple[Planned, ...]
    threshold: float
    limit: int | None
    observed_only: bool
    r2: float | None
    kb: float | None
    recorded: Recorded | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "analyses", tuple(
            Planned(**one) if isinstance(one, Mapping) else one for one in self.analyses
        ))
        if isinstance(self.recorded, Mapping):
            object.__setattr__(self, "recorded", Recorded(**self.recorded))


def plan(
    analyses: Mapping[str, str],
    recorded: Recorded | None,
    *,
    threshold: float = CLUMPS_THRESHOLD,
    limit: int | None = None,
    observed_only: bool = False,
    r2: float | None = None,
    kb: float | None = None,
    ld: LDResource | None = None,
    ld_by_ancestry: Mapping[str, LDResource] | None = None,
) -> Plan:
    """How each of `analyses` (its Assigned Ancestry by `analysis_id`, `""` for none) of a release
    whose Clumps are `recorded` is clumped. `ld` is the LD resource the request names, and
    `ld_by_ancestry` each ancestry's own, for the Analyses the stored Clumps do not answer.

    `InputError` where the request alone is wrong. `Refusal` `ld_resource_required`, its `analyses`
    naming every Analysis with nothing to clump it in; else the reason the LD resource gives for
    settings it cannot answer exactly, judged before anything is read."""
    r2, kb = _number("r2", r2), _number("kb", kb)
    if not analyses:
        raise InputError("analyses: name at least one Analysis")
    if not 0 < threshold < 1:
        raise InputError(f"threshold must be greater than 0 and less than 1, not {threshold!r}")
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise InputError(f"limit is a count of leads, at least 1, not {limit!r}")
    served = dict(ld_by_ancestry or {})
    known = [resource for resource in (ld, *served.values()) if resource is not None]
    planned: list[Planned] = []
    unserved: dict[str, str] = {}
    for analysis_id, ancestry in analyses.items():
        assigned = ancestry.strip()
        if recorded is not None and _answers(recorded, assigned, threshold, r2, kb, ld):
            planned.append(_stored(analysis_id, recorded, recorded.ancestry_of(assigned), known))
        elif (resource := ld if ld is not None else served.get(assigned)) is None:
            unserved[analysis_id] = assigned
        else:
            planned.append(_computed(
                analysis_id, assigned, resource, "" if ld is not None else assigned,
                r2, _window(recorded, threshold, kb, resource),
                capped=kb is None and _wanted_kb(recorded, threshold) * 1000
                > resource.limits.far_bp,
            ))
    if unserved:
        raise _ld_resource_required(unserved)
    for key, window_kb in dict.fromkeys(
        (one.ld, one.kb) for one in planned if one.ld is not None
    ):
        limits = (ld if ld is not None else served[key]).limits
        window_of(limits, r2=limits.t_far if r2 is None else r2, window=Window(window_kb))
    return Plan(tuple(planned), float(threshold), limit, bool(observed_only), r2, kb, recorded)


def _number(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise InputError(f"{name}: a number, not {value!r}")
    return float(value)


def _answers(
    recorded: Recorded, assigned: str, threshold: float, r2: float | None, kb: float | None,
    ld: LDResource | None,
) -> bool:
    """Whether the stored Clumps answer the request for an Analysis assigned `assigned`."""
    held = recorded.configurations(recorded.ancestry_of(assigned))
    if not held or not selects_clumps_tier(threshold):
        return False
    if ld is not None:
        return ld.configurations(r2, recorded.kb if kb is None else kb) == held
    return all(
        (r2 is None or r2 == one.r2) and (kb is None or kb == one.kb) for one in held.values()
    )


def _wanted_kb(recorded: Recorded | None, threshold: float) -> int:
    """An unset window before the LD resource caps it."""
    follows = recorded is not None and selects_clumps_tier(threshold)
    return recorded.kb if recorded is not None and follows else CLUMPS_KB


def _window(
    recorded: Recorded | None, threshold: float, kb: float | None, resource: LDResource
) -> float:
    if kb is not None:
        return kb
    return default_window(_wanted_kb(recorded, threshold), resource.limits.far_bp).kb


def _stored(
    analysis_id: str, recorded: Recorded, ancestry: str, known: Iterable[LDResource]
) -> Planned:
    """`label` is the recorded resource's name, or what the caller calls it where one of the
    resources it holds is that one: of the same provenance, or else of the same samples."""
    entries = recorded.stores(ancestry)
    entry = entries[""]
    r2 = float(entry["r2"])
    samples = entry["samples_sha256"]
    same = [
        one for one in known if one.ancestry == ancestry
        and (one.provenance_sha256 == entry["provenance_sha256"]
             or (samples is not None and one.samples_sha256[""] == samples))
    ]
    best = max(
        same, default=None, key=lambda one: one.provenance_sha256 == entry["provenance_sha256"]
    )
    return Planned(
        analysis_id, ancestry, "stored", None,
        entry["name"] if best is None else best.limits.name, ancestry, r2,
        {chrom: float(one["r2"]) for chrom, one in entries.items() if float(one["r2"]) != r2},
        float(recorded.kb),
    )


def _computed(
    analysis_id: str, ancestry: str, resource: LDResource, key: str, r2: float | None, kb: float,
    *, capped: bool,
) -> Planned:
    t_far = float(resource.limits.t_far)
    own = {} if r2 is not None else {
        chrom: float(value) for chrom, value in sorted(resource.limits.t_far_by_chromosome.items())
        if float(value) != t_far
    }
    return Planned(
        analysis_id, ancestry, "computed", key, resource.limits.name, resource.ancestry,
        t_far if r2 is None else r2, own, kb, capped,
    )


def _ld_resource_required(unserved: Mapping[str, str]) -> Refusal:
    named = [f"{one} ({ancestry or 'Unassigned'})" for one, ancestry in unserved.items()]
    shown = ", ".join(named[:10]) + (", ..." if len(named) > 10 else "")
    return Refusal(
        RefusalReason.LD_RESOURCE_REQUIRED,
        f"{len(named)} Analysis(es) need clumping on the fly, and there is no LD resource to clump "
        f"them in: {shown}. The release's stored Clumps do not cover them at the settings asked, "
        "and LD never falls back to another ancestry: name an LD resource, or ask for the hits "
        "unclumped",
        analyses=unserved,
    )


# -- read -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Report:
    """One Analysis's part of an answer: how it was clumped (`Planned`) and, of its hits at the
    threshold, how many there are (`hits`), lead a clump (`leads`, before any limit), are not in
    the LD resource (`absent`), are an indel it could not tell from its reverse (`ambiguous`), are
    imputed, which are never clumped, and are otherwise not clumped. `truncated` says whether the
    limit left a lead out. `configurations` are the LD resources its computed rows were clumped
    with."""

    planned: Planned
    hits: int
    leads: int
    absent: int
    imputed: int
    ambiguous: int
    not_clumped: int
    truncated: bool
    configurations: tuple[ClumpConfiguration, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.planned, Mapping):
            object.__setattr__(self, "planned", Planned(**self.planned))
        object.__setattr__(self, "configurations", tuple(
            ClumpConfiguration(**one) if isinstance(one, Mapping) else one
            for one in self.configurations
        ))

    @property
    def n_unclumped(self) -> int:
        """The hits the LD resource does not hold, which a clumped table drops: at 5e-8 and from
        stored Clumps, the release's `n_unclumped_5e8`."""
        return self.absent + self.ambiguous


@dataclass(frozen=True, eq=False)
class Answer:
    """The Clump Leads, each Analysis's strongest first, in the release's Analysis order.

    `leads` are association rows, which the query resolves (`query.resolve(answer.leads)`);
    `clump_size` is each one's clump's hits, itself included, and `clump_source` whether it was
    `stored` or `computed`. `reports` is by `analysis_id`, an Analysis with no hit among them."""

    leads: Associations
    clump_size: np.ndarray
    clump_source: np.ndarray
    reports: Mapping[str, Report]
    plan: Plan = field(repr=False)

    @property
    def truncated(self) -> bool:
        """Whether the limit left out a lead of any Analysis."""
        return any(report.truncated for report in self.reports.values())

    def metadata(self) -> dict[str, Any]:
        """What the Data API reports of the answer, as its `metadata.clump` (`metadata`)."""
        return metadata(self.plan, self.reports)


def read(
    query: _StoreQueryBase,
    plan: Plan,
    *,
    source: Source | None = None,
    ld_store: LDStore | None = None,
    ld_stores: Mapping[str, LDStore] | None = None,
) -> Answer:
    """Read `plan` from the open release and LD resources it was made for: `ld_store` the one it
    calls `ld`, `ld_stores` its `ld_by_ancestry`. `source` reads the stored Analyses alone, which
    need no LD resource, or the computed ones alone; `metadata` then reports both.

    The LD resource's own refusal, of a chromosome it reads from a mask of its own, is raised as it
    gives it (`Refusal`), and a release whose variants cannot be looked up in it is refused before
    anything is read (`CpraNormalFormMismatch`)."""
    asked = [one for one in plan.analyses if source is None or one.source == source]
    stores: dict[str, LDStore] = {}
    for one in asked:
        if one.ld is not None and one.ld not in stores:
            store = ld_store if one.ld == "" else (ld_stores or {}).get(one.ld)
            if store is None:
                raise InputError(f"the plan clumps {one.analysis_id} in {one.label}: give it")
            require_ld_joinable(query.store, store)
            stores[one.ld] = store
    index = {query._analysis_index(one.analysis_id): one for one in asked}
    nothing = replace(
        Associations.empty(), variant_space=query.variant_space, analysis_space=query.analysis_space
    )
    parts: list[_Part] = []
    with reading_release(query.store.path):
        stored = {at: one for at, one in index.items() if one.source == "stored"}
        for run in _runs(query, sorted(stored)):
            parts.append(_read_run(query, plan, run, stored))
        for at in sorted(index.keys() - stored.keys()):
            one = index[at]
            assert one.ld is not None
            parts.append(_compute(query, plan, one, stores[one.ld]))
        with_n = bool(parts) and parts[0].leads.n is not None
        leads = Associations.concat([part.leads for part in parts] or [nothing], with_n=with_n)
        rows = strongest_first(leads, plan.limit)
        leads = query._finished(leads.take(rows))
    held = {key: report for part in parts for key, report in part.reports.items()}
    return Answer(
        leads,
        np.concatenate([part.sizes for part in parts] or [np.empty(0, np.int64)])[rows],
        np.concatenate([
            np.full(len(part.sizes), part.source, dtype=object) for part in parts
        ] or [np.empty(0, object)])[rows],
        {index[at].analysis_id: held[index[at].analysis_id] for at in sorted(index)},
        plan,
    )


@dataclass(frozen=True, eq=False)
class _Part:
    """The leads read together, underived, with each one's clump size, and their reports."""

    source: str
    leads: Associations
    sizes: np.ndarray
    reports: dict[str, Report]


def _report(
    plan: Plan, one: Planned, counts: Mapping[str, int], used: tuple[ClumpConfiguration, ...] = ()
) -> Report:
    truncated = plan.limit is not None and counts["leads"] > plan.limit
    return Report(planned=one, truncated=truncated, configurations=used, **counts)


def _runs(query: _StoreQueryBase, wanted: Sequence[int]) -> list[range]:
    """`wanted`, ascending Analysis indices, as runs whose rows lie together in the Clumps' tier,
    each read as one slice: of at most `RUN_ROWS` rows, or one Analysis. A run reaches over
    Analyses not asked for where they hold at most `GAP_ROWS` rows."""
    if not wanted:
        return []
    ends = np.sum([
        tier.offsets() for tiers in query._clump_tiers()
        if (tier := tiers.clumps_tier()) is not None
    ], axis=0)
    runs = [range(wanted[0], wanted[0] + 1)]
    for at in wanted[1:]:
        last = runs[-1]
        if (ends[at] - ends[last.stop] <= GAP_ROWS
                and ends[at + 1] - ends[last.start] <= RUN_ROWS):
            runs[-1] = range(last.start, at + 1)
        else:
            runs.append(range(at, at + 1))
    return runs


def _read_run(
    query: _StoreQueryBase, plan: Plan, run: range, stored: Mapping[int, Planned]
) -> _Part:
    ancestries = [stored[at].ancestry if at in stored else None for at in run]
    try:
        found = read_stored_leads(
            query, run, ancestries, threshold=plan.threshold, observed_only=plan.observed_only
        )
    except MalformedClumps:
        for at in run:  # read alone, the Analysis whose Clumps are damaged is named
            if at in stored:
                query._clumped_rows([stored[at].analysis_id], CLUMPS_THRESHOLD, None)
        raise
    return _Part("stored", found.leads, found.sizes, {
        stored[at].analysis_id: _report(
            plan, stored[at], {name: int(found.counts[name][k]) for name in COUNTS}
        )
        for k, at in enumerate(run) if at in stored
    })


def _compute(query: _StoreQueryBase, plan: Plan, one: Planned, store: LDStore) -> _Part:
    options = TopHitClumpOptions(ld_store=store, r2=plan.r2, kb=one.kb)
    clumped = query._clumped_rows([one.analysis_id], plan.threshold, options)._finish(
        observed_only=plan.observed_only, limit=None
    )
    status = clumped.clump_status
    leads = np.flatnonzero(status == "lead")
    counts = {name: int(np.count_nonzero(status == name)) for name in COUNTS[2:]}
    used = tuple(dict.fromkeys(entry for entry in clumped.ld_store if entry is not None))
    return _Part(
        "computed", clumped.associations.take(leads), clumped.n_in_clump[leads],
        {one.analysis_id: _report(
            plan, one, {"hits": len(status), "leads": len(leads), **counts}, used
        )},
    )


# -- the report -------------------------------------------------------------------------------


def metadata(plan: Plan, reports: Mapping[str, Report]) -> dict[str, Any]:
    """What the Data API's `metadata.clump` says of one release's clumped top hits, from the plan
    and every Analysis's report, whichever process read it.

    `source` is `stored`, `computed`, or `mixed`; the counts cover every Analysis. `r2` and `kb` are
    the on-the-fly clumping's as asked, None for a default, `configurations` what it used,
    `ld_stores` the resources by ancestry and `kb_capped` the ones whose reach capped a default
    window. `stored` is the release's recorded configuration and its stored Analyses' counts.
    The API keys `stored` and `kb_capped` by release, and adds each resource's `ld_id`."""
    computed = {key: one for key, one in reports.items() if one.planned.source == "computed"}
    stored = {key: one for key, one in reports.items() if one.planned.source == "stored"}
    found: dict[str, Any] = {
        "source": "mixed" if computed and stored else "computed" if computed else "stored",
        "r2": plan.r2 if computed else None,
        "kb": plan.kb if computed else None,
        **_counts(reports.values()),
        "ld_stores": {one.planned.ld_ancestry: one.planned.label for one in computed.values()},
        "configurations": _distinct(one.configurations for one in computed.values()),
        "analyses": {key: _analysis(one) for key, one in reports.items()},
        "stored": {},
    }
    if computed:
        found["kb_source"] = "default" if plan.kb is None else "user"
        found["kb_capped"] = {
            one.planned.ld_ancestry: one.planned.kb
            for one in computed.values() if one.planned.kb_capped
        }
    if stored:
        assert plan.recorded is not None
        found["stored"] = {
            "configuration": dict(plan.recorded.configuration), **_counts(stored.values())
        }
    return found


def _counts(reports: Iterable[Report]) -> dict[str, int]:
    held = list(reports)
    return {name: sum(getattr(one, name) for one in held) for name in COUNTS}


def _analysis(report: Report) -> dict[str, Any]:
    one = report.planned
    return {
        **_counts([report]), "source": one.source, "r2": one.r2,
        "r2_by_chromosome": dict(one.r2_by_chromosome), "kb": one.kb, "label": one.label,
    }


def _distinct(used: Iterable[Iterable[ClumpConfiguration]]) -> list[dict[str, Any]]:
    """Each configuration once, less its provenance digest, in one order whatever the request's."""
    found = {}
    for entry in {one for each in used for one in each}:
        shown = {key: value for key, value in asdict(entry).items() if key != "provenance_sha256"}
        found[json.dumps(shown, sort_keys=True)] = shown
    return [found[key] for key in sorted(found)]


# -- composed ---------------------------------------------------------------------------------


def ancestries(query: _StoreQueryBase, analyses: Sequence[str]) -> dict[str, str]:
    """Each of `analyses`' Assigned Ancestry, `""` for an Unassigned one, once each in the release's
    Analysis order. An Analysis the release does not hold raises `UnknownAnalysisError`."""
    rows = {one: query._analyses.by_id(one) for one in query._in_analysis_order(analyses) if one}
    return {one: (row or {}).get("assigned_ancestry", "").strip() for one, row in rows.items()}


def answer(
    query: _StoreQueryBase,
    analyses: Sequence[str],
    *,
    threshold: float = CLUMPS_THRESHOLD,
    limit: int | None = None,
    observed_only: bool = False,
    r2: float | None = None,
    kb: float | None = None,
    ld_store: LDStore | None = None,
    ld_stores: Mapping[str, LDStore] | None = None,
    name: str | None = None,
    names: Mapping[str, str] | None = None,
) -> Answer:
    """The Clump Leads of `analyses` at two-sided p <= `threshold`, at most `limit` strongest for
    each, as the Data API answers them: `recorded`, `describe`, `plan` and `read` composed.

    `ld_store` is the LD resource the request names: every Analysis is clumped in it, and read from
    stored Clumps only where they were made with it. `ld_stores`, by ancestry, are those to clump
    an Analysis in where the stored Clumps do not answer it. The caller owns the handles. With
    neither, an Analysis the stored Clumps do not answer is refused. `name` is what reports and
    refusals call `ld_store`, and `names` what they call each of `ld_stores`."""
    served = ld_stores or {}
    called = names or {}
    planned = plan(
        ancestries(query, analyses), recorded(query),
        threshold=threshold, limit=limit, observed_only=observed_only, r2=r2, kb=kb,
        ld=None if ld_store is None else describe(ld_store, name),
        ld_by_ancestry={one: describe(store, called.get(one)) for one, store in served.items()},
    )
    return read(query, planned, ld_store=ld_store, ld_stores=served)


__all__ = [
    "Answer",
    "LDResource",
    "Plan",
    "Planned",
    "Recorded",
    "Report",
    "ancestries",
    "answer",
    "describe",
    "metadata",
    "plan",
    "read",
    "recorded",
]
