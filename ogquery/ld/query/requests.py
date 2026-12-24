"""What `proxies` and `clump` share: judging a request against the store (ld-store §9; ogld#6).

A request is judged from the store's `Limits`, never from an open handle, so the LD operations
(`ogquery.ld.operations`; ogquery#80) judge a request in a process that holds no store open by
the same functions the queries judge one by (`limits_of` supplies them from a reader).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from ogquery.alid import cpra_locus, sorted_alid_locus
from ogquery.ld.format import Decision, judge_partner_request
from ogquery.ld.query.reader import Reader


@dataclass(frozen=True)
class Limits:
    """What a request on one LD Store or Genotype Store is judged by (ld-store §7, §9): its name,
    which a refusal gives, its thresholds and distances as recorded, the chromosomes it holds in
    its order, each one's own t_far, and those it reads from a restricted sample mask
    (opengwasdb#538). Plain values: it crosses a process by pickle or JSON, and a list read back
    from JSON is held as a tuple again."""

    name: str
    t_far: float
    t_partner: float
    near_bp: int
    far_bp: int
    chromosomes: tuple[str, ...]
    t_far_by_chromosome: Mapping[str, float]
    restricted: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "chromosomes", tuple(self.chromosomes))
        object.__setattr__(self, "t_far_by_chromosome", dict(self.t_far_by_chromosome))
        object.__setattr__(self, "restricted", tuple(self.restricted))

    def t_far_of(self, chrom: str) -> float:
        """`chrom`'s own t_far, or the store's for a chromosome it records none of."""
        return self.t_far_by_chromosome.get(chrom, self.t_far)


def limits_of(reader: Reader, name: str | None = None) -> Limits:
    """The `Limits` of the store `reader` reads, named `name`, its location by default.

    From 0.2.0 both queries read the Partner Rows and nothing else, so a store that holds none is
    refused here, first, naming the missing component and `opengwasdb ld derive-partners`, rather
    than answered from the Near Band (partner-rows §5.1, §8.1)."""
    t_partner = reader.require_partner_rows()
    p = reader.provenance
    chromosomes = tuple(reader.chromosomes)
    return Limits(
        name=reader.location if name is None else name,
        t_far=p["t_far"],
        t_partner=t_partner,
        near_bp=p["near_bp"],
        far_bp=p["far_bp"],
        chromosomes=chromosomes,
        t_far_by_chromosome={chrom: reader.t_far_of(chrom) for chrom in chromosomes},
        restricted=tuple(sorted(restricted_chromosomes(reader))),
    )


@dataclass(frozen=True)
class Window:
    """A request's window: the `kb` it was given in and, when the caller holds it exactly, its
    width in bp. Unset, `bp` is kb × 1,000; a default the store's far_bp caps is held to the bp
    (ogquery#80), as kb × 1,000 in floating point falls short of some far_bp."""

    kb: float
    bp: float | None = None


def default_window(wanted_kb: float, far_bp: int) -> Window:
    """A default window: `wanted_kb`, or the store's reach where that is less. The reach is
    far_bp to the bp, and its kb the nearest float at or below far_bp / 1,000, which is what the
    Data API reports (owner, 13 Dec 2026: a default is capped, a given kb refused)."""
    if float(wanted_kb) * 1000 <= far_bp:
        return Window(float(wanted_kb), float(wanted_kb) * 1000)
    kb = far_bp / 1000
    while kb * 1000 > far_bp:
        kb = math.nextafter(kb, 0.0)
    return Window(kb, float(far_bp))


def _judged(limits: Limits, *, r2: float, window: Window, t_far: float, store: str) -> Decision:
    return judge_partner_request(
        r2=r2,
        kb=window.kb,
        window_bp=window.bp,
        t_far=t_far,
        near_bp=limits.near_bp,
        far_bp=limits.far_bp,
        t_partner=limits.t_partner,
        store=store,
    )


def window_of(limits: Limits, *, r2: float, window: Window) -> float:
    """The request's window in bp, W, or the refusal it is given instead.

    It is compared with the distances and the thresholds the store recorded, never a rounded
    display: the request is judged with the store's own t_partner as well as its t_far, so within
    `near_bp` a threshold below t_partner is the refusal `threshold_below_t_partner`, decided
    before any frame is read.
    """
    decision = _judged(limits, r2=r2, window=window, t_far=limits.t_far, store=limits.name)
    decision.raise_if_refused()
    return decision.window_bp


def window_before_lookup(limits: Limits, *, r2: float, window: Window) -> float | None:
    """The request's window, judged before any key is looked up, or None for a store whose
    request is judged by its chromosomes first (opengwasdb#538).

    Every LD Store, and every Genotype Store but one that reads a chromosome from its own sample
    mask, is judged here, in the order it always was: missing Partner Rows (`limits_of`) and the
    thresholds are refused before any read (ld-store §9), so a key the lookup would refuse never
    preempts them. A masked store's request is judged once its keys have named their chromosomes
    (`judge_chromosomes`, then `window_of`)."""
    if limits.restricted:
        return None
    return window_of(limits, r2=r2, window=window)


def restricted_chromosomes(reader: Reader) -> frozenset[str]:
    """The chromosomes the store reads from a mask of fewer samples than its axis (its `n` below
    `panel.n`), which the reader validated at open; none in a store without `sample_masks`.
    Keyed on the mask, never on the floors: at a large n both t_far are capped at 0.001 (an axis
    of 25,000 and Y's 22,000) and are equal, yet Y is still restricted. An LD Store, a Genotype
    Store before 0.3.0 and a 0.3.0 Store of one mask hold none."""
    p = cast("Mapping[str, Any]", reader.provenance)
    if "sample_masks" not in p:
        return frozenset()
    axis = p["panel"]["n"]
    return frozenset(str(c) for c, entry in p["chromosomes"].items() if entry["n"] != axis)


def judge_chromosomes(
    limits: Limits, chromosomes: Iterable[str], *, r2: float | None, window: Window
) -> None:
    """Refuse the request on any of `chromosomes` read from a restricted mask
    (`Limits.restricted`) whose own t_far (`Limits.t_far_of`) does not answer it, naming the
    chromosome and its t_far (opengwasdb#538): a chromosome a Genotype Store reads from its own
    sample mask keeps its pairs at its own floor, so a request a Store of it alone would refuse is
    refused here too, naming it, never answered from that floor in silence, and so even where its
    t_far equals the store's. `r2` None is each chromosome's own t_far. A chromosome of the whole
    axis adds nothing, so every LD Store is judged exactly as before. In a store with a restricted
    mask this runs before `window_of`; in any other store `window_of` has judged the request
    first (`window_before_lookup`)."""
    for chrom in sorted({str(c) for c in chromosomes}):
        if chrom not in limits.restricted:
            continue
        t_far = limits.t_far_of(chrom)
        decision = _judged(
            limits,
            r2=t_far if r2 is None else r2,
            window=window,
            t_far=t_far,
            store=f"{limits.name}, chromosome {chrom}",
        )
        if decision.refusal is not None:
            Decision(
                decision.refusal,
                f"chromosome {chrom}, read from its own sample mask: {decision.detail}",
                decision.window_bp,
                limit=decision.limit,
                limit_value=decision.limit_value,
                requested=decision.requested,
                chromosome=chrom if decision.limit == "t_far" else None,
            ).raise_if_refused()


def own_r2_by_chromosome(
    limits: Limits, chromosomes: Iterable[str], *, window: Window
) -> tuple[Mapping[str, float], float]:
    """Each named chromosome's own t_far, judged for this request, and its window.

    The mapping follows the store's chromosome order. Every chromosome is judged once by the
    ordinary Partner Rows rule at its own threshold; an empty request is judged at the store's.
    """
    named = {str(c) for c in chromosomes}
    held = [c for c in limits.chromosomes if c in named]
    if not held:
        return {}, window_of(limits, r2=float(limits.t_far), window=window)
    thresholds: dict[str, float] = {}
    window_bp: float | None = None
    for chrom in held:
        r2 = limits.t_far_of(chrom)
        decision = _judged(
            limits, r2=r2, window=window, t_far=r2, store=f"{limits.name}, chromosome {chrom}"
        )
        decision.raise_if_refused()
        thresholds[chrom] = r2
        window_bp = decision.window_bp
    assert window_bp is not None
    return thresholds, window_bp


def r2_by_chromosome(
    limits: Limits, chromosomes: Iterable[str], r2: float
) -> Mapping[str, float]:
    """The explicit r² for every chromosome the request names, in store order."""
    named = {str(c) for c in chromosomes}
    return {chrom: r2 for chrom in limits.chromosomes if chrom in named}


def published_t_far(reader: Reader, chromosomes: Iterable[str]) -> float:
    """The t_far a result over `chromosomes` publishes: the largest of theirs, which bounds every
    unstored pair of each, or the store's own when there are none (opengwasdb#538)."""
    held = [reader.t_far_of(str(c)) for c in set(chromosomes)]
    return max(held) if held else float(reader.provenance["t_far"])


def absent_chromosomes(reader: Reader, absent: Iterable[str]) -> list[str]:
    """The chromosome each Absent key names, where the store holds that chromosome
    (opengwasdb#538). A request is judged, and its Bound published, by every chromosome it names,
    present or not: a Store of Y alone refuses r² 0.05 before it looks a key up, so an Absent Y
    key in the one Store is judged by Y's t_far too, never answered empty at the Store's. A key
    that names no chromosome (malformed), or one the store does not hold, names none here: no
    t_far but the Store's is recorded for it, and the Store's has judged the request already."""
    named = []
    for key in absent:
        locus = cpra_locus(key) or sorted_alid_locus(key)
        if locus is not None and holds_chromosome(reader, locus[0]):
            named.append(locus[0])
    return named


def holds_chromosome(reader: Reader, chrom: str) -> bool:
    """Whether the store's Variant Set holds `chrom`: `chromosome_range` refuses one it does not."""
    try:
        reader.chromosome_range(chrom)
    except ValueError:
        return False
    return True
