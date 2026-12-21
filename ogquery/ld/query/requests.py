"""What `proxies` and `clump` share: judging a request against the store (ld-store §9; ogld#6)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from ogquery.alid import cpra_locus, sorted_alid_locus
from ogquery.ld.format import Decision, judge_partner_request
from ogquery.ld.query.reader import Reader


def window_of(reader: Reader, *, r2: float, kb: float) -> float:
    """The request's window in bp, W = kb × 1,000, or the refusal it is given instead.

    It is compared with the distances and the thresholds the store recorded, never a rounded
    display. From 0.2.0 both queries read the Partner Rows and nothing else, so a store that holds
    none is refused first, naming the missing component and `opengwasdb ld derive-partners`, rather
    than answered from the Near Band (partner-rows §5.1, §8.1). Then the request is judged with the
    store's own t_partner as well as its t_far: within `near_bp` a threshold below t_partner is the
    refusal `threshold_below_t_partner`, decided before any frame is read.
    """
    t_partner = reader.require_partner_rows()
    p = reader.provenance
    decision = judge_partner_request(
        r2=r2,
        kb=kb,
        t_far=p["t_far"],
        near_bp=p["near_bp"],
        far_bp=p["far_bp"],
        t_partner=t_partner,
        store=reader.location,
    )
    decision.raise_if_refused()
    return decision.window_bp


def window_before_lookup(reader: Reader, *, r2: float, kb: float) -> float | None:
    """The request's window, judged before any key is looked up, or None for a store whose
    request is judged by its chromosomes first (opengwasdb#538).

    Every LD Store, and every Genotype Store but one that reads a chromosome from its own sample
    mask, is judged here, in the order it always was: missing Partner Rows and the thresholds are
    refused before any read (ld-store §9), so a key the lookup would refuse never preempts them.
    A masked store's request is judged once its keys have named their chromosomes
    (`judge_chromosomes`, then `window_of`); its Partner Rows, which it computes, are still
    required here, before any read."""
    if reads_masked_chromosomes(reader):
        reader.require_partner_rows()
        return None
    return window_of(reader, r2=r2, kb=kb)


def reads_masked_chromosomes(reader: Reader) -> bool:
    """Whether the store holds a restricted mask: some chromosome read from fewer samples than
    its sample axis holds, a Genotype Store of 0.3.0 with Y or MT beside the autosomes
    (opengwasdb#538). Keyed on the mask, never on the floors: at a large n both t_far are capped
    at 0.001 (an axis of 25,000 and Y's 22,000) and are equal, yet Y is still restricted. An LD
    Store, a Genotype Store before 0.3.0 and a 0.3.0 Store of one mask hold none."""
    return bool(restricted_chromosomes(reader))


def restricted_chromosomes(reader: Reader) -> frozenset[str]:
    """The chromosomes the store reads from a mask of fewer samples than its axis (its `n` below
    `panel.n`), which the reader validated at open; none in a store without `sample_masks`."""
    p = cast("Mapping[str, Any]", reader.provenance)
    if "sample_masks" not in p:
        return frozenset()
    axis = p["panel"]["n"]
    return frozenset(str(c) for c, entry in p["chromosomes"].items() if entry["n"] != axis)


def judge_chromosomes(reader: Reader, chromosomes: Iterable[str], *, r2: float, kb: float) -> None:
    """Refuse the request on any of `chromosomes` read from a restricted mask
    (`restricted_chromosomes`) whose own t_far (`Reader.t_far_of`) does not answer it, naming the
    chromosome and its t_far (opengwasdb#538): a chromosome a Genotype Store reads from its own
    sample mask keeps its pairs at its own floor, so a request a Store of it alone would refuse is
    refused here too, naming it, never answered from that floor in silence, and so even where its
    t_far equals the store's. A chromosome of the whole axis adds nothing, so every LD Store is
    judged exactly as before. In a store with a restricted mask (`reads_masked_chromosomes`) this
    runs before `window_of`; in any other store `window_of` has judged the request first
    (`window_before_lookup`)."""
    p = reader.provenance
    restricted = restricted_chromosomes(reader)
    for chrom in sorted({str(c) for c in chromosomes}):
        if chrom not in restricted:
            continue
        t_far = reader.t_far_of(chrom)
        decision = judge_partner_request(
            r2=r2,
            kb=kb,
            t_far=t_far,
            near_bp=p["near_bp"],
            far_bp=p["far_bp"],
            t_partner=reader.require_partner_rows(),
            store=f"{reader.location}, chromosome {chrom}",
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
    reader: Reader, chromosomes: Iterable[str], *, kb: float
) -> tuple[Mapping[str, float], float]:
    """Each named chromosome's own t_far, judged for this request, and its window.

    The mapping follows the store's chromosome order. Every chromosome is judged once by the
    ordinary Partner Rows rule at its own threshold; an empty request is judged at the store's.
    """
    named = {str(c) for c in chromosomes}
    held = [c for c in reader.chromosomes if c in named]
    if not held:
        return {}, window_of(reader, r2=float(reader.provenance["t_far"]), kb=kb)
    t_partner = reader.require_partner_rows()
    p = reader.provenance
    thresholds: dict[str, float] = {}
    window: float | None = None
    for chrom in held:
        r2 = reader.t_far_of(chrom)
        decision = judge_partner_request(
            r2=r2,
            kb=kb,
            t_far=r2,
            near_bp=p["near_bp"],
            far_bp=p["far_bp"],
            t_partner=t_partner,
            store=f"{reader.location}, chromosome {chrom}",
        )
        decision.raise_if_refused()
        thresholds[chrom] = r2
        window = decision.window_bp
    assert window is not None
    return thresholds, window


def r2_by_chromosome(
    reader: Reader, chromosomes: Iterable[str], r2: float
) -> Mapping[str, float]:
    """The explicit r² for every chromosome the request names, in store order."""
    named = {str(c) for c in chromosomes}
    return {chrom: r2 for chrom in reader.chromosomes if chrom in named}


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
