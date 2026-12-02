"""What `proxies` and `clump` share: judging a request against the store (ld-store §9; ogld#6)."""

from __future__ import annotations

from collections.abc import Iterable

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


def judge_chromosomes(reader: Reader, chromosomes: Iterable[str], *, r2: float, kb: float) -> None:
    """Refuse the request on any of `chromosomes` whose own t_far (`Reader.t_far_of`) is not the
    store's and does not answer it, naming the chromosome and its t_far (opengwasdb#538): a
    chromosome a Genotype Store reads from its own sample mask keeps its pairs at its own floor,
    so a request a Store of it alone would refuse is refused here too, never answered from that
    floor in silence. `window_of` has judged the store's own t_far first; a chromosome at it adds
    nothing, so every LD Store is judged exactly as before."""
    p = reader.provenance
    for chrom in sorted({str(c) for c in chromosomes}):
        t_far = reader.t_far_of(chrom)
        if t_far == p["t_far"]:
            continue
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
            ).raise_if_refused()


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
