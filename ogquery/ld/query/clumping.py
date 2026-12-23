"""Greedy clumping on an LD Store, equal to `plink2 --clump` (ld-store §9; ogld#6).

From format 0.2.0 a lead's partners are its Partner Rows row (partner-rows §7, §8.2): one frame
read and one decode, filtered to the hits still open in its component. The hits are split into
components first — per chromosome, cut wherever two consecutive positions are W apart or more —
because no lead can reach a hit in another one, and so each component's greedy is independent
(partner-rows §8.2). Components are therefore the unit of parallel work: one task each, on the
reader's bounded pool, and the answer is the same at any number of them (§9.2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ogquery.ld.format import Refusal, RefusalReason
from ogquery.ld.format.geometry import global_rows, local_rows
from ogquery.ld.query.reader import Reader
from ogquery.ld.query.requests import (
    Window,
    absent_chromosomes,
    judge_chromosomes,
    limits_of,
    own_r2_by_chromosome,
    r2_by_chromosome,
    window_before_lookup,
    window_of,
)
from ogquery.ld.query.results import Clumps


def clump(
    reader: Reader,
    alids: Sequence[str],
    score: npt.ArrayLike,
    *,
    r2: float | None,
    kb: float,
    p: npt.ArrayLike | None = None,
    p1: float | None = None,
    p2: float | None = None,
    window_bp: float | None = None,
) -> Clumps:
    """Clump the present `alids` by `score`, strongest first (ogld#6).

    `score` is |z| or −log10 p, one per ALID, finite and ≥ 0; never raw p, which
    underflows to 0 past |z| ≈ 38. `window_bp` is the window in bp when the caller holds it
    exactly, kb × 1,000 unset (`ogquery.ld.query.requests.Window`). Judged by
    `ogquery.ld.query.requests.window_of` before a key is looked up (`window_before_lookup`),
    or, in a Genotype Store that reads a chromosome from its own sample mask, first by each
    chromosome the request names (`judge_chromosomes`) and then by it. `window_of` asks
    `ogquery.ld.format.judge_partner_request`: it refuses a store that holds no Partner Rows and
    a
    threshold below the store's own t_partner within `near_bp`, naming the store and both numbers,
    before any frame is read. Each lead's joiners are its Partner Rows row among the hits still
    open in its component (partner-rows §8.2); a pair the row does not hold is below the Partner
    Floor or is no pair, and cannot reach an answered r2.

    Greedy: the strongest unclumped variant leads, and every unclumped variant within
    the window (distance < W) with r̂² > r2 of it joins it, as `plink2 --clump` does (ld-store
    §9). Because leads are taken strongest first, a member joins the strongest lead it
    reaches. Ties go to genomic order, then ALID.

    `p`, `p1` and `p2` are plink2's `--clump-p1` and `--clump-p2` (all three or none): `p` is each
    ALID's p-value, one per ALID, in [0, 1] (0 is accepted: `score` ranks); `score` stays the
    ranking. Only a hit with p < p1 may lead; a hit with p < p2 may join a lead but not lead; a hit
    with p >= p2 is left out of the answer and named in `Clumps.above_p2`, apart from `absent`. A
    hit with p1 <= p < p2 that no lead reaches is named in `Clumps.unled`. An ALID requested
    more than once must give the same p each time. Given none of the three, nothing here differs
    from a clump that never heard of p.
    """
    limits, window = limits_of(reader), Window(kb, window_bp)
    early = None if r2 is None else window_before_lookup(limits, r2=r2, window=window)
    scores = _checked_score(score, len(alids))
    with_p = not (p is None and p1 is None and p2 is None)
    p_values = _checked_p_values(p, p1, p2, len(alids)) if with_p else None
    if p_values is not None:
        _refuse_differing_p(alids, p_values)

    found = reader.rows_of(alids)
    present = found >= 0
    absent = tuple(alid for alid, ok in zip(alids, present, strict=True) if not ok)
    rows, scores = found[present], scores[present]
    # rows_of has already compared the complete stored ALID, not only its locus.
    names = np.array([a for a, ok in zip(alids, present, strict=True) if ok], dtype=np.str_)

    # Each distinct row is one hit, however many requests name it; duplicates scatter afterwards,
    # and a row is ordered by its strongest request's score, as the greedy takes it.
    hits, first, back = np.unique(rows, return_index=True, return_inverse=True)
    # A hit's strength is the strongest score any request of it gives; every score is ≥ 0, so
    # the max over none is −inf rather than a zero a score could equal.
    strength = np.full(len(hits), -np.inf)
    np.maximum.at(strength, back, scores)
    chrom, position = reader.loci_of(hits)
    # Judged by every chromosome the request names, its Absent keys' too; in a masked Store before
    # the Store's own t_far, so a masked chromosome's refusal names its t_far (opengwasdb#538).
    # Before any p filter: a hit the p filter drops still names its chromosome.
    named = [*chrom.tolist(), *absent_chromosomes(reader, absent)]
    if r2 is None:
        thresholds, window_bp = own_r2_by_chromosome(limits, named, window=window)
    else:
        judge_chromosomes(limits, named, r2=r2, window=window)
        window_bp = window_of(limits, r2=r2, window=window) if early is None else early
        thresholds = r2_by_chromosome(limits, named, r2)
    if p_values is not None:
        assert p1 is not None and p2 is not None
        return _clump_with_p(
            reader, names, scores, p_values[present], absent, hits, first, back, strength,
            chrom, position, p1=p1, p2=p2, r2=r2, thresholds=thresholds, window=window_bp,
        )  # fmt: skip
    lead, r_lead = _components(
        reader, hits, strength, chrom, position, thresholds=thresholds, window=window_bp
    )
    return Clumps(
        alid=names,
        chrom=chrom[back],
        position=position[back],
        score=scores,
        lead=names[first[lead[back]]],
        r=r_lead[back],
        absent=absent,
        r2=r2,
        window_bp=window_bp,
        r2_by_chromosome=thresholds,
    )


def _clump_with_p(
    reader: Reader,
    names: npt.NDArray[np.str_],
    scores: npt.NDArray[np.float64],
    p_values: npt.NDArray[np.float64],
    absent: tuple[str, ...],
    hits: npt.NDArray[np.int64],
    first: npt.NDArray[np.int64],
    back: npt.NDArray[np.int64],
    strength: npt.NDArray[np.float64],
    chrom: npt.NDArray[np.str_],
    position: npt.NDArray[np.int64],
    *,
    p1: float,
    p2: float,
    r2: float | None,
    thresholds: Mapping[str, float],
    window: float,
) -> Clumps:
    """`clump` given p-values: each hit has one p, only p < p1 may lead, p < p2 may join, p >= p2
    is `above_p2`, and a hit no lead reaches is `unled`. Rows are only the clumped requests."""
    hit_p = np.empty(len(hits))
    hit_p[back] = p_values
    kept = np.flatnonzero(hit_p < p2)
    above_p2 = tuple(names[hit_p[back] >= p2].tolist())
    lead_of_kept, r_of_kept = _components(
        reader,
        hits[kept],
        strength[kept],
        chrom[kept],
        position[kept],
        thresholds=thresholds,
        window=window,
        may_lead=hit_p[kept] < p1,
    )
    lead = np.full(len(hits), -1, dtype=np.int64)
    r_lead = np.full(len(hits), np.nan)
    lead[kept] = np.where(lead_of_kept >= 0, kept[lead_of_kept], -1)
    r_lead[kept] = r_of_kept
    led = lead[back] >= 0
    # A hit at or above p2 is in neither list below; one below p2 with no lead is `unled`.
    unled = tuple(names[~led & (hit_p[back] < p2)].tolist())
    return Clumps(
        alid=names[led],
        chrom=chrom[back][led],
        position=position[back][led],
        score=scores[led],
        lead=names[first[lead[back]]][led],
        r=r_lead[back][led],
        absent=absent,
        r2=r2,
        window_bp=window,
        r2_by_chromosome=thresholds,
        above_p2=above_p2,
        unled=unled,
    )


@dataclass(frozen=True)
class _Component:
    """Hits with no gap of W or more between neighbours: one unit of independent work.

    `part` is the component's indices in the clump's hit array, so its results scatter back
    without a search; `rows` are those hits' Variant Set rows, ascending, `local` the same hits as
    their chromosome's rows, and `position` their positions. `start` is the first Variant Set row of
    the hits' chromosome, which is what turns a Partner Rows row's chromosome-local partner into a
    Variant Set row (partner-rows §7).
    """

    chrom: str
    start: int
    part: npt.NDArray[np.int64]
    rows: npt.NDArray[np.int64]
    local: npt.NDArray[np.int64]
    position: npt.NDArray[np.int64]
    score: npt.NDArray[np.float64]
    r2: float
    may_lead: npt.NDArray[np.bool_] | None = None


def _components(
    reader: Reader,
    rows: npt.NDArray[np.int64],
    scores: npt.NDArray[np.float64],
    chrom: npt.NDArray[np.str_],
    position: npt.NDArray[np.int64],
    *,
    thresholds: Mapping[str, float],
    window: float,
    may_lead: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Each hit's lead, as an index into `rows`, and its signed r with it; -1 for a hit that
    may not lead and that no lead reaches.

    A clump cannot cross chromosomes (ADR 0095), and inside one it cannot reach across a gap of W
    or more (partner-rows §8.2), so the hits are split there and each part clumped on its own. The
    parts are independent, so they run serially or on the reader's bounded pool alike, and the
    results are scattered by hit index: the answer is the same at any concurrency (§9.2). A refusal
    was decided before the first task; a frame that fails its checks fails the whole request, with
    no partial result.
    """
    lead = np.full(len(rows), -1, dtype=np.int64)
    r_lead = np.full(len(rows), np.nan)
    tasks: list[_Component] = []
    for name in np.unique(chrom):
        members = np.flatnonzero(chrom == name)
        start = reader.chromosome_range(str(name))[0]
        # Hits on one chromosome ascend with their rows, and so with their positions (ld-store §2).
        cuts = np.flatnonzero(np.diff(position[members]) >= window) + 1
        tasks.extend(
            _Component(
                str(name),
                start,
                part,
                rows[part],
                local_rows(rows[part], start),
                position[part],
                scores[part],
                thresholds[str(name)],
                None if may_lead is None else may_lead[part],
            )
            for part in np.split(members, cuts)
        )
    workers = reader._query_workers
    if workers == 1 or len(tasks) <= 1:
        results = [_component(reader, task, window=window) for task in tasks]
    else:
        results = _pooled(reader, tasks, workers, window=window)
    for part, local, values in results:
        # With may_lead, a hit may be left with no lead (-1), which indexes nothing.
        lead[part] = part[local] if may_lead is None else np.where(local >= 0, part[local], -1)
        r_lead[part] = values
    return lead, r_lead


def _pooled(
    reader: Reader,
    tasks: list[_Component],
    workers: int,
    *,
    window: float,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]]:
    """The tasks on `workers` threads, in task order (partner-rows §9.2).

    A failed task fails the whole request: the others are cancelled, the pool drains what it is
    already running, and the failure is raised with no result assembled from the tasks that
    finished (§8.2).
    """
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ogld_clump") as pool:
        futures = [pool.submit(_component, reader, task, window=window) for task in tasks]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def _component(
    reader: Reader, task: _Component, *, window: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """One component's greedy: each hit's lead, as an index into `task.rows`, and its signed r.

    Strongest first; ties by the global row, which is the engine's order (ld-store §2). plink2's
    edges, which the owner ruled `clump` follows (10 November 2026): a variant joins at r̂² **>** r2
    and distance **<** W. Each lead reads its own Partner Rows row once, one frame at most, and
    keeps the entries that are hits of its component and still open: never a pair with a hit another
    lead took, and never a square among the hits (ogld#14). A hit that another lead takes is never
    read.
    """
    lo, hi = int(task.rows[0]), int(task.rows[-1])
    # A hit's slot, -1 for a row of the span that is no hit: filtering a row is array indexing.
    slots = np.full(hi - lo + 1, -1, dtype=np.int64)
    slots[task.rows - lo] = np.arange(len(task.rows), dtype=np.int64)
    lead = np.full(len(task.rows), -1, dtype=np.int64)
    r_lead = np.full(len(task.rows), np.nan)
    with reader.clump_rows(task.chrom, task.local, window) as partner_row:
        order = np.lexsort((task.rows, -task.score))
        if task.may_lead is not None:
            order = order[task.may_lead[order]]  # only p < p1 leads
        for i in order.tolist():
            if lead[i] >= 0:
                continue
            lead[i], r_lead[i] = i, 1.0
            partners, codes = partner_row(int(task.local[i]))
            at_rows = global_rows(partners, task.start)
            inside = (at_rows >= lo) & (at_rows <= hi)
            at = slots[at_rows[inside] - lo]
            r = reader.encoding.dequantise(codes[inside])
            exists = at >= 0
            at, r = at[exists], r[exists]
            joins = (
                (lead[at] < 0)
                & (r * r > task.r2)
                & (np.abs(task.position[at] - task.position[i]) < window)
            )
            at, r = at[joins], r[joins]
            lead[at], r_lead[at] = i, r
    return task.part, lead, r_lead


def _checked_score(score: npt.ArrayLike, expected: int) -> npt.NDArray[np.float64]:
    """`score` as floats, if there is one finite, non-negative number per ALID; else refused."""
    try:
        values = np.asarray(score, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise Refusal(RefusalReason.INVALID, f"a score must be numbers: {error}") from error
    if values.ndim != 1 or len(values) != expected:
        raise Refusal(
            RefusalReason.INVALID,
            f"a score is one number per ALID: {expected} ALIDs, score of shape {values.shape}",
        )
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise Refusal(RefusalReason.INVALID, "a score must be finite and ≥ 0 (|z| or −log10 p)")
    return values


def _checked_p_values(
    p: npt.ArrayLike | None, p1: float | None, p2: float | None, expected: int
) -> npt.NDArray[np.float64] | None:
    """`p` as floats, one per ALID in [0, 1], if given with 0 < p1 <= p2 <= 1; None if none of the
    three is given; any other combination refused, naming what is missing (plink2's
    `--clump-p1` and `--clump-p2`)."""
    given = {"p": p, "p1": p1, "p2": p2}
    if all(v is None for v in given.values()):
        return None
    missing = [name for name, v in given.items() if v is None]
    if missing:
        raise Refusal(
            RefusalReason.INVALID,
            f"p, p1 and p2 are given together or not at all: {', '.join(missing)} missing",
        )
    assert p is not None and p1 is not None and p2 is not None
    for name, value in (("p1", p1), ("p2", p2)):
        if not 0 < value <= 1:  # also refuses NaN
            raise Refusal(RefusalReason.INVALID, f"{name} must be in (0, 1], not {value!r}")
    if p2 < p1:
        raise Refusal(RefusalReason.INVALID, f"p2 must be at least p1, not p1 {p1!r}, p2 {p2!r}")
    try:
        values = np.asarray(p, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise Refusal(RefusalReason.INVALID, f"p must be numbers: {error}") from error
    if values.ndim != 1 or len(values) != expected:
        raise Refusal(
            RefusalReason.INVALID,
            f"p is one number per ALID: {expected} ALIDs, p of shape {values.shape}",
        )
    bad = ~((values >= 0) & (values <= 1))  # also catches NaN
    if bad.any():
        raise Refusal(
            RefusalReason.INVALID,
            f"p must be in [0, 1], not {values[bad][0]!r} (ALID {int(np.flatnonzero(bad)[0])})",
        )
    return values


def _refuse_differing_p(alids: Sequence[str], p_values: npt.NDArray[np.float64]) -> None:
    """Refuse an ALID requested more than once with different p, present or absent: a request's p
    and score belong together, so one request's p is never read with another's score."""
    seen: dict[str, float] = {}
    for alid, value in zip(alids, p_values.tolist(), strict=True):
        if seen.setdefault(alid, value) != value:
            raise Refusal(
                RefusalReason.INVALID,
                f"{alid} is requested more than once with different p: {seen[alid]!r} and "
                f"{value!r}",
            )
