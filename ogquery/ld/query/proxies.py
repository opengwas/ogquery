"""Proxies: each query variant's partners above an r², within a window (ld-store §9; ogld#6)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ogquery.ld.format import Codes
from ogquery.ld.format.geometry import global_rows, local_rows, owners
from ogquery.ld.query.reader import Reader
from ogquery.ld.query.requests import (
    Window,
    absent_chromosomes,
    judge_chromosomes,
    limits_of,
    own_r2_by_chromosome,
    published_t_far,
    r2_by_chromosome,
    window_before_lookup,
    window_of,
)
from ogquery.ld.query.results import Proxies


def proxies(
    reader: Reader,
    alids: Sequence[str],
    *,
    r2: float | None,
    kb: float,
    window_bp: float | None = None,
) -> Proxies:
    """Every partner of each present ALID within kb × 1,000 bp with r̂² ≥ r2 (ogld#6).

    `window_bp` is the window in bp when the caller holds it exactly, kb × 1,000 unset
    (`ogquery.ld.query.requests.Window`). Judged by `ogquery.ld.query.requests.window_of` before
    a key is looked up
    (`window_before_lookup`), or, in a Genotype Store that reads a chromosome from its own sample
    mask, first by each chromosome the request names (`judge_chromosomes`) and then by it.
    `window_of` asks
    `ogquery.ld.format.judge_partner_request`: it refuses a store that holds no Partner Rows and
    a
    threshold below the store's own t_partner within `near_bp`, naming the store and both numbers,
    before any frame is read. Each present ALID's
    proxies are its Partner Rows row — one frame read, both sides, every distance — filtered to
    r̂² ≥ r2 and d ≤ W here, because the edges are the query's, not the reader's (partner-rows
    §8.3). A row asked for twice is answered twice, and the reader filters on the positions it
    keeps, so the only string read is the ALIDs of the proxies kept.
    """
    limits, window = limits_of(reader), Window(kb, window_bp)
    early = None if r2 is None else window_before_lookup(limits, r2=r2, window=window)
    found = reader.rows_of(alids)
    absent = tuple(alid for alid, row in zip(alids, found, strict=True) if row < 0)
    present = [alid for alid, row in zip(alids, found, strict=True) if row >= 0]
    queries = found[found >= 0]
    chrom, query_position = reader.loci_of(queries)
    # Judged, and published, by every chromosome the request names, its Absent keys' too; in a
    # masked Store first, so a request a masked chromosome refuses is refused naming that
    # chromosome's t_far, as a Store of it alone names it, though the Store's own would refuse it.
    named = [*chrom.tolist(), *absent_chromosomes(reader, absent)]
    if r2 is None:
        thresholds, window_bp = own_r2_by_chromosome(limits, named, window=window)
        names, inverse = np.unique(chrom, return_inverse=True)
        distinct_r2 = np.array([thresholds[str(c)] for c in names], dtype=np.float64)
        query_r2 = distinct_r2[inverse]
    else:
        judge_chromosomes(limits, named, r2=r2, window=window)
        window_bp = window_of(limits, r2=r2, window=window) if early is None else early
        thresholds = r2_by_chromosome(limits, named, r2)
        query_r2 = None

    owner, partner, r = _partner_rows(reader, queries, chrom)
    if query_r2 is None:
        assert r2 is not None
        minimum: float | npt.NDArray[np.float64] = r2
    else:
        minimum = query_r2[owner]
    keep = (r * r >= minimum) & (partner != queries[owner])
    owner, partner, r = owner[keep], partner[keep], r[keep]
    distance = np.abs(reader.loci_of(partner)[1] - query_position[owner])
    keep = distance <= window_bp
    owner, partner, r, distance = owner[keep], partner[keep], r[keep], distance[keep]
    proxy = reader.alids_of(partner)

    # Rows go by query (request order), r² descending, distance ascending, then proxy ALID.
    order = np.lexsort((proxy, distance, -(r * r), owner))
    owner, proxy, r, distance = owner[order], proxy[order], r[order], distance[order]
    # A present ALID is the stored one, compared in full by `rows_of`, so it is the query.
    query = np.array([present[i] for i in owner.tolist()], dtype=np.str_)
    return Proxies(
        query=query,
        proxy=proxy,
        r=r,
        r2=r * r,
        distance=distance,
        absent=absent,
        r2_min=r2,
        window_bp=window_bp,
        t_far=published_t_far(reader, named),
        r2_by_chromosome=thresholds,
    )


def _partner_rows(
    reader: Reader, queries: npt.NDArray[np.int64], chrom: npt.NDArray[np.str_]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Every query's whole Partner Rows row, as (its query's index, its Variant Set row, its r).

    One bulk read a chromosome, which coalesces only the frames that are physically adjacent
    (partner-rows §9.2), and each entry's code dequantised at the store's own scale (§4). A query
    asked twice has its row read once and answered twice: the entries repeat with their own
    query's index, as request order requires.
    """
    owner: list[npt.NDArray[np.int64]] = []
    partner: list[npt.NDArray[np.int64]] = []
    codes: list[Codes] = []
    for name in np.unique(chrom):
        members = np.flatnonzero(chrom == name)
        start = reader.chromosome_range(str(name))[0]
        indptr, at, row_codes = reader.partner_rows(str(name), local_rows(queries[members], start))
        owner.append(owners(np.diff(indptr), members))
        partner.append(global_rows(at, start))
        codes.append(row_codes)
    if not codes:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.concatenate(owner),
        np.concatenate(partner),
        reader.encoding.dequantise(np.concatenate(codes)),
    )
