"""A whole top-hit tier's finishing, fast and the same (opengwas/opengwasdb#599 round 2).

A 5e-4 answer of OGS-00011 is 110 M rows. Ordering it, and placing its Overflow rows in
the sequence for their N, were the costs: `np.lexsort` of two keys, and a scan of the whole
request once per Analysis. These pin that the faster forms answer exactly as the old ones.
"""

from __future__ import annotations

import numpy as np
import pytest
from contract_reader import BUNDLES, open_query

from ogquery import banded
from ogquery.sorting import lexical_order

HYBRID = BUNDLES["0.4.0"] / "releases" / "hybrid_completed"


@pytest.mark.parametrize("seed", range(6))
def test_the_lexical_order_is_lexsort_s(seed: int) -> None:
    """Ties kept in their order, sorted runs, negatives, one row and none: `lexsort`'s
    permutation each time, so a record ordered by it is the record `lexsort` gives."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 3000))
    primary = rng.integers(-3, 9, n).astype(np.int32)
    secondary = rng.integers(-50, 50, n).astype(np.int32)
    if seed % 2:  # two sorted runs, as a Dense part and an Overflow part join
        half = n // 2
        first = np.lexsort((secondary[:half], primary[:half]))
        primary[:half], secondary[:half] = primary[:half][first], secondary[:half][first]
    want = np.lexsort((secondary, primary))
    got = lexical_order(primary, secondary)
    assert got.dtype == want.dtype and np.array_equal(got, want)


def test_the_lexical_order_of_keys_too_wide_for_one_is_lexsort_s() -> None:
    primary = np.array([2**40, -(2**40), 0, 2**40], dtype=np.int64)
    secondary = np.array([2**40, 5, -(2**40), -1], dtype=np.int64)
    assert np.array_equal(lexical_order(primary, secondary), np.lexsort((secondary, primary)))


def test_an_ordered_record_is_lexsort_s() -> None:
    with open_query(HYBRID) as q:
        found = q.top_hits(threshold=5e-4)
        shuffled = found.take(np.random.default_rng(1).permutation(found.count))
        ordered = shuffled.in_genomic_order()
        want = shuffled.take(np.lexsort((shuffled.variant_index, shuffled.analysis_index)))
        assert found.count > 10
        for name in ("variant_index", "analysis_index", "z", "se", "eaf", "status", "n"):
            got, wanted = getattr(ordered, name), getattr(want, name)
            assert np.array_equal(got, wanted, equal_nan=True), name


def _old_pair_positions(csr, variant_index, analysis_index):  # type: ignore[no-untyped-def]
    """The placement as it was: each Analysis's segment read whole and searched."""
    offsets = csr._offsets[:]
    slots, found = [], []
    for ai in np.unique(analysis_index):
        a = int(ai)
        if a < 0 or a + 1 >= len(offsets):
            continue
        start, end = int(offsets[a]), int(offsets[a + 1])
        if start == end:
            continue
        slot = np.where(analysis_index == ai)[0]
        segment = np.asarray(csr._variant_index[start:end])
        pos = np.searchsorted(segment, variant_index[slot])
        hit = np.zeros(len(slot), dtype=bool)
        inside = pos < len(segment)
        hit[inside] = segment[pos[inside]] == variant_index[slot][inside]
        slots.append(slot[hit])
        found.append(pos[hit].astype(np.int64) + start)
    if not slots:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(slots), np.concatenate(found)


@pytest.mark.parametrize("workers", [1, 2], ids=["in-process", "forked"])
def test_many_pairs_are_placed_as_each_analysis_s_segment_places_them(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """Placed by Analysis group -- on forked workers, a large request -- the slots and
    positions are the old placement's, in its order: held pairs, absent ones, repeats,
    an Analysis holding no row and one past the index, the request unsorted."""
    monkeypatch.setattr(banded, "BANDED_CELLS", 8)
    monkeypatch.setattr(banded, "DEFAULT_WORKERS", workers)
    with open_query(HYBRID) as q:
        csr = q._csr
        offsets = csr._offsets[:]
        every = np.asarray(csr._variant_index[:])
        owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        rng = np.random.default_rng(599)
        pick = rng.integers(0, len(every), 400)
        vi = np.concatenate([every[pick], rng.integers(0, int(every.max()) + 2, 200)])
        ai = np.concatenate([owner[pick], rng.integers(0, len(offsets) + 1, 200)])
        order = rng.permutation(len(vi))
        vi, ai = vi[order].astype(np.int64), ai[order].astype(np.int64)
        want = _old_pair_positions(csr, vi, ai)
        got = csr.pair_positions(vi, ai, expect_spaces=csr.spaces)
        assert len(want[0]) > 300
        for g, w in zip(got, want, strict=True):
            assert g.dtype == w.dtype and np.array_equal(g, w)
