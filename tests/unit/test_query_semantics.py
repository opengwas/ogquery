"""What a top-hit or PheWAS query means, decided once, here (#59).

ogdb-api and opengwasr's Local Source each held a copy of these rules (ogdb-api
`top_hits.py` and `ordering.py`, opengwasr `R/local-request.R`): which stored tier a
threshold reads, the cut at `z_critical`, ranking by strength within an Analysis, the
PheWAS threshold and genome order. These tests hold ogquery's one copy to them.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from contract_reader import RELEASES, open_query, release_names
from format_0_2 import _alids
from format_0_4 import as_0_4, cpra_of
from scipy import stats

from ogquery.ordering import genome_key, strength
from ogquery.top_hits import (
    TOP_HIT_THRESHOLDS,
    UnstoredThresholdError,
    index_tier,
    selects_clumps_tier,
)

#: Thresholds no Top-Hit Index stores, at or below its loosest tier: each reads the tightest
#: tier at or above it and is cut there. 1e-10 and 1e-12 fall among the `*_ranges` hits (p from
#: 1e-19 to 2e-9), so the cut drops rows its tier holds.
UNSTORED = (1e-4, 1e-6, 4.6e-8, 1e-10, 1e-12)


@pytest.mark.parametrize(
    ("threshold", "tier"),
    [
        (5e-8, 5e-8),  # a stored tier reads itself
        (4.6e-8, 5e-8),  # tighter than any tier: the tightest, then cut
        (1e-12, 5e-8),
        (5.4e-8, 5e-6),  # between tiers: the next looser one, never the rounded key's
        (1e-7, 5e-6),
        (5e-6, 5e-6),
        (5e-4, 5e-4),
    ],
)
def test_a_threshold_reads_the_tightest_stored_tier_at_or_above_it(threshold, tier):
    assert index_tier(threshold, TOP_HIT_THRESHOLDS) == tier


def test_a_threshold_looser_than_every_stored_tier_has_none():
    assert index_tier(1e-3, TOP_HIT_THRESHOLDS) is None
    assert index_tier(5e-8, ()) is None


def test_the_tier_is_chosen_from_the_thresholds_named_in_any_order():
    assert index_tier(1e-6, (5e-4, 5e-8, 5e-6)) == 5e-6



def test_the_clumps_tier_is_read_at_any_threshold_it_is_the_tier_for():
    assert selects_clumps_tier(5e-8)
    assert selects_clumps_tier(4.6e-8)
    assert not selects_clumps_tier(5.4e-8)  # reads the 5e-6 tier

def test_strength_is_abs_z_and_a_missing_z_is_weaker_than_any():
    found = strength(np.array([-6.0, 2.5, np.nan, 0.0, -np.inf], dtype=np.float32))
    assert found.dtype == np.float64
    assert found.tolist() == [6.0, 2.5, -1.0, 0.0, math.inf]
    assert found[2] < found[3]


def test_strength_of_one_z_is_a_float():
    assert strength(-3.5) == 3.5
    assert strength(float("nan")) == -1.0
    assert isinstance(strength(2.0), float)


#: `dense_ranges`'s rows 1-3 share 1:5000. Respelt so one is an indel whose REF extends
#: another's, they stand in Variant Table order -- REF, then ALT, bytewise (spec §4.0) -- where
#: a prefix sorts first: C:A, C:T, CA:C.
MULTI_ALLELIC = {1: "1:5000:C:A", 2: "1:5000:C:T", 3: "1:5000:CA:C"}


def _every_variant_resolved(path: Path) -> list[dict[str, object]]:
    """One resolved row per variant of the release, read by `range_phewas` over each chromosome."""
    with open_query(path) as q:
        chromosomes = {str(row["chromosome"]) for row in q.variants_table().values()}
        rows: dict[object, dict[str, object]] = {}
        for chromosome in sorted(chromosomes):
            found = q.range_phewas(chromosome, 1, 500_000_000)
            for index, row in zip(found["variant_index"], q.resolve(found), strict=True):
                rows.setdefault(int(index), {**row, "variant_index": int(index)})
        assert len(rows) == q.variant_count(), "every variant is asked, so the order is whole"
    return list(rows.values())


def _in_genome_order(rows: list[dict[str, object]]) -> list[object]:
    # Reversed first, so a key blind to a tie could not pass by keeping the order it was given.
    return [row["variant_index"] for row in sorted(reversed(rows), key=genome_key)]


def test_genome_order_is_variant_index_order_on_0_4_0_multi_allelic_ties_included(tmp_path):
    keys = [cpra_of(alid) for alid in _alids(RELEASES / "dense_ranges")]
    for row, cpra in MULTI_ALLELIC.items():
        keys[row] = cpra
    path = as_0_4(Path(shutil.copytree(RELEASES / "dense_ranges", tmp_path / "r")), keys=keys)
    rows = _every_variant_resolved(path)
    assert {str(row["cpra"]) for row in rows} >= set(MULTI_ALLELIC.values())
    assert _in_genome_order(rows) == sorted(row["variant_index"] for row in rows)


def test_genome_order_is_variant_index_order_on_0_3_0():
    rows = _every_variant_resolved(RELEASES / "dense_ranges")
    assert sum(row["position"] == 5000 for row in rows) == 3
    assert _in_genome_order(rows) == sorted(row["variant_index"] for row in rows)


def test_genome_order_puts_chromosomes_in_their_canonical_order():
    rows = [
        {"chromosome": c, "position": 1, "cpra": f"{c}:1:A:G", "ref": "A", "alt": "G"}
        for c in ("MT", "X", "10", "2", "Y", "1")
    ]
    assert [r["chromosome"] for r in sorted(rows, key=genome_key)] == [
        "1", "2", "10", "X", "Y", "MT",
    ]


def test_a_row_without_a_variant_key_has_no_place_in_genome_order():
    with pytest.raises(ValueError, match="cpra"):
        genome_key({"chromosome": "1", "position": 5})
    with pytest.raises(KeyError, match="position"):
        genome_key({"chromosome": "1", "cpra": "1:5:A:G", "ref": "A", "alt": "G"})


def _scanned(q, observed_only: bool) -> list[tuple[float, int, int]]:
    """(two-sided p, analysis_index, variant_index) of every association, read by reading each
    Analysis whole -- no Top-Hit Index -- with p from scipy, in genomic order."""
    found = []
    for index, analysis in sorted(q.analyses_table().items()):
        rows = q.analysis(analysis["analysis_id"], observed_only=observed_only)
        p = 2 * stats.norm.sf(np.abs(np.asarray(rows["z"], dtype=np.float64)))
        found += [(pv, index, int(v)) for v, pv in zip(rows["variant_index"], p, strict=True)]
    return sorted(found, key=lambda hit: hit[1:])


def _at_or_below(scanned, threshold: float) -> list[tuple[int, int]]:
    return [(a, v) for p, a, v in scanned if p <= threshold]


def _pairs(found) -> list[tuple[int, int]]:
    return list(zip(found["analysis_index"].tolist(), found["variant_index"].tolist(), strict=True))


@pytest.mark.parametrize("name", release_names())
@pytest.mark.parametrize("observed_only", [False, True])
def test_top_hits_at_any_threshold_a_tier_covers_are_the_associations_at_or_below_it(
    name, observed_only
):
    with open_query(RELEASES / name) as q:
        scanned = _scanned(q, observed_only)
        for threshold in (*TOP_HIT_THRESHOLDS, *UNSTORED):
            found = q.top_hits(threshold=threshold, observed_only=observed_only)
            assert _pairs(found) == _at_or_below(scanned, threshold), threshold


def test_the_cut_drops_rows_the_tier_read_holds():
    """So the threshold test above is not passed by thresholds that cut nothing."""
    with open_query(RELEASES / "dense_ranges") as q:
        assert len(q.top_hits(threshold=5e-8)["z"]) == 8
        assert sorted(q.top_hits(threshold=1e-10)["variant_index"].tolist()) == [1, 2, 3, 5, 6, 7]
        assert sorted(q.top_hits(threshold=1e-12)["variant_index"].tolist()) == [2, 3, 7]


@pytest.mark.parametrize("name", [n for n in release_names() if not n.startswith("ragged")])
def test_a_dense_or_hybrid_release_refuses_only_a_threshold_looser_than_every_tier(name):
    with open_query(RELEASES / name) as q:
        with pytest.raises(UnstoredThresholdError) as refused:
            q.top_hits(threshold=1e-3)
    assert refused.value.fields == {"threshold": 1e-3, "stored": [5e-8, 5e-6, 5e-4]}


RANGES = ("dense_ranges", "hybrid_ranges", "ragged_ranges")


@pytest.mark.parametrize("name", RANGES)
def test_by_strength_an_analysis_s_hits_come_strongest_first_ties_in_variant_index_order(name):
    # One Analysis; z by variant_index: -6, 7, 8, -9, -6, 7, 7, -8.
    with open_query(RELEASES / name) as q:
        found = q.top_hits(threshold=5e-8, rank="strength")
        assert found["variant_index"].tolist() == [3, 2, 7, 1, 5, 6, 0, 4]
        assert not found.truncated
        cut = q.top_hits(threshold=1e-10, rank="strength", limit=10)
        assert cut["variant_index"].tolist() == [3, 2, 7, 1, 5, 6]
        assert not cut.truncated


@pytest.mark.parametrize("name", RANGES)
def test_by_strength_a_limit_keeps_the_strongest_and_says_it_left_some_out(name):
    with open_query(RELEASES / name) as q:
        found = q.top_hits(threshold=5e-8, rank="strength", limit=4)
        assert found["variant_index"].tolist() == [3, 2, 7, 1]
        assert found.truncated
        assert not q.top_hits(threshold=5e-8, rank="strength", limit=8).truncated


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("dense_observed", [(0, 0), (0, 100), (1, 0), (1, 100)]),
        ("hybrid_observed", [(0, 0), (0, 50), (1, 0), (1, 50)]),
        ("ragged_observed", [(0, 0), (0, 10), (1, 0), (1, 10)]),
    ],
)
def test_by_strength_the_limit_is_each_analysis_s(name, kept):
    # Two Analyses, every hit |z| = 8: each keeps its first two, in Variant Index order.
    with open_query(RELEASES / name) as q:
        found = q.top_hits(threshold=5e-8, rank="strength", limit=2)
        assert _pairs(found) == kept
        assert found.truncated


@pytest.mark.parametrize("name", ["dense_observed", "hybrid_observed", "ragged_observed"])
def test_named_analyses_are_ranked_and_limited_together(name):
    with open_query(RELEASES / name) as q:
        ids = [a["analysis_id"] for a in q.analyses_table().values()]
        for rank, count in (("genome", 1), ("strength", 2)):
            every = q.top_hits(rank=rank, limit=1)
            named = q.top_hits(analysis_ids=ids[::-1], rank=rank, limit=1)
            assert _pairs(named) == _pairs(every)
            assert named.count == count
            assert named.truncated


@pytest.mark.parametrize("name", ["dense_observed", "hybrid_observed", "ragged_observed"])
def test_in_genome_order_the_limit_is_the_answer_s_and_truncation_is_reported(name):
    with open_query(RELEASES / name) as q:
        every = q.top_hits(threshold=5e-8)
        assert not every.truncated
        first = q.top_hits(threshold=5e-8, limit=3)
        assert _pairs(first) == _pairs(every)[:3]
        assert first.truncated
        assert not q.top_hits(threshold=5e-8, limit=len(every["z"])).truncated


def test_a_rank_top_hits_does_not_know_is_refused():
    with open_query(RELEASES / "dense_ranges") as q:
        with pytest.raises(ValueError, match="rank"):
            q.top_hits(threshold=5e-8, rank="pval")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="rank"):
            q.top_hits(threshold=5e-8, rank="strength", clump=True)


def _identifier(q, variant_index: int) -> str:
    row = q.variants_table()[variant_index]
    return str(row.get("cpra", row.get("alid")))


@pytest.mark.parametrize("name", release_names())
def test_phewas_at_a_threshold_keeps_the_associations_at_or_below_it(name):
    with open_query(RELEASES / name) as q:
        variants = sorted(set(q.top_hits(threshold=5e-8)["variant_index"].tolist()))[:4] + [1]
        for variant in variants:
            identifier = _identifier(q, variant)
            every = q.phewas(identifier)
            p = 2 * stats.norm.sf(np.abs(np.asarray(every["z"], dtype=np.float64)))
            for threshold in (1e-12, 5e-8, 1e-3, 0.5):
                found = q.phewas(identifier, threshold=threshold)
                assert _pairs(found) == [
                    pair for pair, pv in zip(_pairs(every), p, strict=True) if pv <= threshold
                ], (variant, threshold)
            assert _pairs(q.phewas(identifier, threshold=1.0)) == _pairs(every)


@pytest.mark.parametrize("name", RANGES)
def test_phewas_cuts_an_association_weaker_than_the_threshold(name):
    """So the test above is not passed by thresholds that cut nothing: variant 0's one
    association has z = -6, p = 2e-9."""
    with open_query(RELEASES / name) as q:
        identifier = _identifier(q, 0)
        assert _pairs(q.phewas(identifier, threshold=5e-8)) == [(0, 0)]
        assert _pairs(q.phewas(identifier, threshold=1e-10)) == []


@pytest.mark.parametrize("name", RANGES)
def test_phewas_filters_several_variants_in_request_order(name):
    with open_query(RELEASES / name) as q:
        variants = [_identifier(q, i) for i in (3, 0, 2)]
        assert _pairs(q.phewas(variants, threshold=1e-10)) == [(0, 3), (0, 2)]


def test_phewas_at_threshold_one_keeps_a_missing_association_and_any_lower_drops_it():
    with open_query(RELEASES / "ragged_completed") as q:
        missing = next(
            int(v)
            for analysis in q.analyses_table().values()
            for v, s in zip(*(lambda r: (r["variant_index"], r["association_status"]))(
                q.analysis(analysis["analysis_id"])), strict=True)
            if s == "missing"
        )
        identifier = _identifier(q, missing)
        assert "missing" in q.phewas(identifier, threshold=1.0)["association_status"].tolist()
        assert "missing" not in q.phewas(identifier, threshold=0.99)["association_status"].tolist()


@pytest.mark.parametrize("threshold", [0.0, -1e-3, 1.5, float("nan")])
def test_a_phewas_threshold_outside_zero_to_one_is_refused(threshold):
    with open_query(RELEASES / "dense_ranges") as q:
        with pytest.raises(ValueError, match="threshold"):
            q.phewas(_identifier(q, 0), threshold=threshold)
