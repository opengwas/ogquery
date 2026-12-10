"""`top_hits` at any threshold up to the highest stored tier, over several Analyses, and its
clumped answer from stored Clumps at a stricter threshold (opengwas/ogquery#50; ADR 0005,
decisions 21-23 and the amendment).

The fixture is #419's: one Analysis (`assigned`) whose six hits have |z| 20 (imputed), 8
(MEMBER), 11 (LEAD), 7 (ABSENT) and 9, 10 (the two spellings of one indel), stored Clumps at
5e-8 and tiers 5e-8, 5e-6 and 5e-4 in each layout.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm
from test_clumped_top_hit_query import (  # noqa: F401 -- the fixtures, used by name
    ABSENT,
    ALIDS,
    ANALYSIS,
    LEAD,
    MEMBER,
    NO_ANCESTRY,
    ClumpedFixture,
    Prepared,
    Z,
    layout_release,
    prepared,
)

from ogquery import ld
from ogquery.clumped_top_hits import ClumpUnavailable, TopHitClumpOptions
from ogquery.release import open_release
from ogquery.top_hits import CLUMPS_KB, UnstoredThresholdError

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


def test_a_threshold_below_a_stored_tier_filters_it(layout_release: ClumpedFixture) -> None:  # noqa: F811
    with open_release(layout_release.path).query() as query:
        hits = query.top_hits(analysis_id=ANALYSIS, threshold=1e-13)
        z = list(hits.z)
    assert sorted(z) == sorted(v for v in Z if abs(v) >= 7.4)  # ABSENT's 7 is p 2.6e-12


def test_a_threshold_above_the_highest_tier_is_refused_naming_the_tiers(
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    with open_release(layout_release.path).query() as query:
        if layout_release.layout == "ragged":  # a Ragged Store scans instead (#50)
            assert query.top_hits(analysis_id=ANALYSIS, threshold=1e-3).count >= 0
            return
        with pytest.raises(UnstoredThresholdError, match="stored: 5e-08, 5e-06, 0.0005"):
            query.top_hits(analysis_id=ANALYSIS, threshold=1e-3)


def _scratch(fixture: ClumpedFixture, threshold: float) -> dict[str, int]:
    """Each clumped hit's `n_in_clump`, from clumping the observed hits at or below `threshold`
    from scratch against the fixture's LD Store, with its stored configuration."""
    passing = [(a, z) for a, z in zip(ALIDS, Z, strict=True) if abs(z) >= 0 and a not in (
        ALIDS[0], *ALIDS[4:])]  # the imputed and ambiguous rows are never clumped
    passing = [(a, z) for a, z in passing if 2 * norm.sf(abs(z)) <= threshold]
    with ld.open(fixture.ld_store) as panel:
        found = panel.clump(
            [a for a, _ in passing], [abs(z) for _, z in passing],
            r2=panel.t_far, kb=fixture.kb,
            p=[2 * norm.sf(abs(z)) for _, z in passing], p1=threshold, p2=threshold,
        )
    counts: dict[str, int] = {}
    for lead in found.lead:
        counts[lead] = counts.get(lead, 0) + 1
    return {alid: counts[lead] for alid, lead in zip(found.alid, found.lead, strict=True)}


@pytest.mark.parametrize("threshold", [1e-13, 1e-17])
def test_stored_clumps_at_a_stricter_threshold_are_clumping_from_scratch(
    layout_release: ClumpedFixture, threshold: float,  # noqa: F811
) -> None:
    expected = _scratch(layout_release, threshold)
    with open_release(layout_release.path).query() as query:
        answer = query.top_hits(analysis_id=ANALYSIS, threshold=threshold, clump=True)
        keys = [row["alid"] for row in query.resolve(answer.associations)]
    counts = answer.n_in_clump
    assert {k: int(c) for k, c, s in zip(keys, counts, answer.clump_status, strict=True)
            if s in ("lead", "member")} == expected
    assert set(answer.source) == {"stored"}
    assert (MEMBER in keys) == (MEMBER in expected) == (threshold > 1e-15)
    assert ABSENT not in keys


def test_n_in_clump_is_zero_where_no_clump_holds_the_row(layout_release: ClumpedFixture) -> None:  # noqa: F811
    with open_release(layout_release.path).query() as query:
        answer = query.top_hits(analysis_id=ANALYSIS, clump=True)
    assert answer.n_in_clump.tolist() == [0, 2, 2, 0, 0, 0]


def test_a_looser_threshold_with_no_clump_options_is_refused(
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    with open_release(layout_release.path).query() as query, pytest.raises(ClumpUnavailable):
        query.top_hits(analysis_id=ANALYSIS, threshold=5e-6, clump=True)


@pytest.fixture(params=["dense", "ragged", "hybrid"])
def both_clumped(prepared: Prepared, request: pytest.FixtureRequest) -> ClumpedFixture:  # noqa: F811
    """Each layout, with both Analyses clumped (the second as EUR)."""
    return prepared(request.param, unassigned_as="EUR")


def test_top_hits_over_several_analyses_is_each_analysis_in_index_order(
    both_clumped: ClumpedFixture,
) -> None:
    with open_release(both_clumped.path).query() as query:
        both = query.top_hits(analysis_ids=[NO_ANCESTRY, ANALYSIS])
        first = query.top_hits(analysis_id=ANALYSIS)
        second = query.top_hits(analysis_id=NO_ANCESTRY)
        clumped = query.top_hits(analysis_ids=[NO_ANCESTRY, ANALYSIS], clump=True)
        clumped_first = query.top_hits(analysis_id=ANALYSIS, clump=True)
    for name in ("analysis_index", "variant_index"):
        np.testing.assert_array_equal(
            getattr(both, name), [*getattr(first, name), *getattr(second, name)]
        )
    assert clumped.associations.count == both.count
    np.testing.assert_array_equal(
        clumped.lead_variant_index[: first.count], clumped_first.lead_variant_index
    )
    assert clumped.n_in_clump[: first.count].tolist() == clumped_first.n_in_clump.tolist()


def test_at_a_threshold_between_tiers_the_clumps_come_from_the_rows_tier(
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    """5.4e-8 rounds to the 5e-8 tier's key, but its rows are the 5e-6 tier's, which holds no
    Clumps: with an LD Store named, they are computed, not read from the 5e-8 tier's."""
    with (
        open_release(layout_release.path).query() as query,
        ld.open(layout_release.ld_store) as panel,
    ):
        answer = query.top_hits(
            analysis_id=ANALYSIS, threshold=5.4e-8, clump=True,
            clump_options=TopHitClumpOptions(ld_store=panel),
        )
        with pytest.raises(ClumpUnavailable):
            query.top_hits(analysis_id=ANALYSIS, threshold=5.4e-8, clump=True)
    assert set(answer.source) == {"computed"}


def test_the_stored_clumps_are_not_read_for_rows_filtered_from_the_clumps_tier(
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    with (
        open_release(layout_release.path).query() as query,
        ld.open(layout_release.ld_store) as panel,
    ):
        answer = query.top_hits(
            analysis_id=ANALYSIS, threshold=1e-13, clump=True,
            clump_options=TopHitClumpOptions(ld_store=panel, r2=0.5),
        )
        hits = query.top_hits(analysis_id=ANALYSIS, threshold=1e-13)
    assert set(answer.source) == {"computed"}  # not a length mismatch against stored Clumps
    np.testing.assert_array_equal(answer.associations.variant_index, hits.variant_index)
    assert {item.r2 for item in answer.ld_store if item is not None} == {0.5}
    assert {item.kb for item in answer.ld_store if item is not None} == {CLUMPS_KB}
