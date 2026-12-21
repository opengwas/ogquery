"""A Refusal carries the recorded limit a request crossed (ogquery#61)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import support
from test_genotype_masks import Y_POSITIONS, masked  # noqa: F401 -- fixture, used by name

import ogquery.ld


@pytest.fixture(scope="module")
def store() -> Iterator[Any]:
    with ogquery.ld.open(support.TEST_STORE) as opened:
        yield opened


@pytest.mark.parametrize("query", ["clump", "proxies"])
def test_threshold_below_t_far_carries_the_limit(store: Any, query: str) -> None:
    names = support.alids(support.passing_rows()[:1])
    with pytest.raises(ogquery.ld.Refusal) as refused:
        if query == "clump":
            store.clump(names, [1.0], r2=0.01, kb=5000)
        else:
            store.proxies(names, r2=0.01, kb=5000)

    error = refused.value
    assert error.reason is ogquery.ld.RefusalReason.THRESHOLD_BELOW_T_FAR
    assert error.limit == "t_far"
    assert error.limit_value == store.provenance["t_far"]
    assert error.requested == 0.01
    assert error.chromosome is None


@pytest.mark.parametrize("query", ["clump", "proxies"])
def test_threshold_below_t_partner_carries_the_limit(store: Any, query: str) -> None:
    names = support.alids(support.passing_rows()[:1])
    with pytest.raises(ogquery.ld.Refusal) as refused:
        if query == "clump":
            store.clump(names, [1.0], r2=0.001, kb=3000)
        else:
            store.proxies(names, r2=0.001, kb=3000)

    error = refused.value
    assert error.reason is ogquery.ld.RefusalReason.THRESHOLD_BELOW_T_PARTNER
    assert error.limit == "t_partner"
    assert error.limit_value == store.provenance["t_partner"]
    assert error.requested == 0.001
    assert error.chromosome is None


@pytest.mark.parametrize("query", ["clump", "proxies"])
def test_window_over_far_carries_the_limit(store: Any, query: str) -> None:
    names = support.alids(support.passing_rows()[:1])
    with pytest.raises(ogquery.ld.Refusal) as refused:
        if query == "clump":
            store.clump(names, [1.0], r2=0.8, kb=10001)
        else:
            store.proxies(names, r2=0.8, kb=10001)

    error = refused.value
    assert error.reason is ogquery.ld.RefusalReason.WINDOW_OVER_FAR
    assert error.limit == "far_bp"
    assert error.limit_value == store.provenance["far_bp"]
    assert error.requested == 10_001_000
    assert error.chromosome is None


def test_region_over_far_carries_the_limit(store: Any) -> None:
    with pytest.raises(ogquery.ld.Refusal) as refused:
        store.region("22", 30_000_000, 5_000_001)

    error = refused.value
    assert error.reason is ogquery.ld.RefusalReason.REGION_OVER_FAR
    assert error.limit == "far_bp"
    assert error.limit_value == store.provenance["far_bp"]
    assert error.requested == 10_000_002
    assert error.chromosome is None


@pytest.mark.genotype
@pytest.mark.parametrize("query", ["clump", "proxies"])
def test_masked_chromosome_refusal_carries_its_own_limit(
    masked: Any, query: str  # noqa: F811 -- imported fixture
) -> None:
    names = [f"Y:{position}:A:C" for position in Y_POSITIONS]
    with pytest.raises(ogquery.ld.Refusal) as refused:
        if query == "clump":
            masked.clump(names, np.ones(len(names)), r2=0.05, kb=5000)
        else:
            masked.proxies(names, r2=0.05, kb=5000)

    error = refused.value
    assert error.reason is ogquery.ld.RefusalReason.THRESHOLD_BELOW_T_FAR
    assert error.limit == "t_far"
    assert error.limit_value == masked.provenance["chromosomes"]["Y"]["t_far"] == 0.2
    assert error.requested == 0.05
    assert error.chromosome == "Y"


@pytest.mark.genotype
@pytest.mark.parametrize("query", ["clump", "proxies"])
@pytest.mark.parametrize(
    ("r2", "kb", "limit"),
    [(0.8, 10001, "far_bp"), (0.001, 1000, "t_partner")],
)
def test_masked_store_limit_refusal_has_no_chromosome(
    masked: Any, query: str, r2: float, kb: int, limit: str  # noqa: F811 -- imported fixture
) -> None:
    names = [f"Y:{position}:A:C" for position in Y_POSITIONS]
    with pytest.raises(ogquery.ld.Refusal) as refused:
        if query == "clump":
            masked.clump(names, np.ones(len(names)), r2=r2, kb=kb)
        else:
            masked.proxies(names, r2=r2, kb=kb)

    assert refused.value.limit == limit
    assert refused.value.chromosome is None


@pytest.mark.genotype
def test_masked_invalid_refusal_carries_no_chromosome(masked: Any) -> None:  # noqa: F811
    names = [f"Y:{position}:A:C" for position in Y_POSITIONS]
    with pytest.raises(ogquery.ld.Refusal) as refused:
        masked.proxies(names, r2=1.5, kb=5000)

    error = refused.value
    assert error.reason is ogquery.ld.RefusalReason.INVALID
    assert error.limit is None
    assert error.limit_value is None
    assert error.requested is None
    assert error.chromosome is None


def test_invalid_refusals_carry_no_limit(store: Any) -> None:
    with pytest.raises(ogquery.ld.Refusal) as refused:
        store.proxies(support.alids(support.passing_rows()[:1]), r2=1.5, kb=1000)

    for error in (
        refused.value,
        ogquery.ld.Refusal(ogquery.ld.RefusalReason.INVALID, "invalid request"),
    ):
        assert error.reason is ogquery.ld.RefusalReason.INVALID
        assert error.limit is None
        assert error.limit_value is None
        assert error.requested is None
        assert error.chromosome is None
