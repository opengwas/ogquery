"""`phewas` over several variants and `analysis` over several Analyses: each answer is the
concatenation of the single-item answers, in the order asked, on every layout
(ADR 0005, decision 2; opengwas/ogquery#51)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ogquery.release import open_release

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

LAYOUTS = [
    "dense_observed", "dense_completed", "ragged_observed", "ragged_completed",
    "hybrid_observed", "hybrid_completed",
]  # fmt: skip


def _same(many: Any, singles: list[Any]) -> None:
    assert many.count == sum(s.count for s in singles) > 0
    assert list(many) == list(singles[0])
    for key in many:
        np.testing.assert_array_equal(
            many[key], np.concatenate([s[key] for s in singles]), err_msg=key
        )
    assert many.misses == tuple(m for s in singles for m in s.misses)
    assert many.aliases == tuple(a for s in singles for a in s.aliases)


@pytest.fixture(params=LAYOUTS)
def query(request: pytest.FixtureRequest, built_0_4: Callable[[str], Path]) -> Any:
    with open_release(built_0_4(request.param)).query() as q:
        yield q


def test_phewas_over_several_variants_is_the_singles_joined(query: Any) -> None:
    cpras = [row["cpra"] for row in query.variants_table().values()][:3]
    chromosome, position, ref, alt = cpras[1].split(":")
    swapped = f"{chromosome}:{position}:{alt}:{ref}"
    asked = [cpras[2], swapped, cpras[0], cpras[1]]
    many = query.phewas(asked)
    _same(many, [query.phewas(x) for x in asked])
    assert [m.identifier for m in many.misses] == [swapped]
    assert query.phewas(asked, observed_only=True).count <= many.count


def test_analysis_over_several_analyses_is_the_singles_joined(query: Any) -> None:
    ids = [row["analysis_id"] for row in query.analyses_table().values()]
    asked = [ids[-1], ids[0]]
    _same(query.analysis(asked), [query.analysis(x) for x in asked])
