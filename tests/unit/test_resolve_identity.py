"""`resolve(..., include_variant_info=True)` is the public identity of each Top Hit
(opengwas/ogquery#39).

The convention is stated by the key column's name: `alid` (with `effect_allele`,
`other_allele`) at 0.3.0, `cpra` (with `ref`, `alt`) at 0.4.0. Expected keys are read from
the release's own sidecars, not through `resolve_rows`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from contract_reader import RELEASES
from format_0_2 import _alids
from format_0_4 import cpras
from test_cpra_read import LAYOUTS

from ogquery.release import open_release

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

def _found_and_rows(release: Path) -> tuple[Any, list[dict[str, object]]]:
    """The release's Top Hits, and those hits resolved with variant info."""
    with open_release(release).query() as q:
        found = q.top_hits(threshold=5e-8)
        assert found.count > 0, "the fixture has top hits"
        return found, list(q.resolve(found, include_variant_info=True))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_030_top_hits_resolve_to_alid_keys(layout):
    release = RELEASES / layout
    found, rows = _found_and_rows(release)
    keys = _alids(release)
    assert [r["alid"] for r in rows] == [keys[i] for i in found.variant_index.tolist()]
    for row in rows:
        assert {"alid", "effect_allele", "other_allele"} <= set(row)
        assert "cpra" not in row


@pytest.mark.parametrize("layout", LAYOUTS)
def test_040_top_hits_resolve_to_cpra_keys(layout, built_0_4):
    release = built_0_4(layout)
    found, rows = _found_and_rows(release)
    keys = cpras(release)
    assert [r["cpra"] for r in rows] == [keys[i] for i in found.variant_index.tolist()]
    for row in rows:
        assert {"cpra", "ref", "alt"} <= set(row)
        assert "alid" not in row and "effect_allele" not in row


@pytest.mark.parametrize("layout", ["dense_observed", "ragged_observed", "hybrid_observed"])
def test_a_variant_index_outside_the_space_is_refused(layout):
    release = open_release(RELEASES / layout)
    with release.query() as q:
        found, _ = _found_and_rows(RELEASES / layout)
        n = q.variant_count()
        outside = replace(found, variant_index=found.variant_index + n)
        with pytest.raises(ValueError, match="no variant row at index"):
            list(q.resolve(outside))
