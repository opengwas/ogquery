"""`resolve(..., include_variant_info=True)` is the public identity of each Top Hit (#39).

The convention is stated by the key column's name: `alid` (with `effect_allele`,
`other_allele`) at 0.3.0, `cpra` (with `ref`, `alt`) at 0.4.0. Expected keys are read from
the release's own sidecars, not through `resolve_rows`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from contract_reader import RELEASES
from format_0_4 import cpras

from ogquery.alid_sidecar import AlidSidecar
from ogquery.npy_sidecar import release_maps
from ogquery.release import open_release

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

LAYOUTS = [
    "dense_observed",
    "dense_completed",
    "ragged_observed",
    "ragged_completed",
    "hybrid_observed",
    "hybrid_completed",
]


def _keys(release: Path) -> list[str]:
    sidecar = AlidSidecar.open(release)
    assert sidecar is not None
    out = [str(a) for a in sidecar.alids(np.arange(sidecar.n_rows)).tolist()]
    release_maps(sidecar)
    return out


def _top_hits(release: Path) -> Any:
    with open_release(release).query() as q:
        found = q.top_hits(threshold=5e-8)
        assert found.count > 0, "the fixture has top hits"
        rows = list(q.resolve(found, include_variant_info=True))
        return found, rows


@pytest.mark.parametrize("layout", LAYOUTS)
def test_030_top_hits_resolve_to_alid_keys(layout):
    release = RELEASES / layout
    found, rows = _top_hits(release)
    keys = _keys(release)
    assert [r["alid"] for r in rows] == [keys[i] for i in found.variant_index.tolist()]
    for row in rows:
        assert {"alid", "effect_allele", "other_allele"} <= set(row)
        assert "cpra" not in row


@pytest.mark.parametrize("layout", LAYOUTS)
def test_040_top_hits_resolve_to_cpra_keys(layout, built_0_4):
    release = built_0_4(layout)
    found, rows = _top_hits(release)
    keys = cpras(release)
    assert [r["cpra"] for r in rows] == [keys[i] for i in found.variant_index.tolist()]
    for row in rows:
        assert {"cpra", "ref", "alt"} <= set(row)
        assert "alid" not in row and "effect_allele" not in row


@pytest.mark.parametrize("layout", ["dense_observed", "ragged_observed", "hybrid_observed"])
def test_a_variant_index_outside_the_space_is_refused(layout):
    release = open_release(RELEASES / layout)
    with release.query() as q:
        found = q.top_hits(threshold=5e-8)
        assert found.count > 0
        n = q._variant_axis.n_variants
        outside = replace(found, variant_index=found.variant_index + n)
        with pytest.raises(ValueError, match="no variant row at index"):
            list(q.resolve(outside))
