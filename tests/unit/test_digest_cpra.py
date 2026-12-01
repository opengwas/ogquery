"""The digest harness reads a 0.4.0 release by its names (issue opengwas/ogquery#19, part 2).

A 0.4.0 row is keyed `cpra` and names its source `source_cpra`; a 0.3 row keeps `alid` and
`source_alid`, and its answers are as they were (the contract parity tests hold that to the
bundle's bytes; the 0.3 cases here hold that the harness adds no column to a 0.3 table).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from contract_reader import RELEASES
from format_0_4 import cpras

from ogquery import digests

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

LAYOUTS = ["dense_observed", "ragged_observed", "hybrid_observed"]


@pytest.fixture(params=LAYOUTS)
def new(request: pytest.FixtureRequest, built_0_4: Any) -> Path:
    return Path(built_0_4(request.param))


def test_a_reference_of_a_0_4_release_is_keyed_by_cpra(new):
    with digests.open_query(new) as q:
        reference = digests.reference_of(q)
    held = cpras(new)
    assert set(reference.variants) == set(held)
    assert reference.variants[held[3]] == 3
    assert set(reference.probed) <= set(held) and reference.probed
    assert all(i in held or i.startswith("rs") for i in reference.identifiers)
    assert [i for i in reference.identifiers if i in held], "it asks some variants by CPRA"
    assert [i for i in reference.identifiers if i.startswith("rs")], "and some by rsid"


def test_a_0_4_release_is_answered_and_digested(new):
    answers = digests.release_digests(new)
    assert answers["alid_probes"], "the probes are asked of a CPRA release too"
    assert answers["variant_reads"]


def test_a_0_4_projection_puts_the_source_cpra_apart_as_a_name(built_0_4):
    """One layout: the projection's naming does not depend on it, and each smoke test above
    already digests every layout (this probe is the costly one)."""
    new = Path(built_0_4("ragged_observed"))
    with digests.open_query(new) as q:
        reference = digests.reference_of(q)
    arrays = digests.projected_arrays(new, reference)
    names = arrays["names"]["tables/variants_table"]
    assert sorted(names) == ["rsid", "source_cpra"]
    columns = arrays["tables"]["variants_table"]
    assert "source_cpra" not in columns and "source_alid" not in columns
    assert "cpra" in columns and "alid" not in columns


def test_a_0_3_projection_names_are_unchanged():
    path = RELEASES / "dense_observed"
    with digests.open_query(path) as q:
        reference = digests.reference_of(q)
    arrays = digests.projected_arrays(path, reference)
    assert sorted(arrays["names"]["tables/variants_table"]) == ["rsid", "source_alid"]
    assert "alid" in arrays["tables"]["variants_table"]
