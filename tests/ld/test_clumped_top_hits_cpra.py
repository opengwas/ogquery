"""Stored and on-demand CPRA Clumps across Store Release layouts (#419)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from contract_reader import RELEASES
from format_0_4 import copy_as_0_4, cpras
from test_clumped_top_hit_query import remove_stored_clumps
from test_clumped_top_hits_040 import _assign_ancestry, _fixture_entry, _write_clumps
from test_cpra_store import cpra_store

from ogquery import ld
from ogquery.alid_sidecar import write_alid_sidecar
from ogquery.clumped_top_hits import TopHitClumpOptions
from ogquery.cpra_sidecar import CPRA_SIDECAR_FILENAMES
from ogquery.format import CpraNormalFormMismatch
from ogquery.ld.format.identity import cpra_entry
from ogquery.position_sidecar import write_position_sidecar
from ogquery.release import open_release

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


def _plant_pair(path: Path, lead_variant: int, lead_row: int) -> None:
    """Use the Test Panel's known pair as a lower-index member and higher-index lead."""
    count = len(cpras(path))
    positions = [
        26_000_772 + index if index < lead_variant else 26_027_634 + index - lead_variant
        for index in range(count)
    ]
    keys = [f"21:{position}:A:T" for position in positions]
    keys[0] = "21:26000772:A:C"
    keys[lead_variant] = "21:26027634:G:C"
    write_alid_sidecar(path, keys, filenames=CPRA_SIDECAR_FILENAMES)
    write_position_sidecar(path, ["21"] * count, positions, chromosome_key=None)
    root = zarr.open_group(path / "data.zarr", mode="r+")
    root["top_hits/p_5e_08/z"][lead_row] = -11.0


@pytest.fixture(scope="module")
def shared_cpra_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The CPRA LD Store, built once per module. **Read only.**"""
    return cpra_store(tmp_path_factory.mktemp("cpra") / "cpra-ld")


@pytest.mark.parametrize(
    ("layout", "analysis_id", "variants", "lead_slot"),
    [
        ("dense", "a", [0, 100, 200, 300, 400, 500], 1),
        ("ragged", "a", list(range(0, 600, 10)), 1),
        ("hybrid", "trait_a", [0, 50, 100, 150, 200, 250, 300, 350], 4),
    ],
    ids=["dense", "ragged", "hybrid"],
)
@pytest.mark.parametrize("kb", [10_000, 8_000])
def test_cpra_ld_answers_stored_and_computed_clumps_row_for_row(
    tmp_path: Path, shared_cpra_store: Path, layout: str, analysis_id: str, variants: list[int],
    lead_slot: int, kb: int,
) -> None:
    """Stored Clumps, written at either window opengwasdb has used (opengwas/opengwasdb#566),
    and the same configuration computed on the fly once they are gone, row for row."""
    path = copy_as_0_4(RELEASES / f"{layout}_observed", tmp_path)
    _assign_ancestry(path, analysis_id)
    hybrid = layout == "hybrid"
    lead_variant = variants[lead_slot]
    _plant_pair(path, lead_variant, 0 if hybrid else lead_slot)
    ld_path = shared_cpra_store
    with ld.open(ld_path) as panel:
        record = panel.provenance
        canonical = json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        )
        entry = {
            **_fixture_entry(),
            "name": record["panel"]["id"],
            "samples_sha256": record["panel"]["samples_sha256"],
            "provenance_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "location": str(ld_path),
            "n": record["panel"]["n"],
            "k": record["adjustment"]["k"],
            "t_partner": record["t_partner"],
            "t_far": panel.t_far,
            "r2": panel.t_far,
        }
        # The fixture CPRA LD Store holds these codes as ALT-signed values.
        assert panel.has(["21:26000772:A:C", "21:26027634:G:C"]).tolist() == [True, True]
        n_hits = len(variants)
        lead = [-1] * n_hits
        lead[0] = lead[lead_slot] = lead_slot
        codes = [-32768] * n_hits
        codes[0], codes[lead_slot] = -408, 511
        if hybrid:
            # A member in the Dense Component refers to an Overflow lead.
            _write_clumps(
                path / "dense", lead[:lead_slot] + [-1] * lead_slot,
                codes[:lead_slot] + [-32768] * lead_slot, entry, kb=kb,
            )
            _write_clumps(path, lead[lead_slot:], codes[lead_slot:], entry, kb=kb)
        else:
            _write_clumps(path, lead + [-1] * n_hits, codes + [-32768] * n_hits, entry, kb=kb)
        with open_release(path).query() as query:
            named = query.variants(["21:26000772:A:C", "21:26027634:G:C"])
            assert set(named) == {0, lead_variant}
            assert query.top_hits(analysis_id=analysis_id).variant_index.tolist() == variants
            stored = query.top_hits(
                analysis_id=analysis_id, clump=True,
                clump_options=TopHitClumpOptions(ld_store=panel),
            )

        remove_stored_clumps(path, hybrid=hybrid)

        with open_release(path).query() as query:
            computed = query.top_hits(
                analysis_id=analysis_id, clump=True,
                clump_options=TopHitClumpOptions(ld_stores={"EUR": panel}, kb=kb),
            )

    assert stored.associations.variant_index.tolist() == variants
    assert stored.lead_variant_index[[0, lead_slot]].tolist() == [lead_variant, lead_variant]
    assert stored.clump_status[[0, lead_slot]].tolist() == ["member", "lead"]
    assert np.count_nonzero(stored.clump_status == "absent") == n_hits - 2
    np.testing.assert_array_equal(stored.r[[0, lead_slot]], [-408 / 511, 1])
    assert np.count_nonzero(np.isnan(stored.r)) == n_hits - 2
    np.testing.assert_array_equal(computed.lead_variant_index, stored.lead_variant_index)
    np.testing.assert_array_equal(computed.clump_status, stored.clump_status)
    np.testing.assert_array_equal(computed.r, stored.r)
    assert computed.ld_store == stored.ld_store
    assert {item.kb for item in stored.ld_store if item is not None} == {kb}
    assert stored.source.tolist() == ["stored"] * n_hits
    assert computed.source.tolist() == ["computed"] * n_hits


def test_cpra_clumping_requires_same_reference_sequence(tmp_path: Path) -> None:
    path = copy_as_0_4(RELEASES / "hybrid_observed", tmp_path)
    ld_path = cpra_store(tmp_path / "cpra-ld", form=cpra_entry("0" * 64))
    release = open_release(path)
    with release.query() as query, ld.open(ld_path) as panel:
        with pytest.raises(CpraNormalFormMismatch) as native:
            panel.clump([], [], r2=panel.t_far, kb=10_000, release=release)
        with pytest.raises(CpraNormalFormMismatch) as refused:
            query.top_hits(
                analysis_id="trait_a", clump=True, clump_options=TopHitClumpOptions(ld_store=panel),
            )
    assert str(refused.value) == str(native.value)
