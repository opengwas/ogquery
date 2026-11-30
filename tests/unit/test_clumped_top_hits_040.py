"""Clumped Top-Hit Queries in a 0.4.0 Store Release (#419)."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from ogquery.release import open_release
from ogquery.top_hits import MalformedClumps


def _assign_ancestry(path: Path, analysis_id: str = "trait_a") -> None:
    table = path / "analyses.tsv"
    with table.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        analyses = list(reader)
        assert reader.fieldnames is not None
        columns = reader.fieldnames
    assert len(analyses) == 2 and analyses[0]["analysis_id"] == analysis_id
    for row in analyses:
        row["assigned_ancestry"] = "EUR"
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(analyses)


def _write_clumps(path: Path, lead: list[int], codes: list[int], entry: dict[str, Any]) -> None:
    tier = zarr.open_group(path / "data.zarr", mode="r+")["top_hits/p_5e_08"]
    assert isinstance(tier, zarr.Group)
    assert tier["z"].shape[0] == len(lead) == len(codes)
    default = tier.create_group("clumps/default")
    default.create_array("lead", data=np.array(lead, dtype=np.int32))
    default.create_array("r", data=np.array(codes, dtype=np.int16))
    default.attrs["clumps"] = {
        "configuration": "default",
        "threshold": 5e-8,
        "tier_rows": len(lead),
        "score": "abs(z)",
        "ties": "store_variant_index",
        "kb": 10_000,
        "join": "r2_gt_distance_lt",
        "markers": {"absent": -1, "imputed": -2, "ambiguous": -3, "not_clumped": -4},
        "ld_stores": {"EUR": entry},
        "not_clumped": {"no_assigned_ancestry": 0, "no_ld_store": {}},
        "opengwasdb": "fixture",
        "created_at": "2026-11-30T00:00:00Z",
    }
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"
    manifest["clumps"] = {"tier": "p_5e_08", "configuration": "default"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _fixture_entry() -> dict[str, Any]:
    return {
        "name": "cpra-test",
        "kind": "ld_store",
        "format_version": "0.3.0",
        "samples_sha256": None,
        "provenance_sha256": "a" * 64,
        "location": "not-needed-for-the-stored-query",
        "reference_assembly": "GRCh38",
        "n": 20,
        "k": 0,
        "t_far": 0.25,
        "t_partner": 0.25,
        "near_bp": 3_000_000,
        "far_bp": 10_000_000,
        "r_scale": 511,
        "r2": 0.25,
        "analyses": 2,
        "rows_clumped": 12,
        "rows_absent": 10,
        "rows_ambiguous": 0,
        "indel_rows_by_sorted_spelling": 0,
    }


@pytest.mark.parametrize(
    "overflow_digest", ["a" * 64, "b" * 64], ids=["same-digest", "different-digest"],
)
def test_stored_hybrid_clumps_use_the_recorded_ld_identity(
    copy_built_0_4: Callable[[str], Path], overflow_digest: str,
) -> None:
    path = copy_built_0_4("hybrid_observed")
    _assign_ancestry(path)
    entry = _fixture_entry()
    _write_clumps(
        path / "dense", [0, -1, -1, -1, -1, -1, -1, -1], [511, *[-32768] * 7], entry,
    )
    overflow_entry = {
        **entry, "location": "another-location", "provenance_sha256": overflow_digest,
        "reference_assembly": "hg38",
    }
    _write_clumps(path, [0, -1, -1, -1], [-408, *[-32768] * 3], overflow_entry)
    with open_release(path).query() as query:
        whole = query.top_hits(analysis_id="trait_a")
        assert whole.variant_index.tolist() == [0, 50, 100, 150, 200, 250, 300, 350]
        assert whole.cpra_normal_form is not None and whole.cpra_normal_form.signed_for == "alt"

        if overflow_digest != entry["provenance_sha256"]:
            with pytest.raises(MalformedClumps, match="configurations disagree across components"):
                query.top_hits(analysis_id="trait_a", clump=True)
            return
        result = query.top_hits(analysis_id="trait_a", clump=True, limit=1)

    # The second row comes from the Overflow and refers to the Dense Component's lead.
    assert result.associations.variant_index.tolist() == [0, 200]
    assert result.associations.variant_space == whole.variant_space
    assert result.associations.cpra_normal_form == whole.cpra_normal_form
    assert result.lead_variant_index.tolist() == [0, 0]
    np.testing.assert_array_equal(result.r, [1.0, -408 / 511])
    assert result.clump_status.tolist() == ["lead", "member"]
    assert result.source.tolist() == ["stored", "stored"]
    assert all(item is not None and item.provenance_sha256 == "a" * 64 for item in result.ld_store)


@pytest.mark.parametrize(("field", "value"), [
    ("r2", 0.125),
    ("r2", "0.25"),
    ("reference_assembly", "GRCh37"),
    ("reference_assembly", None),
])
def test_stored_clumps_refuse_invalid_ld_configuration(
    copy_built_0_4: Callable[[str], Path], field: str, value: object,
) -> None:
    path = copy_built_0_4("dense_observed")
    _assign_ancestry(path, "a")
    entry = {**_fixture_entry(), field: value}
    _write_clumps(
        path, [0, *[-1] * 11], [511, *[-32768] * 11], entry,
    )
    with open_release(path).query() as query:
        hits = query.top_hits(analysis_id="a")
        assert hits.variant_index.tolist() == [0, 100, 200, 300, 400, 500]
        with pytest.raises(MalformedClumps, match=field):
            query.top_hits(analysis_id="a", clump=True)
