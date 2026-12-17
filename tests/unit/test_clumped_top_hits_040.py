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
from test_r2_pred_read import _plant

import ogquery.associations.record as record
from ogquery.alid_sidecar import write_alid_sidecar
from ogquery.cpra_sidecar import CPRA_SIDECAR_FILENAMES
from ogquery.position_sidecar import write_position_sidecar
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


def _write_clumps(
    path: Path, lead: list[int], codes: list[int], entry: dict[str, Any], *, kb: int = 10_000,
) -> None:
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
        "kb": kb,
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


def _write_dense_pair(
    path: Path,
    *,
    lead_offset: int = 0,
    member_code: int = -408,
    entry: dict[str, Any] | None = None,
    kb: int = 10_000,
) -> None:
    _assign_ancestry(path, "a")
    if entry is None:
        entry = _fixture_entry()
    codes = [member_code, member_code]
    codes[lead_offset] = entry["r_scale"]
    _write_clumps(path, [lead_offset] * 2 + [-1] * 10, codes + [-32768] * 10, entry, kb=kb)


@pytest.mark.parametrize(("lead_offset", "scores"), [
    (0, [8.0, -9.0]),
    (1, [8.0, -8.0]),
], ids=["weaker-lead", "later-tied-lead"])
def test_stored_member_requires_a_stronger_or_earlier_tied_lead(
    copy_built_0_4: Callable[[str], Path], lead_offset: int, scores: list[float],
) -> None:
    path = copy_built_0_4("dense_observed")
    _write_dense_pair(path, lead_offset=lead_offset)
    root = zarr.open_group(path / "data.zarr", mode="r+")
    root["top_hits/p_5e_08/z"][:2] = np.array(scores, dtype=np.float32)
    with open_release(path).query() as query:
        assert query.top_hits(analysis_id="a").z[:2].tolist() == scores
        with pytest.raises(MalformedClumps, match="weaker than its member"):
            query.top_hits(analysis_id="a", clump=True)


@pytest.mark.parametrize("kb", [10_000, 8_000])
@pytest.mark.parametrize("apart", [-1, 0], ids=["inside", "boundary"])
def test_stored_member_is_judged_against_the_stored_window(
    copy_built_0_4: Callable[[str], Path], kb: int, apart: int,
) -> None:
    """A member is within its lead's window when less than the stored kb x 1,000 bp from it."""
    path = copy_built_0_4("dense_observed")
    _write_dense_pair(path, kb=kb)
    count = len(np.load(path / "variant_position.npy"))
    positions = np.arange(1, count + 1)
    positions[100:] += kb * 1_000 + apart - 100
    keys = [f"1:{position}:G:A" for position in positions]
    write_alid_sidecar(path, keys, filenames=CPRA_SIDECAR_FILENAMES)
    write_position_sidecar(path, ["1"] * count, positions, chromosome_key=None)
    with open_release(path).query() as query:
        far = f"1:{kb * 1_000 + apart + 1}:G:A"
        assert set(query.variants(["1:1:G:A", far])) == {0, 100}
        if apart == 0:
            with pytest.raises(MalformedClumps, match=f"{kb:,} kb window"):
                query.top_hits(analysis_id="a", clump=True)
        else:
            result = query.top_hits(analysis_id="a", clump=True)
            assert result.clump_status[:2].tolist() == ["lead", "member"]
            assert {item.kb for item in result.ld_store if item is not None} == {kb}


@pytest.mark.parametrize("code", [255, 256, 257], ids=["below", "equal", "above"])
def test_stored_genotype_member_r_uses_the_strict_decoded_threshold(
    copy_built_0_4: Callable[[str], Path], code: int,
) -> None:
    path = copy_built_0_4("dense_observed")
    entry = {
        **_fixture_entry(), "kind": "genotype_store", "format_version": "0.2.0", "r_scale": 512,
    }
    _write_dense_pair(path, member_code=-code, entry=entry)
    with open_release(path).query() as query:
        if code <= 256:
            with pytest.raises(MalformedClumps, match="r².*r2"):
                query.top_hits(analysis_id="a", clump=True)
        else:
            result = query.top_hits(analysis_id="a", clump=True)
            assert result.clump_status[:2].tolist() == ["lead", "member"]
            assert result.r[1] == -257 / 512


@pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
@pytest.mark.parametrize(
    ("layout", "kept"), [("dense_completed", 4), ("ragged_completed", 60)],
    ids=["dense", "ragged"],
)
def test_a_clumped_limit_judges_sample_sizes_only_of_the_rows_it_returns(
    copy_built_0_4: Callable[[str], Path], layout: str, kept: int,
) -> None:
    """`effective_n` comes from the rows a clumped answer returns, after its `limit`: an
    imputed row of an Analysis with no `sample_size` is refused only when it is returned."""
    path = copy_built_0_4(layout)
    _, analysis = _plant(path, layout)
    _assign_ancestry(path, "a")
    table = path / "analyses.tsv"
    lines = table.read_text(encoding="utf-8").split("\n")
    header = lines[0].lstrip("#").split("\t")
    # The column its reference N is read from: the Ragged fixture keeps per-variant N and
    # records `completion_reference_n` (`format_0_4`); the others were completed at
    # `sample_size`.
    reference = (
        "completion_reference_n" if "completion_reference_n" in header else "sample_size"
    )
    cells = lines[1 + analysis].split("\t")
    cells[header.index(reference)] = ""
    lines[1 + analysis] = "\t".join(cells)
    table.write_text("\n".join(lines), encoding="utf-8")
    tier = zarr.open_group(path / "data.zarr", mode="r")["top_hits/p_5e_08"]
    imputed = np.asarray(tier["r2_pred"][:]) != 255
    assert imputed.sum() == 1
    _write_clumps(
        path, np.where(imputed, -2, -1).tolist(), [-32768] * len(imputed), _fixture_entry(),
        kb=8_000,
    )
    with open_release(path).query() as query:
        found = query.top_hits(clump=True, limit=kept)
        # The imputed row of the Analysis with no sample_size is outside the clumps kept.
        assert found.associations.count == kept
        assert set(found.associations.analysis_index.tolist()) == {0}
        assert found.associations["effective_n"] is not None
        # Asked for in full, it is among the rows returned, and refused by name.
        with pytest.raises(record.MissingSampleSize, match=f"{analysis} \\(b, {reference} ''\\)"):
            query.top_hits(clump=True)
