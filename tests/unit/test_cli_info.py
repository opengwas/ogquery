"""`ogquery info -s STORE` on a GWAS Store: what its manifest and the library say it holds, its
kind detected (ADR 0005, decisions 1-3, 5 and 16; opengwas/ogquery#48).

Each layout's contract-bundle release is asked in every format, against literals read from the
bundle once (`tests/contract/releases/`): the tiers its `data.zarr` holds, its Indexed Variant
Subsets, whether it holds a Rho Matrix, and the tier whose Clumps it declares.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from contract_reader import RELEASES
from test_clumped_top_hit_query import _clumped_release

from ogquery.cli import main
from ogquery.top_hits import CLUMPS_KB

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

SORTED_FORM = (
    '{"alleles": "snv_sorted_indel_reference_first", "signed_for": "a1", "indels": "as_spelt", '
    '"sequence": null}'
)
#: Each layout's release, and what `info` must print of it as TSV.
EXPECTED = {
    "dense_completed": [
        "kind\tgwas", "store_id\ts", "release_id\tcomp", "format_version\t0.3.0",
        "primary_layout\tdense", "association_coverage\tgwas",
        "completion_state\treference_completed", "reference_assembly\tGRCh38",
        "created_at\t2026-11-24T00:00:00+00:00", f"cpra_normal_form\t{SORTED_FORM}",
        "top_hit_tiers\t5e-08 5e-06 0.0005", "clumps\tNA", "indexed_variant_subsets\tcontract",
        "rho\ttrue",
    ],
    "hybrid_completed": [
        "kind\tgwas", "store_id\thyb", "release_id\tv1-completed", "format_version\t0.3.0",
        "primary_layout\thybrid", "association_coverage\tgwas",
        "completion_state\treference_completed", "reference_assembly\tGRCh38",
        "created_at\t2026-11-24T00:00:00+00:00", f"cpra_normal_form\t{SORTED_FORM}",
        "top_hit_tiers\t5e-08 5e-06 0.0005", "clumps\tNA", "indexed_variant_subsets\tcontract",
        "rho\ttrue",
    ],
    "ragged_observed": [
        "kind\tgwas", "store_id\tresidual-rag", "release_id\tobs", "format_version\t0.3.0",
        "primary_layout\tragged", "association_coverage\tcis",
        "completion_state\tobserved_only", "reference_assembly\tGRCh38",
        "created_at\t2026-11-24T00:00:00+00:00", f"cpra_normal_form\t{SORTED_FORM}",
        "top_hit_tiers\t5e-08 5e-06 0.0005", "clumps\tNA", "indexed_variant_subsets\t",
        "rho\tfalse",
    ],
}  # fmt: skip


def _info(capsys: pytest.CaptureFixture[str], *argv: str) -> list[str]:
    assert main(["info", *argv]) == 0
    out = capsys.readouterr()
    assert out.err == ""
    return out.out.splitlines()


@pytest.mark.parametrize("release", sorted(EXPECTED))
def test_info_prints_a_gwas_store_s_tiers_subsets_rho_and_clumps_as_tsv(
    capsys: pytest.CaptureFixture[str], release: str
) -> None:
    assert _info(capsys, "-s", str(RELEASES / release)) == EXPECTED[release]
    assert _info(capsys, "--store", str(RELEASES / release), "--format", "tsv") == (
        EXPECTED[release]
    )


@pytest.mark.parametrize("release", sorted(EXPECTED))
def test_info_as_a_table_aligns_the_same_fields(
    capsys: pytest.CaptureFixture[str], release: str
) -> None:
    lines = _info(capsys, "-s", str(RELEASES / release), "--format", "table")
    assert lines[0] == "kind                     gwas"  # aligned to indexed_variant_subsets
    assert [line.split(None, 1) for line in lines] == [
        line.split("\t", 1) if line.split("\t", 1)[1] else [line.split("\t", 1)[0]]
        for line in EXPECTED[release]
    ]


@pytest.mark.parametrize("release", sorted(EXPECTED))
def test_info_as_json_is_one_object(capsys: pytest.CaptureFixture[str], release: str) -> None:
    (line,) = _info(capsys, "-s", str(RELEASES / release), "--format", "json")
    found = json.loads(line)
    assert found["kind"] == "gwas"
    assert found["top_hit_tiers"] == [5e-08, 5e-06, 0.0005]
    assert found["clumps"] is None
    assert found["indexed_variant_subsets"] == (["contract"] if "completed" in release else [])
    assert found["rho"] is (release != "ragged_observed")
    assert found["cpra_normal_form"] == json.loads(SORTED_FORM)


def test_a_dense_release_with_no_rho_matrix_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    lines = _info(capsys, "-s", str(RELEASES / "dense_ranges"))
    assert "rho\tfalse" in lines and "indexed_variant_subsets\t" in lines


def test_info_names_the_tier_whose_clumps_a_release_declares(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fixture = _clumped_release(tmp_path, "dense", CLUMPS_KB)
    assert "clumps\t5e-08" in _info(capsys, "-s", str(fixture.path))
