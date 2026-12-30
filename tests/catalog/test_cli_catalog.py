"""The catalogue verbs, `stores`, `catalog` and `analyses`, `info`'s catalogue row, and naming a
store by its ID or by `--ancestry`, through `ogquery.cli.main` (ADR 0005, decisions 3-5, 10-12, 27
and 28, and the amendment; opengwas/ogquery#52).

Each verb's header is pinned as a literal, against the test catalogue with and without the
registry's tables; each refusal exits 3 with one stderr line.
"""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import pytest
from catalog_fixture import LD_TEST_STORE, RELEASES

import ogquery.cli
from ogquery.cli import main
from ogquery.cli.common import add_format, add_store, example
from ogquery.render import ANSWERED, REFUSED, USAGE_ERROR

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

STORES_HEADER = (
    "id\tkind\tlabel\tstatus\tancestry\tlayout\tn\tcompletion_state\thas_hm3\thas_rho\t"
    "location\treason"
)
ANALYSES_HEADER = (
    "id\tstore_id\tanalysis_id\tanalysis_label\ttrait_ontology_id\ttrait_ontology_label\t"
    "ancestry\tsample_size\tn_cases\tn_controls\tstored_effect_scale\tconsortium\tfirst_author\t"
    "publication_pmid\teffect_unit\teffect_type\teffect_exposure\teffect_exposure_unit\t"
    "effect_derivation"
)
CATALOG_FIELDS = [
    "version", "built_at", "registry_commit", "builder_version", "path", "n_stores",
    "n_analyses", "n_ld_resources", "counts",
]  # fmt: skip


def _run(capsys: pytest.CaptureFixture[str], *argv: str, status: int = ANSWERED) -> list[str]:
    assert main(list(argv)) == status
    out = capsys.readouterr()
    assert out.err == ""
    return out.out.splitlines()


def _refused(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert main(list(argv)) == REFUSED
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.count("\n") == 1, out.err
    return out.err


def test_stores_prints_every_servable_resource(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    lines = _run(capsys, "stores", "--root", str(root), "--kind", "gwas")
    assert lines == [
        STORES_HEADER,
        f"OGS-90001\tgwas\tranges-dense\tvalidated\tEUR\tdense\t1\tobserved_only\tfalse\tNA\t"
        f"{root}/OGS-90001/store.opengwasdb\tRelease Status is validated, Access Posture is public",
        f"OGS-90002\tgwas\tcompleted-hybrid\tvalidated\tAFR,META\thybrid\t2\treference_completed\t"
        f"true\ttrue\t{root}/OGS-90002/store.opengwasdb\t"
        "Release Status is validated, Access Posture is public",
        f"OGS-90003\tgwas\tobserved-ragged\tsuperseded\tEUR\tragged\t2\tobserved_only\tfalse\t"
        f"false\t{root}/OGS-90003/store.opengwasdb\tRelease Status is superseded or withdrawn",
    ]
    lines = _run(capsys, "stores", "--root", str(root), "--kind", "ld_store", "--ancestry", "EUR")
    assert lines == [
        STORES_HEADER,
        f"OGL-90001\tld_store\ttest-EUR\tserved\tEUR\tpairwise r (Near Band, Far Pairs)\t100\t"
        f"NA\tNA\tNA\t{LD_TEST_STORE}\tNA",
        "OGL-90008\tld_store\ttest-EUR (Partner Rows)\treference\tEUR\tpairwise r\t100\tNA\tNA\t"
        "NA\t/stores/ld/test-EUR-partner.store\tNA",
    ]


def test_stores_all_adds_excluded_and_retired_with_the_reason(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    lines = _run(capsys, "stores", "--root", str(root), "--all", "--kind", "gwas")
    assert lines[-1] == (
        f"OGS-90004\tgwas\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t"
        f"{root}/OGS-90004/store.opengwasdb\tTrial Store Release"
    )
    assert _run(capsys, "stores", "--root", str(root), "--status", "retired") == [STORES_HEADER]
    assert _run(capsys, "stores", "--root", str(root), "--all", "--status", "retired") == [
        STORES_HEADER,
        "OGL-90002\tld_store\ttest-AFR\tretired\tAFR\tpairwise r (Near Band, Far Pairs)\t90\tNA\t"
        "NA\tNA\t/stores/ld/test-AFR.store\tRetired 2026-11-30: superseded by a Genotype Store",
    ]
    assert len(_run(capsys, "stores", "--root", str(root), "--all")) == 1 + 4 + 9


def test_stores_without_the_registry_prints_its_columns_as_na(
    capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    lines = _run(capsys, "stores", "--root", str(bare_root))
    assert lines[0] == STORES_HEADER
    assert lines[1] == (
        f"OGS-90001\tgwas\tNA\tNA\tEUR\tdense\t1\tobserved_only\tfalse\tNA\t"
        f"{bare_root}/OGS-90001/store.opengwasdb\tNA"
    )
    assert len(lines) == 4


def test_stores_reads_the_root_from_the_environment(
    capsys: pytest.CaptureFixture[str], root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OGQUERY_ROOT", str(root))
    assert len(_run(capsys, "stores", "--kind", "gwas")) == 4


def test_stores_as_json_lines(capsys: pytest.CaptureFixture[str], root: Path) -> None:
    lines = _run(capsys, "stores", "--root", str(root), "--kind", "ld_panel", "--format", "json")
    assert [json.loads(line) for line in lines] == [{
        "id": "OGL-90009", "kind": "ld_panel", "label": "test-panel-EUR", "status": "available",
        "ancestry": "EUR", "layout": "per-block eigendecomposition", "n": 50,
        "completion_state": None, "has_hm3": None, "has_rho": None,
        "location": "/reference/ld/EUR", "reason": None,
    }]  # fmt: skip


@pytest.mark.parametrize("where", ["root", "bare_root"])
def test_catalog_prints_its_version_counts_and_path(
    capsys: pytest.CaptureFixture[str], where: str, request: pytest.FixtureRequest
) -> None:
    root = request.getfixturevalue(where)
    lines = _run(capsys, "catalog", "--root", str(root))
    fields = dict(line.split("\t", 1) for line in lines)
    assert list(fields) == CATALOG_FIELDS
    assert fields["version"] == "fixture0000000001"
    assert fields["path"] == f"{root}/catalog/current/catalog.sqlite"
    assert fields["registry_commit"] == (
        "590b89a93802e1e9faebde113126ba33395026a0" if where == "root" else "NA"
    )
    assert _run(capsys, "catalog", "--root", str(root), "--path") == [
        f"path\t{root}/catalog/current/catalog.sqlite"
    ]


@pytest.mark.parametrize("where", ["root", "bare_root"])
def test_analyses_searches_the_catalogue(
    capsys: pytest.CaptureFixture[str], where: str, request: pytest.FixtureRequest
) -> None:
    root = request.getfixturevalue(where)
    lines = _run(capsys, "analyses", "BMI", "--root", str(root), "-s", "OGS-90001")
    assert lines == [
        ANALYSES_HEADER,
        "OGS-90001:bmi_irn\tOGS-90001\tbmi_irn\tBody mass index (BMI)\tEFO_0004340\t"
        "body mass index\tEUR\t450000\tNA\tNA\tsd\tUKB\tSmith\t12345"
        "\tNA\tNA\tNA\tNA\tNA",
    ]
    lines = _run(capsys, "analyses", "--root", str(root), "--ancestry", "META")
    assert [line.split("\t")[0] for line in lines] == ["id", "OGS-90002:trait_b"]
    lines = _run(capsys, "analyses", "--root", str(root), "--trait", "height")
    assert [line.split("\t")[0] for line in lines] == ["id", "OGS-90002:trait_b"]
    assert _run(capsys, "analyses", "nothing-matches", "--root", str(root)) == [ANALYSES_HEADER]


def test_analyses_of_a_store_s_path_lists_its_analyses_tsv(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = _run(capsys, "analyses", "-s", str(RELEASES / "hybrid_completed"))
    assert lines == [
        ANALYSES_HEADER,
        "hyb:trait_a\thyb\ttrait_a\tTrait A\tNA\tNA\tNA\t1000\tNA\tNA\tsd\tNA\tNA\tNA"
        "\tNA\tNA\tNA\tNA\tNA",
        "hyb:trait_b\thyb\ttrait_b\tTrait B\tNA\tNA\tNA\t1000\tNA\tNA\tsd\tNA\tNA\tNA"
        "\tNA\tNA\tNA\tNA\tNA",
    ]


def test_analyses_of_a_path_refuses_a_search_before_printing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["analyses", "BMI", "-s", str(RELEASES / "dense_ranges")]) == USAGE_ERROR
    out = capsys.readouterr()
    assert "search a catalogue" in out.err
    assert out.out == "", "no header before the error"


def test_info_by_id_adds_the_catalogue_s_row(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    by_path = _run(capsys, "info", "-s", str(RELEASES / "dense_ranges"))
    by_id = _run(capsys, "info", "--root", str(root), "-s", "OGS-90001")
    assert by_id[:-1] == by_path
    field, row = by_id[-1].split("\t", 1)
    assert field == "catalog"
    catalogue = json.loads(row)
    assert catalogue["label"] == "ranges-dense"
    assert catalogue["decision"] == "listed"
    assert catalogue["status"] == "validated"
    assert catalogue["notes"] == "a note\nover two lines"


def test_info_by_the_path_of_a_catalogue_store_adds_its_row(
    capsys: pytest.CaptureFixture[str], root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_id = _run(capsys, "info", "--root", str(root), "-s", "OGS-90001")
    path = str(root / "OGS-90001" / "store.opengwasdb")
    assert _run(capsys, "info", "--root", str(root), "-s", path) == by_id
    monkeypatch.setenv("OGQUERY_ROOT", str(root))
    assert _run(capsys, "info", "-s", path) == by_id


def test_info_by_a_path_no_catalogue_store_is_at_adds_no_row(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    by_path = _run(capsys, "info", "-s", str(RELEASES / "dense_ranges"))
    assert _run(capsys, "info", "--root", str(root), "-s", str(RELEASES / "dense_ranges")) == (
        by_path
    )
    assert by_path[-1].split("\t")[0] != "catalog"


def test_info_of_an_ld_store_by_id(capsys: pytest.CaptureFixture[str], root: Path) -> None:
    by_path = _run(capsys, "info", "-s", str(LD_TEST_STORE))
    by_id = _run(capsys, "info", "--root", str(root), "-s", "OGL-90001")
    assert by_id[:-1] == by_path
    assert json.loads(by_id[-1].split("\t", 1)[1])["ld_id"] == "OGL-90001"


def test_an_unknown_id_is_refused(capsys: pytest.CaptureFixture[str], root: Path) -> None:
    err = _refused(capsys, "info", "--root", str(root), "-s", "OGS-99999")
    assert "OGS-99999" in err
    assert "ogquery stores --all" in err
    assert "OGS-99999" in _refused(capsys, "analyses", "--root", str(root), "-s", "OGS-99999")


@pytest.mark.parametrize("store_id", ["OGS-99999", "OGL-90001"])
def test_an_id_a_catalogue_without_the_registry_does_not_hold_is_refused(
    capsys: pytest.CaptureFixture[str], bare_root: Path, store_id: str
) -> None:
    assert store_id in _refused(capsys, "info", "--root", str(bare_root), "-s", store_id)


def test_an_id_with_no_root_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused(capsys, "info", "-s", "OGS-00009")
    assert "OGS-00009" in err
    assert "--root" in err
    assert "OGQUERY_ROOT" in err


@pytest.mark.parametrize("verb", ["stores", "catalog", "analyses"])
def test_a_catalogue_verb_with_no_root_is_refused(
    capsys: pytest.CaptureFixture[str], verb: str
) -> None:
    err = _refused(capsys, verb)
    assert "--root" in err
    assert "OGQUERY_ROOT" in err


def test_a_root_with_no_catalogue_is_refused(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert "no catalogue at" in _refused(capsys, "stores", "--root", str(tmp_path))


def test_the_unknown_analysis_refusal_names_the_fix(capsys: pytest.CaptureFixture[str]) -> None:
    # `info` names no Analysis: the refusal is raised the way any verb's lookup raises it.
    from ogquery.analyses import UnknownAnalysisError

    def run(arguments: argparse.Namespace) -> int:
        raise UnknownAnalysisError("nope")

    err = _with_verb(capsys, run, "probe", "-s", str(RELEASES / "dense_ranges"))
    assert "'nope'" in err
    assert "ogquery analyses -s STORE" in err


# --ancestry: no LD verb takes it until opengwas/ogquery#49's verbs call `add_store(ancestry=True)`,
# so a probe verb does, as they will.


def _probe_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser("probe", epilog=example("ogquery probe --ancestry EUR"))
    add_store(parser, ancestry=True)
    add_format(parser)
    return parser


def _with_verb(
    capsys: pytest.CaptureFixture[str], run: object, *argv: str, status: int = REFUSED
) -> str:
    probe = types.SimpleNamespace(add_parser=_probe_parser, run=run)
    verbs = ogquery.cli.VERBS
    ogquery.cli.VERBS = (*verbs, probe)  # type: ignore[assignment]
    try:
        assert main(list(argv)) == status
    finally:
        ogquery.cli.VERBS = verbs
    out = capsys.readouterr()
    return out.err if status != ANSWERED else out.out


def _print_store(arguments: argparse.Namespace) -> int:
    print(arguments.store, arguments.store_id)
    return ANSWERED


@pytest.mark.parametrize(
    ("ancestry", "named"),
    [
        ("EUR", [str(LD_TEST_STORE), "OGL-90001"]),
        ("SAS", ["/stores/ld/test-SAS-1.store", "OGL-90006"]),
    ],
)
def test_ancestry_names_the_catalogue_s_ld_store(
    capsys: pytest.CaptureFixture[str], root: Path, ancestry: str, named: list[str]
) -> None:
    out = _with_verb(
        capsys, _print_store, "probe", "--root", str(root), "--ancestry", ancestry,
        status=ANSWERED,
    )  # fmt: skip
    assert out.split() == named


def test_a_store_named_by_path_has_no_id(capsys: pytest.CaptureFixture[str]) -> None:
    out = _with_verb(capsys, _print_store, "probe", "-s", "some/path", status=ANSWERED)
    assert out.split() == ["some/path", "None"]


@pytest.mark.parametrize("ancestry", ["AMR", "EAS"])
def test_an_ambiguous_or_unserved_ancestry_is_refused(
    capsys: pytest.CaptureFixture[str], root: Path, ancestry: str
) -> None:
    err = _with_verb(capsys, _print_store, "probe", "--root", str(root), "--ancestry", ancestry)
    assert ancestry in err
    assert "-s" in err
    assert err.count("\n") == 1


def test_no_store_and_no_ancestry_is_refused(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    err = _with_verb(capsys, _print_store, "probe", "--root", str(root))
    assert "--ancestry" in err
    assert "-s" in err


def test_ancestry_with_no_root_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    err = _with_verb(capsys, _print_store, "probe", "--ancestry", "EUR")
    assert "OGQUERY_ROOT" in err


def test_ancestry_beside_a_store_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    err = _with_verb(
        capsys, _print_store, "probe", "--root", str(root), "--ancestry", "EUR", "-s", "x",
        status=USAGE_ERROR,
    )  # fmt: skip
    assert "--ancestry" in err


@pytest.mark.parametrize("ancestry", [(), ("--ancestry", "EUR")])
def test_without_the_registry_a_missing_or_unservable_ancestry_is_refused(
    capsys: pytest.CaptureFixture[str], bare_root: Path, ancestry: tuple[str, ...]
) -> None:
    err = _with_verb(capsys, _print_store, "probe", "--root", str(bare_root), *ancestry)
    assert "-s" in err
    assert err.count("\n") == 1


def test_clump_with_ancestry_opens_the_catalogue_s_ld_store(
    capsys: pytest.CaptureFixture[str],
    root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`clump --ancestry EUR` opens OGL-90001, the one served EUR LD Store, and answers what
    `clump -s` on that store's path answers."""
    import ogquery.cli.clump
    import ogquery.ld

    with ogquery.ld.open(str(LD_TEST_STORE)) as store:
        keys = store.variants_in("22", 1, 3_000_000_000).alid.tolist()[:30]
    hits = tmp_path / "hits.tsv"
    hits.write_text(
        "alid\tp\n" + "".join(f"{key}\t{10.0 ** -(40 - i)}\n" for i, key in enumerate(keys)),
        encoding="utf-8",
    )
    opened: list[str] = []
    open_ld = ogquery.cli.clump.open_ld

    def recording(location: str) -> ogquery.ld.LDStore:
        opened.append(location)
        return open_ld(location)

    monkeypatch.setattr(ogquery.cli.clump, "open_ld", recording)
    assert main(["clump", "--root", str(root), "--ancestry", "EUR", str(hits)]) == ANSWERED
    by_ancestry = capsys.readouterr()
    assert main(["clump", "-s", str(LD_TEST_STORE), str(hits)]) == ANSWERED
    by_path = capsys.readouterr()
    assert opened == [str(LD_TEST_STORE), str(LD_TEST_STORE)]
    assert by_ancestry.out == by_path.out
    assert by_ancestry.err == by_path.err
    assert len(by_ancestry.out.splitlines()) == 31
