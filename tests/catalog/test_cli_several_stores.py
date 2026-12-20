"""Several GWAS Stores per call: `-s` repeated, every served GWAS Store without it, `store_id` on
every row, Stores that cannot answer skipped or refused, an Analysis found in the Store that
holds it, and progress on a terminal (ADR 0005, decisions 5-7 and the amendment;
opengwas/ogquery#54).

The roots are the test catalogue (`catalog_fixture`): OGS-90001 is `dense_ranges`, OGS-90002
`hybrid_completed` and OGS-90003 `ragged_observed`. `overlapping_root` places `dense_rho` at
OGS-90001 and `hybrid_observed` at OGS-90003, so all three hold `trait_a` and `trait_b` and none
is Ragged, and gives each manifest its OGS ID as its `store_id`, as the Artifact Root's do.
What one Store answers is the single-Store verb's answer, which
`tests/unit/test_cli_gwas_verbs.py` checks against the library.
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest
from catalog_fixture import RELEASES, build

from ogquery.cli import main
from ogquery.render import ANSWERED, NOTHING_FOUND, REFUSED

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

HEADER = (
    "store_id\tanalysis_id\tanalysis_label\trsid\tchromosome\tposition\tcpra\tref\talt\tz\tse\t"
    "beta\tp\tlog10_p\teaf\tn\tn_basis\tr2_pred\teffective_n\tassociation_status"
)
#: Held by OGS-90001 and OGS-90002, not by OGS-90003.
SHARED = "1:1000:A:G"
#: Held by OGS-90003 alone.
RAGGED_ONLY = "1:1000000:A:G"


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _run(
    capsys: pytest.CaptureFixture[str], *argv: str, status: int = ANSWERED
) -> tuple[str, str]:
    assert main(list(argv)) == status
    out = capsys.readouterr()
    return out.out, out.err


def _body(out: str, header: str = HEADER) -> list[str]:
    first, *rows = out.splitlines()
    assert first == header
    return rows


@pytest.fixture(scope="module")
def overlapping_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = build(tmp_path_factory.mktemp("overlapping-root"), registry=False)
    for store_id, release in (("OGS-90001", "dense_rho"), ("OGS-90003", "hybrid_observed")):
        shutil.rmtree(root / store_id / "store.opengwasdb")
        shutil.copytree(RELEASES / release, root / store_id / "store.opengwasdb")
    for store_id in ("OGS-90001", "OGS-90002", "OGS-90003"):
        manifest = root / store_id / "store.opengwasdb" / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps({**data, "store_id": store_id}), encoding="utf-8")
    return root


def test_without_s_every_served_store_answers_in_catalogue_order(
    capsys: pytest.CaptureFixture[str], root: Path, bare_root: Path
) -> None:
    each = [
        _body(_run(capsys, "phewas", "-s", str(bare_root / store_id / "store.opengwasdb"),
                   SHARED, "--format", "tsv", status=status)[0])
        for store_id, status in (("OGS-90001", 0), ("OGS-90002", 0), ("OGS-90003", 1))
    ]  # fmt: skip
    assert each[0] and each[1] and not each[2]
    out, err = _run(capsys, "phewas", SHARED, "--root", str(bare_root), "--format", "tsv")
    rows = _body(out)
    assert rows == each[0] + each[1]
    assert [row.split("\t")[0] for row in rows] == ["s"] * len(each[0]) + ["hyb"] * len(each[1])
    assert err == f"ogquery: miss: identifier={SHARED} reason=absent store_id=residual-rag\n"
    # with the registry, OGS-90004 is excluded (and placed nowhere): it is not asked
    assert _run(capsys, "phewas", SHARED, "--root", str(root), "--format", "tsv") == (out, err)


def test_s_repeated_asks_each_store_named_in_order(
    capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    path = str(bare_root / "OGS-90001" / "store.opengwasdb")
    first, _ = _run(capsys, "phewas", "-s", path, SHARED, "--format", "tsv")
    second, _ = _run(capsys, "phewas", "-s", "OGS-90002", "--root", str(bare_root), SHARED,
                     "--format", "tsv")  # fmt: skip
    out, err = _run(capsys, "phewas", "-s", "OGS-90002", "-s", path, "--root", str(bare_root),
                    SHARED, "--format", "tsv")  # fmt: skip
    assert _body(out) == _body(second) + _body(first)
    assert err == ""


def test_variants_and_analyses_carry_store_id_across_stores(
    capsys: pytest.CaptureFixture[str], root: Path, bare_root: Path
) -> None:
    header = "store_id\tchromosome\tposition\tcpra\tref\talt\trsid"
    each = [
        _body(_run(capsys, "variants", "-s", store_id, "--root", str(bare_root), SHARED,
                   "--format", "tsv")[0], header)
        for store_id in ("OGS-90001", "OGS-90002")
    ]  # fmt: skip
    out, _ = _run(capsys, "variants", SHARED, "--root", str(bare_root), "--format", "tsv",
                  status=ANSWERED)  # fmt: skip
    assert _body(out, header) == each[0] + each[1]
    assert [row.split("\t")[:3] for row in each[0] + each[1]] == [
        ["s", "1", "1000"], ["hyb", "1", "1000"],
    ]  # fmt: skip
    out, _ = _run(capsys, "analyses", "-s", "OGS-90002", "-s", "OGS-90001", "--root", str(root),
                  "--format", "tsv")  # fmt: skip
    assert [line.split("\t")[0] for line in out.splitlines()[1:]] == [
        "OGS-90002:trait_a", "OGS-90002:trait_b", "OGS-90001:bmi_irn",
    ]  # fmt: skip


def test_no_store_and_no_catalogue_is_refused_saying_how_to_give_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, err = _run(capsys, "phewas", SHARED, status=REFUSED)
    assert out == "" and err.count("\n") == 1
    assert "-s" in err and "--root" in err and "OGQUERY_ROOT" in err


@pytest.mark.parametrize(
    ("argv", "line"),
    [
        (["cis", "1:1-2000000"], "ogquery: skipped 2 Stores that cannot answer cis, which answers "
         "a Ragged Store: OGS-90001 (Dense), OGS-90002 (Hybrid)"),
        (["rho", "trait_a", "trait_b"], "ogquery: skipped 1 Store that cannot answer rho, which "
         "answers a Dense or Hybrid Store: OGS-90003 (Ragged)"),
        (["gwas", "trait_a", "--subset", "hm3"], "ogquery: skipped 1 Store that cannot answer "
         "gwas --subset, which answers a Dense or Hybrid Store: OGS-90003 (Ragged)"),
    ],
)  # fmt: skip
def test_a_layout_that_cannot_answer_is_skipped_with_one_line_without_s(
    argv: list[str], line: str, capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    main([*argv, "--root", str(bare_root), "--format", "tsv"])
    assert capsys.readouterr().err.splitlines()[0] == line


def test_cis_and_rho_answer_from_the_stores_that_can(
    capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    ragged = str(bare_root / "OGS-90003" / "store.opengwasdb")
    alone, _ = _run(capsys, "cis", "-s", ragged, "1:1-2000000", "--format", "tsv")
    out, _ = _run(capsys, "cis", "1:1-2000000", "--root", str(bare_root), "--format", "tsv")
    assert out == alone and len(out.splitlines()) > 1
    hybrid = str(bare_root / "OGS-90002" / "store.opengwasdb")
    alone, _ = _run(capsys, "rho", "-s", hybrid, "trait_a", "trait_b", "--format", "tsv")
    out, _ = _run(capsys, "rho", "trait_a", "trait_b", "--root", str(bare_root), "--format", "tsv")
    assert out == alone
    assert out.splitlines()[0] == "store_id\ta\tb\trho\tsupport"
    assert out.splitlines()[1].startswith("hyb\ttrait_a\ttrait_b\t")


@pytest.mark.parametrize(
    "argv",
    [
        ["cis", "-s", "OGS-90001", "1:1-2000000"],
        ["cis", "-s", "OGS-90002", "-s", "OGS-90003", "1:1-2000000"],
        ["rho", "-s", "OGS-90003", "a", "b"],
    ],
)
def test_a_store_named_with_s_that_cannot_answer_is_refused_by_name(
    argv: list[str], capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    out, err = _run(capsys, *argv, "--root", str(bare_root), status=REFUSED)
    assert out == "" and err.count("\n") == 1
    assert "/OGS-9000" in err and argv[0] in err


def test_where_no_store_can_answer_the_call_is_refused(
    capsys: pytest.CaptureFixture[str], overlapping_root: Path
) -> None:
    out, err = _run(capsys, "cis", "1:1-2000000", "--root", str(overlapping_root), status=REFUSED)
    assert out == ""
    assert err.splitlines()[-1].startswith("ogquery: no Store asked can answer cis")


def test_an_analysis_held_by_several_stores_is_refused_naming_them(
    capsys: pytest.CaptureFixture[str], overlapping_root: Path
) -> None:
    root = str(overlapping_root)
    for argv in (
        ["gwas", "trait_a"], ["lookup", SHARED, "-a", "trait_a"], ["rho", "--row", "trait_a"]
    ):
        out, err = _run(capsys, *argv, "--root", root, status=REFUSED)
        assert out == "" and err.count("\n") == 1
        assert "OGS-90001, OGS-90002, OGS-90003" in err and "OGS-90001:trait_a" in err


def test_a_qualified_analysis_id_names_its_store(
    capsys: pytest.CaptureFixture[str], overlapping_root: Path
) -> None:
    root = str(overlapping_root)
    for argv in (["gwas", "{}"], ["lookup", SHARED, "-a", "{}"], ["rho", "--row", "{}"]):
        alone, _ = _run(capsys, *(a.format("trait_a") for a in argv), "-s", "OGS-90002",
                        "--root", root, "--format", "tsv")  # fmt: skip
        out, _ = _run(capsys, *(a.format("OGS-90002:trait_a") for a in argv), "--root", root,
                      "--format", "tsv")  # fmt: skip
        assert out == alone and len(out.splitlines()) > 1


def test_rho_across_two_stores_is_refused(
    capsys: pytest.CaptureFixture[str], overlapping_root: Path
) -> None:
    out, err = _run(capsys, "rho", "OGS-90001:trait_a", "OGS-90002:trait_b",
                    "--root", str(overlapping_root), status=REFUSED)  # fmt: skip
    assert out == "" and "OGS-90001" in err and "OGS-90002" in err


def test_progress_goes_to_stderr_on_a_terminal_only(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, bare_root: Path
) -> None:
    argv = ["phewas", SHARED, "--root", str(bare_root), "--format", "tsv"]
    _, err = _run(capsys, *argv)
    assert "(1/3)" not in err
    terminal = _Terminal()
    monkeypatch.setattr("sys.stderr", terminal)
    assert main(argv) == ANSWERED
    assert [line for line in terminal.getvalue().splitlines() if "/3)" in line] == [
        "ogquery: OGS-90001 (1/3)", "ogquery: OGS-90002 (2/3)", "ogquery: OGS-90003 (3/3)",
    ]  # fmt: skip


def test_exit_1_only_when_every_identifier_missed_in_every_store(
    capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    root = str(bare_root)
    out, _ = _run(capsys, "phewas", RAGGED_ONLY, "--root", root, "--format", "tsv")
    assert [row.split("\t")[0] for row in _body(out)] == ["residual-rag"] * len(_body(out))
    _run(capsys, "phewas", RAGGED_ONLY, SHARED, "--root", root, "--format", "tsv")
    _, err = _run(capsys, "phewas", "22:1:A:T", "--root", root, "--format", "tsv",
                  status=NOTHING_FOUND)  # fmt: skip
    assert err.count("reason=absent") == 3
    _run(capsys, "variants", "22:1:A:T", "--root", root, "--format", "tsv", status=NOTHING_FOUND)


def test_a_qualified_analysis_id_names_a_store_named_by_its_path(
    capsys: pytest.CaptureFixture[str], overlapping_root: Path
) -> None:
    first, second = (
        str(overlapping_root / store_id / "store.opengwasdb") for store_id in ("OGS-90001",
                                                                               "OGS-90002")
    )
    alone, _ = _run(capsys, "gwas", "-s", second, "trait_a", "--format", "tsv")
    assert len(alone.splitlines()) > 1
    out, _ = _run(capsys, "gwas", "-s", second, "OGS-90002:trait_a", "--format", "tsv")
    assert out == alone
    out, _ = _run(capsys, "gwas", "-s", first, "-s", second, "OGS-90002:trait_a",
                  "--format", "tsv")  # fmt: skip
    assert out == alone
    _, err = _run(capsys, "gwas", "-s", first, "-s", second, "trait_a", status=REFUSED)
    assert f"{first}, {second}" in err


def test_rho_matrix_without_s_skips_a_store_with_no_rho_matrix(
    capsys: pytest.CaptureFixture[str], bare_root: Path
) -> None:
    root = str(bare_root)
    alone, _ = _run(capsys, "rho", "-s", "OGS-90002", "--root", root, "--matrix",
                    "--format", "tsv")  # fmt: skip
    out, err = _run(capsys, "rho", "--matrix", "--root", root, "--format", "tsv")
    assert out == alone and len(out.splitlines()) == 2
    assert err == (
        "ogquery: skipped 2 Stores that cannot answer rho, which answers a Dense or Hybrid "
        "Store: OGS-90003 (Ragged), OGS-90001 (no Rho Matrix)\n"
    )
    out, err = _run(capsys, "rho", "-s", "OGS-90001", "--root", root, "--matrix", status=REFUSED)
    assert out == "" and err.endswith("OGS-90001/store.opengwasdb holds no Rho Matrix\n")


def test_analyses_without_s_come_in_catalogue_store_order(
    capsys: pytest.CaptureFixture[str], root: Path
) -> None:
    out, _ = _run(capsys, "analyses", "BMI", "--root", str(root), "--format", "tsv")
    stores = [line.split("\t")[1] for line in out.splitlines()[1:]]
    assert len(set(stores)) > 1 and stores == sorted(stores)


def test_a_root_with_no_catalogue_is_refused_naming_s_path(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    out, err = _run(capsys, "phewas", SHARED, "--root", str(tmp_path), status=REFUSED)
    assert out == "" and err.count("\n") == 1 and "-s PATH" in err and "no catalogue" in err
