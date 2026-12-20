"""`variants`, `phewas`, `region`, `gwas`, `lookup`, `cis` and `rho` on a GWAS Store (ADR 0005,
decisions 3, 13-15, 18, 19 and 26; opengwas/ogquery#51).

Each verb is run through `main` on the 0.4.0 copy of every contract release it serves
(`built_0_4`), and its rows are compared with the library call it wraps, read from the
`Associations` arrays and the Variant and Analysis tables, never through the resolver the verb
uses. Headers are literals.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from store_copies import TEST_STORE

import ogquery.ld
from ogquery.cli import main
from ogquery.release import open_release
from ogquery.stats import p_text_from_log10

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

HEADER = (
    "store_id\tanalysis_id\tanalysis_label\trsid\tchromosome\tposition\tcpra\tref\talt\tz\tse\t"
    "beta\tp\tlog10_p\teaf\tn\tn_basis\tr2_pred\teffective_n\tassociation_status"
)
ALL = [
    "dense_observed", "dense_completed", "ragged_observed", "ragged_completed",
    "hybrid_observed", "hybrid_completed",
]  # fmt: skip
RAGGED = ["ragged_observed", "ragged_completed"]
WITH_RHO = ["dense_completed", "hybrid_completed"]


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "NA"
    return repr(value) if isinstance(value, float) else str(value)


def _p(log10_p: float) -> str:
    return "NA" if log10_p != log10_p else p_text_from_log10(log10_p)


def _n(found: Any, i: int) -> str:
    """Row `i`'s `n` as resolved (ADR 0006): a whole count as an int, a non-whole Analysis
    `sample_size` as the float it is, NA where there is none."""
    if "n" not in found or found["n"][i] != found["n"][i]:
        return "NA"
    value = float(found["n"][i])
    return _text(int(value) if value.is_integer() else value)


def _rows(query: Any, found: Any, store_id: str) -> list[list[str]]:
    """`found`'s rows as the TSV must print them, from its own arrays and the tables."""
    variants, analyses = query.variants_table(), query.analyses_table()
    out = []
    for i in range(found.count):
        v, a = variants[int(found["variant_index"][i])], analyses[int(found["analysis_index"][i])]
        number = (lambda k, i=i: _text(float(found[k][i])) if k in found else "NA")  # noqa: E731
        out.append([
            store_id, a["analysis_id"], _text(a["analysis_label"] or None), _text(v["rsid"]),
            v["chromosome"],
            str(v["position"]), v["cpra"], v["ref"], v["alt"], number("z"), number("se"),
            number("beta"), _p(float(found.statistics.log10_p[i])),
            _text(float(found.statistics.log10_p[i])),
            number("eaf"),
            _n(found, i), str(found["n_basis"][i]) if "n_basis" in found else "NA",
            number("r2_pred"), number("effective_n"), str(found["association_status"][i]),
        ])  # fmt: skip
    return out


def _run(capsys: pytest.CaptureFixture[str], *argv: str, status: int = 0) -> tuple[str, str]:
    assert main(list(argv)) == status
    out = capsys.readouterr()
    return out.out, out.err


def _table(out: str) -> list[list[str]]:
    header, *rows = (line.split("\t") for line in out.splitlines())
    assert "\t".join(header) == HEADER
    return rows


@pytest.fixture(params=ALL)
def layout(request: pytest.FixtureRequest, built_0_4: Callable[[str], Path]) -> Path:
    return built_0_4(request.param)


def _facts(path: Path) -> tuple[Any, list[str], list[str], str]:
    release = open_release(path)
    query = release.query()
    cpras = [row["cpra"] for row in query.variants_table().values()]
    ids = [row["analysis_id"] for row in query.analyses_table().values()]
    return query, cpras, ids, release.manifest.store_id


def test_phewas_rows_are_the_library_s_for_every_variant_asked(
    layout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    query, cpras, _, store_id = _facts(layout)
    with query:
        asked = [cpras[2], cpras[0]]
        out, err = _run(capsys, "phewas", "-s", str(layout), *asked, "--format", "tsv")
        assert _table(out) == _rows(query, query.phewas(asked), store_id) != []
        assert err == ""


def test_the_header_is_pinned_and_a_variant_file_is_read(
    layout: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    query, cpras, _, store_id = _facts(layout)
    with query:
        listed = tmp_path / "v.tsv"
        listed.write_text("cpra\n" + "\n".join(cpras[:2]) + "\n", encoding="utf-8")
        out, _ = _run(capsys, "phewas", "-s", str(layout), "--variants-from", str(listed),
                      "--format", "tsv")  # fmt: skip
        assert out.splitlines()[0] == HEADER
        assert _table(out) == _rows(query, query.phewas(cpras[:2]), store_id)


def test_region_rows_are_range_phewas(layout: Path, capsys: pytest.CaptureFixture[str]) -> None:
    query, cpras, _, store_id = _facts(layout)
    with query:
        positions = [row["position"] for row in query.variants_table().values()]
        chromosome = next(iter(query.variants_table().values()))["chromosome"]
        low, high = sorted(positions)[1], sorted(positions)[-2]
        out, _ = _run(capsys, "region", "-s", str(layout), f"chr{chromosome}:{low:,}-{high}",
                      "--format", "tsv")  # fmt: skip
        expected = _rows(query, query.range_phewas(chromosome, low, high), store_id)
        assert _table(out) == expected != []


def test_gwas_rows_are_analysis_for_every_analysis_asked(
    layout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    query, _, ids, store_id = _facts(layout)
    with query:
        out, _ = _run(capsys, "gwas", "-s", str(layout), *reversed(ids), "--format", "tsv")
        assert _table(out) == _rows(query, query.analysis(ids[::-1]), store_id)


def test_lookup_rows_are_the_library_s_analysis_major(
    layout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    query, cpras, ids, store_id = _facts(layout)
    with query:
        asked = cpras[:3]
        argv = ["lookup", "-s", str(layout), *asked, "-a", ids[1], "-a", ids[0], "--format", "tsv"]
        out, _ = _run(capsys, *argv)
        assert _table(out) == _rows(query, query.lookup(asked, [ids[1], ids[0]]), store_id) != []


@pytest.mark.parametrize("name", ["ragged_completed", "ragged_observed"])
def test_cis_rows_are_the_analyses_whose_probe_is_in_the_region(
    name: str, built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = built_0_4(name)
    query, _, _, store_id = _facts(path)
    with query:
        first = next(iter(query.analyses_table().values()))
        chromosome, probe = first["trait_chr"], int(first["trait_bp"])
        out, _ = _run(capsys, "cis", "-s", str(path), f"{chromosome}:{probe - 5}-{probe + 5}",
                      "--format", "tsv")  # fmt: skip
        found = query.range_by_analysis(chromosome, probe - 5, probe + 5)
        assert _table(out) == _rows(query, found, store_id) != []


def test_observed_only_drops_imputed_rows(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = built_0_4("ragged_completed")
    query, cpras, ids, _ = _facts(path)
    with query:
        every, _ = _run(capsys, "gwas", "-s", str(path), ids[0], "--format", "tsv")
        observed, _ = _run(capsys, "gwas", "-s", str(path), ids[0], "--observed-only",
                           "--format", "tsv")  # fmt: skip
        statuses = [row[-1] for row in _table(every)]
        assert "imputed" in statuses
        assert [row[-1] for row in _table(observed)] == [s for s in statuses if s != "imputed"]


@pytest.mark.parametrize("name", WITH_RHO)
def test_rho_prints_a_b_rho_support_and_the_square(
    name: str, built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = built_0_4(name)
    query, _, ids, store_id = _facts(path)
    with query:
        pairs = query.rho(*ids)
        expected = [
            [store_id, a, b, _text(float(r)), str(int(n))]
            for a, b, r, n in zip(pairs["analysis_id_a"], pairs["analysis_id_b"], pairs["rho"],
                                  pairs["n_null"], strict=True)
        ]  # fmt: skip
        assert expected
        out, _ = _run(capsys, "rho", "-s", str(path), *ids, "--format", "tsv")
        assert out.splitlines()[0] == "store_id\ta\tb\trho\tsupport"
        assert [line.split("\t") for line in out.splitlines()[1:]] == expected
        row = query.rho_row(ids[0])
        out, _ = _run(capsys, "rho", "-s", str(path), "--row", ids[0], "--format", "tsv")
        assert [line.split("\t") for line in out.splitlines()[1:]] == [
            [store_id, ids[0], b, _text(float(r)), str(int(n))]
            for b, r, n in zip(row["analysis_id"], row["rho"], row["n_null"], strict=True)
        ]
        matrix = query.rho_matrix(ids)
        out, _ = _run(capsys, "rho", "-s", str(path), "--square", *ids, "--format", "tsv")
        lines = [line.split("\t") for line in out.splitlines()]
        assert lines[0] == ["store_id", "analysis_id", *ids]
        assert lines[1:] == [
            [store_id, ids[i], *(_text(float(matrix["rho"][i][j])) for j in range(len(ids)))]
            for i in range(len(ids))
        ]


@pytest.mark.parametrize("name", ["dense_observed", "ragged_completed", "hybrid_observed"])
def test_variants_by_identifier_and_by_region(
    name: str, built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = built_0_4(name)
    query, cpras, _, store_id = _facts(path)
    with query:
        table = query.variants_table()
        out, _ = _run(capsys, "variants", "-s", str(path), cpras[1], "--format", "tsv")
        found = query.variants([cpras[1]])
        assert out.splitlines()[0] == "store_id\tchromosome\tposition\tcpra\tref\talt\trsid"
        assert [line.split("\t") for line in out.splitlines()[1:]] == [
            [store_id, v["chromosome"], str(v["position"]), v["cpra"], v["ref"], v["alt"],
             _text(v["rsid"])]
            for v in found.values()
        ] != []
        first = next(iter(table.values()))
        out, _ = _run(capsys, "variants", "-s", str(path), "--format", "json", "--region",
                      f"{first['chromosome']}:{first['position']}-{first['position']}")  # fmt: skip
        (row,) = (json.loads(line) for line in out.splitlines())
        assert row["cpra"] == first["cpra"] and row["rsid"] is None


def test_variants_on_an_ld_store_ask_the_store(capsys: pytest.CaptureFixture[str]) -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        held = store.variants_in("22", 1, 10**9)
        key = str(held.keys[0])
        expected = [
            [str(held.chrom[i]), str(held.position[i]), str(held.alid[i]), str(held.a1[i]),
             str(held.a2[i]), repr(float(held.a1_frequency[i]))]
            for i in range(len(held))
        ]  # fmt: skip
    out, _ = _run(capsys, "variants", "-s", str(TEST_STORE), "--region", "22:1-1000000000",
                  "--format", "tsv")  # fmt: skip
    lines = [line.split("\t") for line in out.splitlines()]
    assert lines[0] == ["chrom", "position", "alid", "a1", "a2", "a1_frequency"]
    assert lines[1:] == expected and len(expected) == 588
    out, err = _run(capsys, "variants", "-s", str(TEST_STORE), key, "22:1:A:T", "--format", "tsv")
    assert out.splitlines() == ["variant\theld", f"{key}\ttrue", "22:1:A:T\tfalse"]
    assert err == "ogquery: miss: identifier=22:1:A:T reason=absent\n"


def test_an_ld_swapped_key_is_a_miss_naming_the_variant_held(
    capsys: pytest.CaptureFixture[str],
) -> None:
    held = "22:16021005:C:G"
    swapped = "22:16021005:G:C"
    out, err = _run(capsys, "variants", "-s", str(TEST_STORE), swapped, "--format", "tsv", status=1)
    assert out.splitlines() == ["variant\theld", f"{swapped}\tfalse"]  # nothing flipped
    assert err.count("\n") == 1 and f"identifier={swapped} " in err
    assert f"reason=swapped_alleles cpra={held} " in err
    out, err = _run(capsys, "variants", "-s", str(TEST_STORE), swapped, held, "--format", "json")
    assert [json.loads(line)["held"] for line in out.splitlines()] == [False, True]
    assert json.loads(err)["reason"] == "swapped_alleles"


@pytest.mark.parametrize(
    ("absent", "reason"), [("22:1:A:T", "position_absent"), ("1:1:C:T", "cpra_absent")]
)
def test_an_absent_cpra_has_one_specific_miss_on_each_gwas_verb(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str], absent: str, reason: str,
) -> None:
    path = str(built_0_4("dense_observed"))
    query, cpras, ids, _ = _facts(Path(path))
    with query:
        (miss,) = query.phewas(absent).misses
        assert miss.reason == reason
        for argv in (["phewas", absent, cpras[0]], ["variants", absent, cpras[0]],
                     ["lookup", absent, cpras[0], "-a", ids[0]]):  # fmt: skip
            _, err = _run(capsys, argv[0], "-s", path, *argv[1:], "--format", "tsv")
            assert err == f"ogquery: miss: {miss.describe()}\n", argv
        _, err = _run(capsys, "phewas", "-s", path, absent, "--format", "json", status=1)
        assert json.loads(err) == {
            "diagnostic": "miss", "identifier": absent, "reason": reason,
            "release_id": query.release_id, "cpra": None, "variant_index": None,
        }  # fmt: skip


def test_an_absent_analysis_label_is_na(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = built_0_4("dense_observed")
    query, _, ids, _ = _facts(path)
    with query:
        assert query.analyses_table()[0]["analysis_label"] == ""
        out, _ = _run(capsys, "gwas", "-s", str(path), ids[0], "--format", "tsv")
        assert {row[2] for row in _table(out)} == {"NA"}


def test_rho_matrix_is_one_row_per_pair_and_analyses_come_from_stdin(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = str(built_0_4("dense_completed"))
    query, cpras, ids, _ = _facts(Path(path))
    with query:
        pairs, _ = _run(capsys, "rho", "-s", path, *ids, "--format", "tsv")
        every, _ = _run(capsys, "rho", "-s", path, "--matrix", "--format", "tsv")
        assert every == pairs and len(pairs.splitlines()) == 2  # a, b: one pair
        monkeypatch.setattr("sys.stdin", io.StringIO("analysis_id\n" + "\n".join(ids) + "\n"))
        listed, _ = _run(capsys, "rho", "-s", path, "--analyses-from", "-", "--format", "tsv")
        assert listed == pairs
        assert main(["rho", "-s", path, "--matrix", "--square"]) == 2  # one mode at a time
        capsys.readouterr()
        expected, _ = _run(capsys, "lookup", "-s", path, cpras[0], "-a", ids[0], "--format", "tsv")
        monkeypatch.setattr("sys.stdin", io.StringIO(ids[0] + "\n"))
        out, _ = _run(capsys, "lookup", "-s", path, cpras[0], "--analyses-from", "-",
                      "--format", "tsv")  # fmt: skip
        assert out == expected != HEADER + "\n"


@pytest.mark.parametrize(
    ("verb", "name", "extra"),
    [
        ("cis", "dense_completed", ["1:1-100"]),
        ("cis", "hybrid_completed", ["1:1-100"]),
        ("rho", "ragged_completed", ["a", "b"]),
        ("gwas", "ragged_completed", ["a", "--subset", "contract"]),
    ],
)
def test_a_layout_that_cannot_answer_is_refused_by_name(
    verb: str, name: str, extra: list[str], built_0_4: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, err = _run(capsys, verb, "-s", str(built_0_4(name)), *extra, status=3)
    assert out == "" and err.count("\n") == 1 and err.startswith("ogquery: ")
    assert verb in err or "Ragged" in err


def test_a_swapped_cpra_is_a_miss_naming_the_held_cpra_and_nothing_is_flipped(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = built_0_4("dense_observed")
    query, cpras, _, _ = _facts(path)
    with query:
        chromosome, position, ref, alt = cpras[0].split(":")
        swapped = f"{chromosome}:{position}:{alt}:{ref}"
        out, err = _run(capsys, "phewas", "-s", str(path), swapped, "--format", "tsv", status=1)
        assert out == HEADER + "\n"
        assert err.startswith("ogquery: miss: ") and f"identifier={swapped} " in err
        assert f"reason=swapped_alleles cpra={cpras[0]} " in err
        out, err = _run(capsys, "phewas", "-s", str(path), swapped, cpras[1], "--format", "tsv")
        assert _table(out) == _rows(query, query.phewas([cpras[1]]), query.store.manifest.store_id)
        assert f"cpra={cpras[0]} " in err


def test_a_variant_the_store_lacks_is_nothing_found(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out, err = _run(capsys, "phewas", "-s", str(built_0_4("dense_observed")), "rs1", "--format",
                    "tsv", status=1)  # fmt: skip
    assert out == HEADER + "\n"


def test_a_miss_is_one_stderr_line_on_every_verb_that_resolves_variants(
    built_0_4: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(built_0_4("dense_observed"))
    for verb in ("variants", "phewas"):
        _, err = _run(capsys, verb, "-s", path, "rs1", "--format", "tsv", status=1)
        assert err.count("\n") == 1 and "reason=rsid_absent" in err


def test_an_ld_swapped_key_whose_counterpart_is_absent_is_a_plain_absence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`22:1:T:A` is refused as the swap of `22:1:A:T`, which the store does not hold: the miss
    names no variant, as `ld` does."""
    out, err = _run(
        capsys, "variants", "-s", str(TEST_STORE), "22:1:T:A", "--format", "tsv", status=1
    )
    assert out.splitlines() == ["variant\theld", "22:1:T:A\tfalse"]
    assert err == "ogquery: miss: identifier=22:1:T:A reason=absent\n"
