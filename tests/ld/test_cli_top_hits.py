"""`ogquery top-hits RELEASE --analysis ID`: the Top Hits as a TSV (opengwas/ogquery#44).

The expected side of every comparison is the library's own answer, `top_hits` and `resolve`,
asked in the test for the same arguments.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from contract_reader import RELEASES, release_names
from format_0_4 import copy_as_0_4
from test_clumped_top_hit_query import (
    ANALYSIS,
    LAYOUTS,
    LD_STORE,
    ClumpedFixture,
    _clumped_release,
    remove_stored_clumps,
)

from ogquery import ld
from ogquery.cli import main
from ogquery.clumped_top_hits import TopHitClumpOptions
from ogquery.release import open_release
from ogquery.top_hits import CLUMPS_KB

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

Run = Callable[..., tuple[int, list[dict[str, str]], str]]


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str]) -> Run:
    def go(*argv: str) -> tuple[int, list[dict[str, str]], str]:
        status = main(["top-hits", *argv])
        captured = capsys.readouterr()
        rows = list(csv.DictReader(io.StringIO(captured.out), delimiter="\t"))
        return status, rows, captured.err

    return go


def _first_analysis(path: Path) -> str:
    with open_release(path).query() as query:
        return str(query.analyses_table()[0]["analysis_id"])


def _expected(path: Path, analysis: str, key: str) -> list[dict[str, object]]:
    with open_release(path).query() as query:
        hits = query.top_hits(analysis_id=analysis, threshold=5e-8)
        return [
            {key: r[key], "z": r["z"], "se": r["se"], "p": r["pval"],
             "association_status": r["association_status"]}
            for r in query.resolve(hits)
        ]


def _same(rows: list[dict[str, str]], expected: list[dict[str, object]]) -> None:
    assert len(rows) == len(expected) > 0
    for row, want in zip(rows, expected, strict=True):
        assert list(row) == list(want)
        for name, value in want.items():
            assert row[name] == (str(value) if isinstance(value, str) else repr(float(value))), name


@pytest.mark.parametrize("name", [n for n in release_names() if n.endswith("_observed")])
def test_the_rows_are_top_hits_and_resolve_row_for_row(run: Run, name: str) -> None:
    path = RELEASES / name
    analysis = _first_analysis(path)
    status, rows, err = run(str(path), "--analysis", analysis)
    assert (status, err) == (0, "")
    _same(rows, _expected(path, analysis, "alid"))


def test_a_cpra_release_names_its_key_cpra(run: Run, tmp_path: Path) -> None:
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    analysis = _first_analysis(path)
    status, rows, _ = run(str(path), "--analysis", analysis)
    assert status == 0
    _same(rows, _expected(path, analysis, "cpra"))


@pytest.fixture(scope="module", params=LAYOUTS)
def clumped(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> ClumpedFixture:
    """Each layout's clumped release; read only."""
    return _clumped_release(tmp_path_factory.mktemp("cli-clumped"), request.param, CLUMPS_KB)


def _clumped_expected(path: Path) -> list[dict[str, object]]:
    with open_release(path).query() as query:
        hits = query.top_hits(analysis_id=ANALYSIS, clump=True)
        resolved = list(query.resolve(hits.associations))
        leads = {
            int(v): r["alid"]
            for v, r in zip(hits.associations.variant_index, resolved, strict=True)
        }
        out = []
        for i, r in enumerate(resolved):
            lead = int(hits.lead_variant_index[i])
            config = hits.ld_store[i]
            out.append({
                "alid": r["alid"], "z": r["z"], "se": r["se"], "p": r["pval"],
                "association_status": r["association_status"],
                "lead_alid": leads[lead] if lead >= 0 else "",
                "r": "" if math.isnan(hits.r[i]) else hits.r[i],
                "clump_status": str(hits.clump_status[i]), "source": str(hits.source[i]),
                "ld_store": (
                    "" if config is None else f"{config.name} r2={config.r2!r} kb={config.kb!r}"
                ),
            })
        return out


def test_clump_reads_the_stored_clumps_and_says_so(run: Run, clumped: ClumpedFixture) -> None:
    status, rows, err = run(str(clumped.path), "--analysis", ANALYSIS, "--clump")
    assert (status, err) == (0, "")
    _same(rows, _clumped_expected(clumped.path))
    assert {r["source"] for r in rows} == {"stored"}
    assert [r["clump_status"] for r in rows] == [
        "imputed", "member", "lead", "absent", "ambiguous", "ambiguous",
    ]
    assert rows[1]["lead_alid"] == rows[2]["alid"] and rows[1]["lead_alid"] != ""
    assert float(rows[1]["r"]) == pytest.approx(-408 / 511) and rows[0]["r"] == ""
    named = clumped.provenance
    assert rows[1]["ld_store"] == f"{named['name']} r2={named['r2']!r} kb={CLUMPS_KB}"


def test_clump_with_an_ld_store_computes_and_says_so(run: Run, clumped: ClumpedFixture) -> None:
    status, rows, _ = run(
        str(clumped.path), "--analysis", ANALYSIS, "--clump", "--ld-store", str(LD_STORE),
        "--r2", "0.5", "--kb", "5000",
    )
    assert status == 0
    with open_release(clumped.path).query() as query, ld.open(LD_STORE) as panel:
        hits = query.top_hits(
            analysis_id=ANALYSIS, clump=True,
            clump_options=TopHitClumpOptions(ld_store=panel, r2=0.5, kb=5000),
        )
    assert [r["clump_status"] for r in rows] == hits.clump_status.tolist()
    assert {r["source"] for r in rows} == set(hits.source.tolist())
    assert rows[1]["ld_store"].endswith(" r2=0.5 kb=5000.0")


def test_clump_without_stored_clumps_or_an_ld_store_is_refused(
    run: Run, tmp_path: Path
) -> None:
    fixture = _clumped_release(tmp_path, "dense", CLUMPS_KB)
    remove_stored_clumps(fixture.path, hybrid=False)
    status, rows, err = run(str(fixture.path), "--analysis", ANALYSIS, "--clump")
    assert (status, rows) == (2, [])
    assert err.startswith("ogquery: ") and "LD Store" in err
    # and with one, the Clumps are computed
    status, rows, _ = run(
        str(fixture.path), "--analysis", ANALYSIS, "--clump", "--ld-store", str(LD_STORE)
    )
    assert status == 0 and {r["source"] for r in rows} == {"computed"}


def test_refusals_exit_2_with_the_message(run: Run) -> None:
    path = RELEASES / "dense_observed"
    analysis = _first_analysis(path)
    for argv, text in (
        ((str(path), "--analysis", analysis, "--threshold", "1e-3"), "not a stored top-hit tier"),
        ((str(path), "--analysis", "no-such-analysis"), "no-such-analysis"),
        ((str(path / "nowhere"), "--analysis", analysis), "nowhere"),
        ((str(path), "--analysis", analysis, "--ld-store", str(LD_STORE)), "--clump"),
    ):
        status, rows, err = run(*argv)
        assert (status, rows) == (2, []), argv
        assert err.startswith("ogquery: ") and text in err, (argv, err)


def test_the_output_is_accepted_unchanged_by_ld_clump(
    run: Run, clumped: ClumpedFixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("ogquery.ld_clump_cli", reason="#43 has not merged into this branch")
    status = main(["top-hits", str(clumped.path), "--analysis", ANALYSIS])
    assert status == 0
    hits = tmp_path / "hits.tsv"
    hits.write_text(capsys.readouterr().out, encoding="utf-8")
    assert main(["ld", "clump", str(LD_STORE), str(hits), str(tmp_path / "out")]) == 0
    assert np.array(list((tmp_path).glob("out*"))).size > 0
