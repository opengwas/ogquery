"""`ogquery top-hits -s STORE [ANALYSIS...]`: Clump Leads by default, from stored Clumps
(opengwas/ogquery#50; ADR 0005, decisions 21-23 and the amendment).

The clumped fixtures name their variants by ALID (0.3.0), so `resolve` is made to name each
variant's CPRA too, as a 0.4.0 Store's does; what is read is the library's own answer.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from contract_reader import RELEASES
from format_0_2 import copy_as_0_2
from test_clumped_top_hit_query import (  # noqa: F401 -- the fixtures, used by name
    ANALYSIS,
    LEAD,
    MEMBER,
    NO_ANCESTRY,
    ClumpedFixture,
    Prepared,
    _clumped_release,
    layout_release,
    prepared,
    remove_stored_clumps,
)

import ogquery.cli.top_hits
import ogquery.facade
from ogquery.cli import INTERNAL_ERROR, main
from ogquery.release import open_release
from ogquery.render import TOP_HIT_COLUMNS
from ogquery.top_hits import CLUMPS_KB

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

Run = Callable[..., tuple[int, list[dict[str, str]], str]]

HEADER = (
    "store_id analysis_id analysis_label rsid chromosome position cpra ref alt z se beta p "
    "log10_p eaf n r2_pred effective_n association_status lead_cpra r_with_lead n_in_clump "
    "ld_store"
).split()


@pytest.fixture(autouse=True)
def cpra_named(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ogquery.facade._StoreQueryBase.resolve

    def resolve(
        self: ogquery.facade._StoreQueryBase, result: object, **kw: bool
    ) -> Iterator[dict[str, object]]:
        for row in real(self, result, **kw):  # type: ignore[arg-type]
            yield {**row, "cpra": row["alid"]}

    monkeypatch.setattr(ogquery.facade._StoreQueryBase, "resolve", resolve)


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str]) -> Run:
    def go(*argv: str) -> tuple[int, list[dict[str, str]], str]:
        status = main(["top-hits", *argv])
        captured = capsys.readouterr()
        rows = list(csv.DictReader(io.StringIO(captured.out), delimiter="\t"))
        return status, rows, captured.err

    return go


def test_the_header_is_the_association_schema_and_four_columns() -> None:
    assert list(TOP_HIT_COLUMNS) == HEADER


def test_the_default_is_the_clump_leads_and_the_hits_no_clump_holds(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, err = run("-s", str(layout_release.path), ANALYSIS)
    assert (status, err) == (0, "")
    assert list(rows[0]) == HEADER
    assert [r["z"] for r in rows] == ["20.0", "-11.0", "7.0", "9.0", "10.0"]  # no MEMBER
    lead = rows[1]
    assert (lead["lead_cpra"], lead["r_with_lead"], lead["n_in_clump"]) == (LEAD, "1.0", "2")
    assert lead["ld_store"].startswith(layout_release.provenance["name"])
    assert {rows[0][c] for c in ("lead_cpra", "r_with_lead", "n_in_clump", "ld_store")} == {"NA"}


def test_unclumped_is_every_hit_with_its_lead(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, _ = run("-s", str(layout_release.path), ANALYSIS, "--unclumped")
    assert status == 0 and [r["z"] for r in rows] == ["20.0", "8.0", "-11.0", "7.0", "9.0", "10.0"]
    member = rows[1]
    assert (member["cpra"], member["lead_cpra"], member["n_in_clump"]) == (MEMBER, LEAD, "2")
    assert float(member["r_with_lead"]) == pytest.approx(-408 / 511)


def test_a_stricter_threshold_recounts_the_clump(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, _ = run("-s", str(layout_release.path), ANALYSIS, "--threshold", "1e-17")
    assert status == 0 and [r["z"] for r in rows] == ["20.0", "-11.0", "9.0", "10.0"]
    assert rows[1]["n_in_clump"] == "1"  # MEMBER (p 1.2e-15) no longer passes


def test_unclumped_at_a_looser_threshold_reads_the_stored_clumps_it_holds(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, _ = run(
        "-s", str(layout_release.path), ANALYSIS, "--unclumped", "--threshold", "5e-6"
    )
    assert status == 0 and rows[1]["lead_cpra"] == LEAD and rows[0]["lead_cpra"] == "NA"


def test_several_analyses_as_arguments_or_a_file(
    run: Run, prepared: Prepared, tmp_path: Path,  # noqa: F811
) -> None:
    fixture = prepared("dense", unassigned_as="EUR")
    status, listed, _ = run("-s", str(fixture.path), NO_ANCESTRY, ANALYSIS)
    names = tmp_path / "analyses.tsv"
    names.write_text(f"analysis_id\n{NO_ANCESTRY}\n{ANALYSIS}\n", encoding="utf-8")
    _, filed, _ = run("-s", str(fixture.path), "--analyses-from", str(names))
    _, every, _ = run("-s", str(fixture.path))
    assert status == 0 and listed == filed == every
    assert [r["analysis_id"] for r in listed] == [ANALYSIS] * 5 + [NO_ANCESTRY]


def test_formats_go_through_the_renderer(
    run: Run, layout_release: ClumpedFixture, capsys: pytest.CaptureFixture[str],  # noqa: F811
) -> None:
    assert main(["top-hits", "-s", str(layout_release.path), ANALYSIS, "--format", "json"]) == 0
    first = json.loads(capsys.readouterr().out.splitlines()[0])
    assert list(first) == HEADER and first["lead_cpra"] is None


def test_a_looser_threshold_is_refused_naming_unclumped_and_clump(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, err = run("-s", str(layout_release.path), ANALYSIS, "--threshold", "5e-6")
    assert (status, rows) == (3, []) and "--unclumped" in err and "clump" in err


def test_a_store_with_no_clumps_is_refused_but_answers_unclumped(
    run: Run, tmp_path: Path,
) -> None:
    fixture = _clumped_release(tmp_path, "dense", CLUMPS_KB)
    remove_stored_clumps(fixture.path, hybrid=False)
    status, rows, err = run("-s", str(fixture.path), ANALYSIS)
    assert (status, rows) == (3, []) and "--unclumped" in err
    status, rows, _ = run("-s", str(fixture.path), ANALYSIS, "--unclumped")
    assert status == 0 and len(rows) == 6
    assert {r["lead_cpra"] for r in rows} == {"NA"}


def test_above_the_highest_tier_dense_and_hybrid_refuse_and_ragged_scans(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    argv = ("-s", str(layout_release.path), ANALYSIS, "--unclumped", "--threshold", "1e-3")
    status, rows, err = run(*argv)
    if layout_release.layout != "ragged":
        assert (status, rows) == (3, []) and "5e-08, 5e-06, 0.0005" in err
        return
    with open_release(layout_release.path).query() as query:
        scan = query.top_hits(analysis_id=ANALYSIS, threshold=1e-3)
        want = [row["alid"] for row in query.resolve(scan)]
    assert status == 0 and [r["cpra"] for r in rows] == want


def test_a_store_of_the_wrong_kind_a_missing_store_and_a_bad_format_exit_3(
    run: Run, tmp_path: Path,
) -> None:
    path = RELEASES / "dense_observed"
    for argv, text in (
        (("-s", str(path / "nowhere")), "nowhere"),
        (("-s", str(path), "no-such-analysis"), "no-such-analysis"),
    ):
        status, rows, err = run(*argv)
        assert (status, rows) == (3, []) and err.startswith("ogquery") and text in err
    future = Path(shutil.copytree(path, tmp_path / "future"))
    manifest = json.loads((future / "manifest.json").read_text(encoding="utf-8"))
    (future / "manifest.json").write_text(
        json.dumps({**manifest, "format_version": "9.9.9"}), encoding="utf-8"
    )
    status, rows, err = run("-s", str(future))
    assert (status, rows) == (3, []) and "9.9.9" in err
    old = copy_as_0_2(path, tmp_path, "0.2.3")
    status, rows, err = run("-s", str(old))
    assert (status, rows) == (3, []) and "ogdb rewrite-release" in err


def test_a_bug_after_opening_is_not_a_refusal(
    run: Run, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: object, **__: object) -> None:
        raise OSError("disk fault")

    monkeypatch.setattr(ogquery.cli.top_hits, "top_hit_rows", fail)
    status, rows, err = run("-s", str(RELEASES / "dense_observed"), "--unclumped")
    assert (status, rows) == (INTERNAL_ERROR, []) and "disk fault" in err
