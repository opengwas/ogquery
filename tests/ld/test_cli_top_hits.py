"""`ogquery top-hits RELEASE --analysis ID`: the Top Hits as a TSV (opengwas/ogquery#44).

The expected side of every comparison is the library's own answer, `top_hits` and `resolve`,
asked in the test for the same arguments.
"""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import pytest
from contract_reader import RELEASES, release_names
from format_0_2 import copy_as_0_2
from format_0_4 import copy_as_0_4, cpras
from test_clumped_top_hit_query import (  # noqa: F401 -- the fixtures, used by name
    ANALYSIS,
    LD_STORE,
    ClumpedFixture,
    _clumped_release,
    layout_release,
    prepared,
    remove_stored_clumps,
)
from test_cpra_store import built, cpra_store  # noqa: F401 -- `built`: a fixture, used by name

import ogquery.facade
import ogquery.release
import ogquery.top_hits_cli
from ogquery import ld
from ogquery.alid_sidecar import write_alid_sidecar
from ogquery.cli import INTERNAL_ERROR, main
from ogquery.clumped_top_hits import TopHitClumpOptions
from ogquery.cpra_sidecar import CPRA_SIDECAR_FILENAMES
from ogquery.ld.format.identity import cpra_entry
from ogquery.position_sidecar import write_position_sidecar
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


def _clumped_expected(path: Path, **options: object) -> list[dict[str, object]]:
    """What `--clump` must write, from `top_hits(clump=True)` and `resolve`; an `ld_store` option
    is a path the test opens."""
    with ExitStack() as stack:
        store = options.pop("ld_store", None)
        panel = None if store is None else stack.enter_context(ld.open(store))  # type: ignore[arg-type]
        query = stack.enter_context(open_release(path).query())
        hits = query.top_hits(
            analysis_id=ANALYSIS, clump=True,
            clump_options=TopHitClumpOptions(ld_store=panel, **options),  # type: ignore[arg-type]
        )
        resolved = list(query.resolve(hits.associations))
        keys = {
            int(v): r["alid"]
            for v, r in zip(hits.associations.variant_index, resolved, strict=True)
        }
        out: list[dict[str, object]] = []
        for i, r in enumerate(resolved):
            lead = int(hits.lead_variant_index[i])
            config = hits.ld_store[i]
            out.append({
                "alid": r["alid"], "z": r["z"], "se": r["se"], "p": r["pval"],
                "association_status": r["association_status"],
                "lead_alid": keys[lead] if lead >= 0 else "",
                "r": "" if math.isnan(hits.r[i]) else hits.r[i],
                "clump_status": str(hits.clump_status[i]), "source": str(hits.source[i]),
                "ld_store": (
                    "" if config is None
                    else f"{config.name} r2={config.r2!r} kb={int(config.kb)}"
                ),
            })
        return out


def test_clump_reads_the_stored_clumps_and_says_so(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811 -- the imported fixture
) -> None:
    status, rows, err = run(str(layout_release.path), "--analysis", ANALYSIS, "--clump")
    assert (status, err) == (0, "")
    _same(rows, _clumped_expected(layout_release.path))
    assert {r["source"] for r in rows} == {"stored"}
    assert [r["clump_status"] for r in rows] == [
        "imputed", "member", "lead", "absent", "ambiguous", "ambiguous",
    ]
    assert rows[1]["lead_alid"] == rows[2]["alid"] and rows[1]["lead_alid"] != ""
    assert float(rows[1]["r"]) == pytest.approx(-408 / 511) and rows[0]["r"] == ""
    named = layout_release.provenance
    assert rows[1]["ld_store"] == f"{named['name']} r2={named['r2']!r} kb={layout_release.kb}"


def test_clump_with_an_ld_store_computes_every_column_row_for_row(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811 -- the imported fixture
) -> None:
    status, rows, _ = run(
        str(layout_release.path), "--analysis", ANALYSIS, "--clump", "--ld-store", str(LD_STORE),
        "--r2", "0.5", "--kb", "5000",
    )
    assert status == 0
    expected = _clumped_expected(layout_release.path, ld_store=LD_STORE, r2=0.5, kb=5000)
    _same(rows, expected)
    assert {r["source"] for r in rows} == {"computed"}
    assert rows[1]["ld_store"].endswith(" r2=0.5 kb=5000")


def test_the_same_window_prints_alike_stored_and_computed(
    run: Run, layout_release: ClumpedFixture,  # noqa: F811 -- the imported fixture
) -> None:
    window = layout_release.kb
    _, stored, _ = run(str(layout_release.path), "--analysis", ANALYSIS, "--clump")
    _, computed, _ = run(
        str(layout_release.path), "--analysis", ANALYSIS, "--clump",
        "--ld-store", str(LD_STORE), "--kb", str(window),
    )
    assert stored[1]["ld_store"].endswith(f" kb={window}")
    assert computed[1]["ld_store"].endswith(f" kb={window}")


def test_clump_without_stored_clumps_or_an_ld_store_is_refused(
    run: Run, tmp_path: Path
) -> None:
    fixture = _clumped_release(tmp_path, "dense", CLUMPS_KB)
    remove_stored_clumps(fixture.path, hybrid=False)
    status, rows, err = run(str(fixture.path), "--analysis", ANALYSIS, "--clump")
    assert (status, rows) == (3, [])
    assert err.startswith("ogquery: ") and "LD Store" in err
    # and with one, the Clumps are computed
    status, rows, _ = run(
        str(fixture.path), "--analysis", ANALYSIS, "--clump", "--ld-store", str(LD_STORE)
    )
    assert status == 0 and {r["source"] for r in rows} == {"computed"}


def test_refusals_exit_3_and_usage_errors_2_with_the_message(run: Run) -> None:
    path = RELEASES / "dense_observed"
    analysis = _first_analysis(path)
    for argv, code, text in (
        ((str(path), "--analysis", analysis, "--threshold", "1e-3"), 3,
         "not a stored top-hit tier"),
        ((str(path), "--analysis", "no-such-analysis"), 3, "no-such-analysis"),
        ((str(path / "nowhere"), "--analysis", analysis), 3, "nowhere"),
        ((str(path), "--analysis", analysis, "--ld-store", str(LD_STORE)), 2, "--clump"),
        ((str(path), "--analysis", analysis, "--ld-store", ""), 2, "--clump"),
        ((str(path), "--analysis", analysis, "--clump", "--ld-store", ""), 3, "no LD Store"),
    ):  # fmt: skip
        status, rows, err = run(*argv)
        assert (status, rows) == (code, []), argv
        assert err.startswith("ogquery") and text in err, (argv, err)


def test_a_format_this_build_cannot_read_exits_3(run: Run, tmp_path: Path) -> None:
    path = Path(shutil.copytree(RELEASES / "dense_observed", tmp_path / "future"))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    (path / "manifest.json").write_text(
        json.dumps({**manifest, "format_version": "9.9.9"}), encoding="utf-8"
    )
    status, rows, err = run(str(path), "--analysis", "a")
    assert (status, rows) == (3, []) and err.startswith("ogquery: ") and "9.9.9" in err


def test_a_0_2_release_with_no_table_reader_exits_3(run: Run, tmp_path: Path) -> None:
    path = copy_as_0_2(RELEASES / "dense_observed", tmp_path, "0.2.3")
    status, rows, err = run(str(path), "--analysis", "a")
    assert (status, rows) == (3, []) and "ogdb rewrite-release" in err


def test_a_malformed_manifest_exits_3(run: Run, tmp_path: Path) -> None:
    path = Path(shutil.copytree(RELEASES / "dense_observed", tmp_path / "broken"))
    (path / "manifest.json").write_text("{not json", encoding="utf-8")
    status, rows, err = run(str(path), "--analysis", "a")
    assert (status, rows) == (3, []) and err.startswith("ogquery: cannot open ")


def test_an_ld_store_of_another_cpra_form_exits_3(run: Run, tmp_path: Path) -> None:
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    store = cpra_store(tmp_path / "cpra-ld", form=cpra_entry("0" * 64))
    status, rows, err = run(
        str(path), "--analysis", _first_analysis(path), "--clump", "--ld-store", str(store)
    )
    assert (status, rows) == (3, []) and err.startswith("ogquery: ")


def test_a_manifest_without_its_encoding_block_exits_3(run: Run, tmp_path: Path) -> None:
    path = Path(shutil.copytree(RELEASES / "dense_observed", tmp_path / "unencoded"))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    del manifest["encoding"]
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    status, rows, err = run(str(path), "--analysis", "a")
    assert (status, rows) == (3, []) and err.startswith("ogquery: ") and "encoding" in err


def test_a_keyerror_from_building_the_query_is_not_a_refusal(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: object) -> None:
        raise KeyError("planted")

    monkeypatch.setattr(ogquery.release.StoreRelease, "query", fail)
    status, rows, err = run(str(RELEASES / "dense_observed"), "--analysis", "a")
    assert (status, rows) == (INTERNAL_ERROR, []) and "a bug" in err and "planted" in err


def test_an_oserror_while_querying_is_not_a_refusal(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object, **__: object) -> None:
        raise OSError("disk fault")

    monkeypatch.setattr(ogquery.top_hits_cli, "top_hit_rows", fail)
    status, rows, err = run(str(RELEASES / "dense_observed"), "--analysis", "a")
    assert (status, rows) == (INTERNAL_ERROR, []) and "a bug" in err and "disk fault" in err


def test_the_threshold_is_passed_only_when_given(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, object]] = []
    real = ogquery.facade._StoreQueryBase.top_hits

    def spy(self: object, **kwargs: object) -> object:
        seen.append(kwargs)
        return real(self, **kwargs)  # type: ignore[call-overload, arg-type]

    monkeypatch.setattr(ogquery.facade._StoreQueryBase, "top_hits", spy)
    path = str(RELEASES / "dense_observed")
    assert run(path, "--analysis", "a")[0] == 0
    assert run(path, "--analysis", "a", "--threshold", "5e-6")[0] == 0
    assert ["threshold" in kwargs for kwargs in seen] == [False, True]


def test_the_output_is_accepted_unchanged_by_ld_clump(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On the LD Test Store, whose chromosome 21 the bundle's variants are named on. The clumped
    fixtures name one indel in both spellings, which `ld clump` refuses as two lines naming one
    variant, so a bundle release is used."""
    path = RELEASES / "dense_observed"
    assert main(["top-hits", str(path), "--analysis", _first_analysis(path)]) == 0
    hits = tmp_path / "hits.tsv"
    hits.write_text(capsys.readouterr().out, encoding="utf-8")
    prefix = tmp_path / "out"
    argv = ["ld", "clump", str(LD_STORE), str(hits), str(prefix), "--r2", "0.5", "--kb", "5000"]
    assert main(argv) == 0
    assert sorted(p.name for p in tmp_path.glob("out*")) == [
        f"out.{kind}.tsv" for kind in ("absent", "clumped", "leads", "unclumped")
    ]
    written = sum(
        len((tmp_path / f"out.{kind}.tsv").read_text(encoding="utf-8").splitlines()) - 1
        for kind in ("absent", "clumped", "unclumped")
    )
    assert written == len(hits.read_text(encoding="utf-8").splitlines()) - 1 > 0


def test_a_key_the_ld_store_holds_reversed_exits_3_naming_the_refusal(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, built: Path,  # noqa: F811 -- the fixture
) -> None:
    """`ReversedSnv` is a `VariantNormalisationError`, not a `Refusal`: it exits 3 like the rest,
    not with a traceback (opengwas/ogquery#37, final review)."""
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    count = len(cpras(path))
    positions = [26_000_772 + index for index in range(count)]
    keys = [f"21:{position}:A:T" for position in positions]
    keys[0] = "21:26000772:C:A"  # the LD Store holds 21:26000772:A:C
    write_alid_sidecar(path, keys, filenames=CPRA_SIDECAR_FILENAMES)
    write_position_sidecar(path, ["21"] * count, positions, chromosome_key=None)
    status = main([
        "top-hits", str(path), "--analysis", "a", "--clump", "--ld-store", str(built),
        "--r2", "0.1", "--kb", "1000",
    ])
    captured = capsys.readouterr()
    assert status == 3 and captured.out == ""
    assert captured.err.startswith("ogquery: ") and "21:26000772" in captured.err
