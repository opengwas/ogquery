"""`ogquery top-hits -s STORE [ANALYSIS...]`: Clump Leads by default, from stored Clumps
(opengwas/ogquery#50; ADR 0005, decisions 21-23 and the amendment).

`native_clumped` is a 0.4.0 Store with stored Clumps and CPRA identity, whose lead identity is
asserted as literals. The #419 fixtures (0.3.0, by ALID) serve the refusals and the layouts.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import zarr
from _native_fixture import LEAD, MEMBER, native_clumped
from contract_reader import BUNDLES, RELEASES
from format_0_2 import copy_as_0_2
from format_0_4 import _add_n_plane, _cells_of, copy_as_0_4, source_n
from release_edits import copy_release, manifest_encoding, set_analysis
from store_reads import store_reads
from test_clumped_top_hit_query import (  # noqa: F401 -- the fixtures, used by name
    ANALYSIS,
    ClumpedFixture,
    Prepared,
    _clumped_release,
    layout_release,
    prepared,
    remove_stored_clumps,
)

import ogquery.cli.top_hits
from ogquery.cli import INTERNAL_ERROR, main
from ogquery.encoding.codec import InvalidSampleSizeCode
from ogquery.release import open_release
from ogquery.render import TOP_HIT_COLUMNS
from ogquery.stats import z_critical
from ogquery.top_hits import CLUMPS_KB

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

Run = Callable[..., tuple[int, list[dict[str, str]], str]]

HEADER = (
    "store_id analysis_id analysis_label rsid chromosome position cpra ref alt z se beta p "
    "log10_p eaf n n_basis r2_pred effective_n association_status lead_cpra r_with_lead "
    "n_in_clump ld_store"
).split()


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str]) -> Run:
    def go(*argv: str) -> tuple[int, list[dict[str, str]], str]:
        status = main(["top-hits", *argv])
        captured = capsys.readouterr()
        rows = list(csv.DictReader(io.StringIO(captured.out), delimiter="\t"))
        return status, rows, captured.err

    return go


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Read only: both Analyses clumped, `a` holding the pair and `b` four absent hits."""
    return native_clumped(tmp_path_factory.mktemp("native"))


@pytest.fixture(scope="module")
def partial(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Read only: `a` clumped and `b`, with no Assigned Ancestry, holding no Clumps."""
    return native_clumped(tmp_path_factory.mktemp("partial"), second_clumped=False)


def test_the_header_is_the_association_schema_and_four_columns() -> None:
    assert list(TOP_HIT_COLUMNS) == HEADER


def test_the_default_is_the_clump_leads_and_the_hits_no_clump_holds(run: Run, native: Path) -> None:
    status, rows, err = run("-s", str(native), "a")
    assert (status, err) == (0, "")
    assert list(rows[0]) == HEADER
    assert [(r["cpra"], r["z"]) for r in rows] == [
        (LEAD, "-11.0"),
        ("21:26027734:A:T", "8.0"),
        ("21:26027834:A:T", "8.0"),
        ("21:26027934:A:T", "8.0"),
        ("21:26028034:A:T", "8.0"),
    ]  # no MEMBER; the four hits the LD Store lacks stay
    lead = rows[0]
    assert (lead["store_id"], lead["lead_cpra"], lead["r_with_lead"], lead["n_in_clump"]) == (
        "s",
        LEAD,
        "1.0",
        "2",
    )
    assert lead["ld_store"] == "cpra-test r2=0.25 kb=10000"
    assert {rows[1][c] for c in ("lead_cpra", "r_with_lead", "n_in_clump", "ld_store")} == {"NA"}


def test_unclumped_is_every_hit_with_its_lead(run: Run, native: Path) -> None:
    status, rows, _ = run("-s", str(native), "a", "--unclumped")
    assert status == 0 and len(rows) == 6
    member = rows[0]
    assert (member["cpra"], member["lead_cpra"], member["n_in_clump"]) == (MEMBER, LEAD, "2")
    assert float(member["r_with_lead"]) == pytest.approx(-408 / 511)
    assert rows[1]["lead_cpra"] == LEAD and rows[2]["lead_cpra"] == "NA"


def test_a_stricter_threshold_recounts_the_clump(run: Run, native: Path) -> None:
    status, rows, _ = run("-s", str(native), "a", "--threshold", "1e-17")
    assert status == 0 and [r["cpra"] for r in rows] == [LEAD]  # z 8 is p 1.2e-15
    assert rows[0]["n_in_clump"] == "1"  # MEMBER no longer passes


@pytest.mark.parametrize(("nudge", "members"), [(-1, "1"), (1, "2")])
def test_the_threshold_is_exact_at_the_boundary(
    run: Run,
    native: Path,
    tmp_path: Path,
    nudge: int,
    members: str,
) -> None:
    """MEMBER's float32 z one step either side of the cutoff for p <= 1e-10: p of
    1.000001e-10 does not pass, 0.99999e-10 does."""
    path = Path(shutil.copytree(native, tmp_path / "boundary"))
    cutoff = z_critical(1e-10)
    z = np.float32(cutoff)
    toward = np.float32(np.inf if nudge > 0 else 0)
    while (float(z) >= cutoff) != (nudge > 0):
        z = np.nextafter(z, toward)
    tier = zarr.open_group(path / "data.zarr", mode="r+")["top_hits/p_5e_08/z"]
    tier[0] = z
    status, rows, _ = run("-s", str(path), "a", "--threshold", "1e-10")
    assert status == 0 and rows[0]["cpra"] == LEAD and rows[0]["n_in_clump"] == members


def test_between_tiers_the_rows_are_the_covering_tiers_and_the_leads_the_stored_clumps(
    run: Run, native: Path, tmp_path: Path,
) -> None:
    """5.4e-8 is answered from the 5e-6 tier: a hit with p 5.2e-8 is there (and not in the 5e-8
    tier), and its row is read from that tier, while the leads come from the stored Clumps."""
    path = Path(shutil.copytree(native, tmp_path / "between"))
    z = np.float32(z_critical(5.2e-8))
    assert z_critical(5.4e-8) <= float(z) < z_critical(5e-8)
    zarr.open_group(path / "data.zarr", mode="r+")["top_hits/p_5e_06/z"][2] = z
    status, rows, _ = run("-s", str(path), "a", "--unclumped", "--threshold", "5.4e-8")
    assert status == 0 and [r["z"] for r in rows] == [
        "8.0", "8.0", repr(float(z)), "8.0", "8.0", "8.0",
    ]  # the 5.2e-8 hit kept, as the tier holds it
    assert [r["lead_cpra"] for r in rows] == [LEAD, LEAD, "NA", "NA", "NA", "NA"]
    status, rows, err = run("-s", str(path), "a", "--threshold", "5.4e-8")
    assert (status, rows) == (3, []) and "--unclumped" in err
    _, at_stored, _ = run("-s", str(path), "a", "--unclumped")
    assert [r["z"] for r in at_stored][2] == "8.0"  # the 5e-8 tier's own row


def test_unclumped_at_a_looser_threshold_reads_the_stored_clumps_it_holds(
    run: Run,
    native: Path,
) -> None:
    status, rows, _ = run("-s", str(native), "a", "--unclumped", "--threshold", "5e-6")
    assert status == 0 and rows[0]["lead_cpra"] == LEAD and rows[2]["lead_cpra"] == "NA"


def test_several_analyses_as_arguments_or_a_file(run: Run, native: Path, tmp_path: Path) -> None:
    status, listed, _ = run("-s", str(native), "b", "a")
    names = tmp_path / "analyses.tsv"
    names.write_text("analysis_id\nb\na\n", encoding="utf-8")
    _, filed, _ = run("-s", str(native), "--analyses-from", str(names))
    _, every, _ = run("-s", str(native))
    assert status == 0 and listed == filed == every
    assert [r["analysis_id"] for r in listed].count("a") == 5
    assert [r["analysis_id"] for r in listed].count("b") == 6  # none of them in a clump


def test_an_analysis_without_clumps_hides_no_other_analysis(
    run: Run,
    partial: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, rows, err = run("-s", str(partial))  # none named: `b` is skipped, with a line
    assert (
        status == 0 and {r["analysis_id"] for r in rows} == {"a"} and rows[0]["lead_cpra"] == LEAD
    )
    assert err == "ogquery: skipped 1 Analyses with no stored Clumps: b\n"
    status, rows, err = run("-s", str(partial), "a", "b")  # named: refused by name
    assert (status, rows) == (3, []) and "b" in err and "--unclumped" in err and "clump" in err
    status, rows, _ = run("-s", str(partial), "--unclumped")  # NA only on `b`'s rows
    assert status == 0
    assert {r["lead_cpra"] for r in rows if r["analysis_id"] == "b"} == {"NA"}
    assert [r["lead_cpra"] for r in rows if r["analysis_id"] == "a"][:2] == [LEAD, LEAD]


def test_an_empty_analyses_file_is_refused_not_read_as_every_analysis(
    run: Run,
    native: Path,
    tmp_path: Path,
) -> None:
    names = tmp_path / "none.tsv"
    names.write_text("analysis_id\n", encoding="utf-8")
    status, rows, err = run("-s", str(native), "--analyses-from", str(names))
    assert (status, rows) == (3, []) and "no Analysis IDs" in err
    status, rows, err = run("-s", str(native), "a", "--analyses-from", str(names))
    assert (status, rows) == (3, []) and "no Analysis IDs" in err  # not "a" alone


def test_formats_go_through_the_renderer(
    native: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["top-hits", "-s", str(native), "a", "--format", "json"]) == 0
    first = json.loads(capsys.readouterr().out.splitlines()[0])
    assert list(first) == HEADER and first["lead_cpra"] == LEAD


def test_a_native_store_asked_the_old_way_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["top-hits", "-s", "x", "--clump"])
    assert stopped.value.code == 2


def test_a_looser_threshold_is_refused_naming_unclumped_and_clump(
    run: Run,
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, err = run("-s", str(layout_release.path), ANALYSIS, "--threshold", "5e-6")
    assert (status, rows) == (3, []) and "--unclumped" in err and "clump" in err


def test_above_the_highest_tier_the_clumped_default_names_the_tiers(
    run: Run,
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    status, rows, err = run("-s", str(layout_release.path), ANALYSIS, "--threshold", "1e-3")
    assert (status, rows) == (3, [])
    if layout_release.layout != "ragged":  # a Ragged Store has no tiers to name: it scans
        assert "5e-08, 5e-06, 0.0005" in err


def test_a_store_with_no_clumps_is_refused_but_answers_unclumped(
    run: Run,
    tmp_path: Path,
) -> None:
    fixture = _clumped_release(tmp_path, "dense", CLUMPS_KB)
    remove_stored_clumps(fixture.path, hybrid=False)
    status, rows, err = run("-s", str(fixture.path), ANALYSIS)
    assert (status, rows) == (3, []) and "--unclumped" in err
    status, rows, _ = run("-s", str(fixture.path), ANALYSIS, "--unclumped")
    assert status == 0 and len(rows) == 6
    assert {r["lead_cpra"] for r in rows} == {"NA"}


def test_above_the_highest_tier_dense_and_hybrid_refuse_naming_the_tiers(
    run: Run,
    layout_release: ClumpedFixture,  # noqa: F811
) -> None:
    if layout_release.layout == "ragged":
        return
    argv = ("-s", str(layout_release.path), ANALYSIS, "--unclumped", "--threshold", "1e-3")
    status, rows, err = run(*argv)
    assert (status, rows) == (3, []) and "5e-08, 5e-06, 0.0005" in err


def test_a_ragged_store_above_its_highest_tier_scans_as_the_library_does(
    run: Run,
    tmp_path: Path,
) -> None:
    path = copy_as_0_4(RELEASES / "ragged_observed", tmp_path)
    analysis = _first_analysis(path)
    status, rows, err = run("-s", str(path), analysis, "--unclumped", "--threshold", "1e-1")
    with open_release(path).query() as query:
        want = [
            r["cpra"] for r in query.resolve(query.top_hits(analysis_id=analysis, threshold=1e-1))
        ]
    assert (status, err) == (0, "") and [r["cpra"] for r in rows] == want != []
    assert {r["lead_cpra"] for r in rows} == {"NA"}  # a Ragged Store holds no Clumps


def _first_analysis(path: Path) -> str:
    with open_release(path).query() as query:
        return str(query.analyses_table()[0]["analysis_id"])


def test_a_store_of_the_wrong_kind_a_missing_store_and_a_bad_format_exit_3(
    run: Run,
    tmp_path: Path,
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


COMPLETED = BUNDLES["0.4.0"] / "releases"


def _imputed_top_hit(tmp_path: Path, *, reference_n: str) -> Path:
    """A copy of the 0.4.0 `dense_completed` with a 5e-8 Top Hit of `a` that leads no clump
    made imputed: code 200 in the grid's score plane and in every tier holding it, and the
    stored Clumps' `imputed` marker; `a` recording `reference_n`."""
    release = copy_release(COMPLETED / "dense_completed", tmp_path)
    root = zarr.open_group(str(release / "data.zarr"), mode="r+")
    tightest = root["top_hits/p_5e_08"]
    lead = tightest["clumps/default/lead"]
    leads = np.asarray(lead[:])
    row = int(np.flatnonzero((np.asarray(tightest["analysis_index"][:]) == 0) & (leads == -1))[0])
    lead[row] = -2
    variant = int(tightest["variant_index"][row])
    for tier in ("p_5e_04", "p_5e_06", "p_5e_08"):
        group = root[f"top_hits/{tier}"]
        at = (np.asarray(group["variant_index"][:]) == variant) & (
            np.asarray(group["analysis_index"][:]) == 0
        )
        group["r2_pred"][int(np.flatnonzero(at)[0])] = 200
    root["r2_pred"][variant, 0] = 200
    set_analysis(release, "a", completion_reference_n=reference_n)
    return release


def _flags(clump: bool) -> list[str]:
    """The stored Clumps' answer (the default), or every hit (`--unclumped`)."""
    return [] if clump else ["--unclumped"]


def _refused_alone(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """`top-hits` exits 3 with one stderr line and nothing on stdout, not even a header."""
    status = main(["top-hits", *argv])
    captured = capsys.readouterr()
    assert (status, captured.out) == (3, "")
    assert captured.err.startswith("ogquery: ") and captured.err.count("\n") == 1, captured.err
    return captured.err


@pytest.mark.parametrize("clump", [False, True], ids=["plain", "clumped"])
def test_an_imputed_top_hit_with_no_reference_n_exits_3(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, clump: bool
) -> None:
    """`MissingSampleSize` on a returned Top Hit is a refusal like any other: exit 3, the
    library's message on one stderr line, no partial TSV (final review of PR #72). With the
    reference N recorded the same hit is written, under the columns `top-hits` writes."""
    valid = _imputed_top_hit(tmp_path / "valid", reference_n="10000")
    assert main(["top-hits", "-s", str(valid), "a", *_flags(clump)]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert rows and list(rows[0]) == HEADER
    imputed = [r for r in rows if r["association_status"] == "imputed"]
    assert any(float(r["effective_n"]) == pytest.approx(10_000 * 200 / 254) for r in imputed)
    blank = _imputed_top_hit(tmp_path / "blank", reference_n="")
    err = _refused_alone(capsys, "-s", str(blank), "a", *_flags(clump))
    assert "(a, completion_reference_n '')" in err


def _bogus_scope(release: Path) -> None:
    set_analysis(release, "a", sample_size_scope="bogus")


def _ragged_n_grid(release: Path) -> None:
    manifest_encoding(
        release / "manifest.json",
        lambda e: e.update(n_grid={"kind": "uint32", "analysis_index": [1]}),
    )


@pytest.mark.parametrize(
    ("name", "declare", "named"),
    [
        ("dense_completed", _bogus_scope, "sample_size_scope 'bogus'"),
        ("hybrid_observed", _bogus_scope, "sample_size_scope 'bogus'"),
        ("ragged_observed", _ragged_n_grid, "encoding.n_grid"),
    ],
    ids=["dense-scope", "hybrid-scope", "ragged-grid"],
)
@pytest.mark.parametrize("clump", [False, True], ids=["plain", "clumped"])
def test_a_release_whose_declarations_its_query_refuses_exits_3(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    name: str,
    declare: Callable[[Path], None],
    named: str,
    clump: bool,
) -> None:
    """A release `open_release` reads but whose query refuses its declarations when it opens
    (spec §6a, §8) exits 3 naming it, as a release `open_release` refuses does."""
    release = copy_release(COMPLETED / name, tmp_path)
    declare(release)
    err = _refused_alone(capsys, "-s", str(release), "b", *_flags(clump))
    assert err.startswith(f"ogquery: cannot open {release}: ") and named in err, err


def _null_n_grid(release: Path) -> None:
    """The Dense manifest's (a Hybrid's Dense Component's) `n_grid` declared `null`."""
    dense = release / "dense" if (release / "dense").is_dir() else release
    manifest_encoding(dense / "manifest.json", lambda e: e.update(n_grid=None))


def _null_n_plane(release: Path) -> None:
    """A Hybrid's root `n` plane declared `null`."""
    manifest_encoding(release / "manifest.json", lambda e: e.update(n=None))


def _kindless_n_grid(release: Path) -> None:
    """The Dense manifest's (a Hybrid's Dense Component's) `n_grid` declared with no `kind`."""
    dense = release / "dense" if (release / "dense").is_dir() else release
    manifest_encoding(dense / "manifest.json", lambda e: e["n_grid"].pop("kind"))


def _kindless_n_plane(release: Path) -> None:
    """A Hybrid's root `n` plane declared `{}`: an n plan with no `kind`."""
    manifest_encoding(release / "manifest.json", lambda e: e.update(n={}))


@pytest.mark.parametrize(
    ("name", "declare", "named"),
    [
        ("dense_completed", _null_n_grid, "n_grid"),
        ("hybrid_completed", _null_n_grid, "n_grid"),
        ("hybrid_completed", _null_n_plane, "encoding.n"),
        ("hybrid_completed", _kindless_n_grid, "n_grid"),
        ("hybrid_completed", _kindless_n_plane, "encoding.n"),
    ],
    ids=["dense-grid", "hybrid-grid", "hybrid-plane", "kindless-grid", "kindless-plane"],
)
@pytest.mark.parametrize("clump", [False, True], ids=["plain", "clumped"])
def test_n_metadata_declared_null_exits_3(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    name: str,
    declare: Callable[[Path], None],
    named: str,
    clump: bool,
) -> None:
    """An `n_grid` or `n` declared `null`, or with no `kind`, is no N plan (spec §6a): `top-hits`
    refuses the release when it opens, on one stderr line naming it, rather than a traceback
    (final review of PR #72; review of b4a74f3)."""
    release = copy_release(COMPLETED / name, tmp_path)
    declare(release)
    err = _refused_alone(capsys, "-s", str(release), "b", *_flags(clump))
    assert err.startswith(f"ogquery: cannot open {release}: ") and named in err, err


def _zero_n_codes(release: Path) -> None:
    """Every stored N code of the release (its Dense grid, and a Hybrid's Overflow plane and
    its by-variant copy) made 0, which no valid release holds (spec §6a)."""
    for array in ("data.zarr/n", "dense/data.zarr/n", "data.zarr/ragged/n",
                  "data.zarr/ragged/by_variant/n"):
        if (release / array).is_dir():
            codes = zarr.open_array(str(release / array), mode="r+")
            stored = np.asarray(codes[...])
            stored[stored != np.iinfo(np.uint32).max] = 0
            codes[...] = stored


@pytest.mark.parametrize("name", ["dense_completed", "hybrid_completed"])
@pytest.mark.parametrize("clump", [False, True], ids=["plain", "clumped"])
def test_a_stored_n_code_0_exits_3(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, name: str, clump: bool
) -> None:
    """A returned Top Hit whose stored N code is 0 is refused, naming the code, on one stderr
    line with no partial TSV (final review of PR #72); the release's other Analyses, which
    read no N array, still answer, and so does the intact copy, with the stored N."""
    flags = _flags(clump)
    intact = copy_release(COMPLETED / name, tmp_path / "intact")
    assert main(["top-hits", "-s", str(intact), "b", *flags]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert [(r["n"], r["n_basis"]) for r in rows] == [("9200", "stored")] * 2
    release = copy_release(COMPLETED / name, tmp_path / "zeroed")
    _zero_n_codes(release)
    err = _refused_alone(capsys, "-s", str(release), "b", *flags)
    assert "n code 0" in err, err
    assert main(["top-hits", "-s", str(release), "a", *flags]) == 0
    assert capsys.readouterr().err == ""


def _member_of_b(tmp_path: Path, *, zero: str) -> Path:
    """A copy of the 0.4.0 `dense_completed` whose flagged Analysis `b` holds one stored clump
    of two at 5e-8: its hit at variant 144 (z -6.4) made a member of its lead at variant 27
    (z 8.0), r 300/511, and the stored N code of the `zero` one (`member` or `lead`) made 0,
    which no valid release holds (spec §6a)."""
    release = copy_release(COMPLETED / "dense_completed", tmp_path)
    root = zarr.open_group(str(release / "data.zarr"), mode="r+")
    tier = root["top_hits/p_5e_08"]
    rows = np.asarray(tier["analysis_index"][:])
    variants = np.asarray(tier["variant_index"][:])
    member = int(np.flatnonzero((rows == 1) & (variants == 144))[0])
    lead = tier["clumps/default/lead"]
    lead[member] = 0  # the Analysis's first hit, variant 27
    tier["clumps/default/r"][member] = 300
    codes = np.asarray(root["n"][:])
    variant = 144 if zero == "member" else 27
    assert codes[variant, 0] != np.iinfo(np.uint32).max
    codes[variant, 0] = 0
    root["n"][...] = codes
    return release


def test_a_member_the_clumped_default_does_not_print_cannot_refuse_its_lead(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The clumped default prints the lead and drops its member, counting it in `n_in_clump`:
    a stored N code of 0 on the member alone no longer refuses the lead, whose `n` is read as
    stored. Where the member is printed (`--unclumped`), or the code is the lead's, it is
    refused: exit 3, one stderr line, nothing on stdout (review of 0f0d653)."""
    release = _member_of_b(tmp_path / "member", zero="member")
    assert main(["top-hits", "-s", str(release), "b", "--format", "tsv"]) == 0
    captured = capsys.readouterr()
    rows = list(csv.DictReader(io.StringIO(captured.out), delimiter="\t"))
    assert captured.err == ""
    # The oracle: the unaltered release's raw stored code at the lead, variant 27, in `b`'s
    # column of the N grid (`n_grid.analysis_index` [1]).
    stored = zarr.open_array(str(COMPLETED / "dense_completed" / "data.zarr" / "n"), mode="r")
    assert [(r["cpra"], r["n"], r["n_basis"], r["n_in_clump"]) for r in rows] == [
        (rows[0]["lead_cpra"], str(int(stored[27, 0])), "stored", "2")
    ]
    err = _refused_alone(capsys, "-s", str(release), "b", "--unclumped")
    assert "n code 0" in err
    lead_zeroed = _member_of_b(tmp_path / "lead", zero="lead")
    err = _refused_alone(capsys, "-s", str(lead_zeroed), "b")
    assert "n code 0" in err


def _ragged_member_of_a(tmp_path: Path, *, zero: str | None) -> Path:
    """A copy of the 0.4.0 `ragged_completed`, whose stored Clumps hold Analysis `a`'s hit at
    variant 29 (z -7.5) as the one member of its lead at variant 27 (z 9.0), given the completed
    Ragged fixture's N plane (`format_0_4._add_n_plane`: `source_n` on every observed cell),
    and the stored N code of the `zero` one (`member` or `lead`; None for neither) made 0 in the
    sequence and its by-variant copy, which no valid release holds (spec §6a)."""
    release = copy_release(COMPLETED / "ragged_completed", tmp_path)
    _add_n_plane(release)
    if zero is not None:
        variant = {"member": 29, "lead": 27}[zero]
        ragged = zarr.open_group(str(release / "data.zarr" / "ragged"), mode="r+")
        for group in (ragged, ragged["by_variant"]):
            variants, analyses = _cells_of(group, group["n"])
            at = int(np.flatnonzero((variants == variant) & (analyses == 0))[0])
            assert group["n"][at] == source_n(variant, 0)
            group["n"][at] = 0
    return release


def test_a_hidden_ragged_member_cannot_refuse_its_lead(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A Ragged Store reads its Top Hits' N for the rows it returns, as a Dense or Hybrid one
    does: the clumped default prints the same rows whether or not a member it drops holds an N
    code of 0, the lead's `n` the count stored for it and the member counted in `n_in_clump`,
    and a stricter threshold that cuts the member answers too. Where the damaged row is
    returned (`--unclumped`, `clump=True`, or the code is the lead's) it is refused: exit 3,
    one stderr line, nothing on stdout (review of b4a74f3)."""
    intact = _ragged_member_of_a(tmp_path / "intact", zero=None)
    assert main(["top-hits", "-s", str(intact), "a"]) == 0
    want = capsys.readouterr().out
    release = _ragged_member_of_a(tmp_path / "member", zero="member")
    assert main(["top-hits", "-s", str(release), "a"]) == 0
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (want, "")
    rows = list(csv.DictReader(io.StringIO(captured.out), delimiter="\t"))
    assert len(rows) == 5 and rows[0]["cpra"] == rows[0]["lead_cpra"]
    assert (rows[0]["n"], rows[0]["n_basis"], rows[0]["n_in_clump"]) == (
        str(source_n(27, 0)), "NA", "2",
    )
    with open_release(release).query() as query:
        cut = query.top_hits(analysis_id="a", threshold=1e-15)  # z 9.0 passes, -7.5 does not
        assert (cut.variant_index.tolist(), cut.n.tolist()) == ([27], [source_n(27, 0)])
        with pytest.raises(InvalidSampleSizeCode):
            query.top_hits(analysis_id="a", clump=True)  # the library returns its members
    assert "n code 0" in _refused_alone(capsys, "-s", str(release), "a", "--unclumped")
    lead_zeroed = _ragged_member_of_a(tmp_path / "lead", zero="lead")
    assert "n code 0" in _refused_alone(capsys, "-s", str(lead_zeroed), "a")


#: A chunk of an array named `n` (a Dense grid, a Ragged plane or its by-variant copy), not
#: its metadata (`test_n_dense_hybrid._N_CHUNK`).
_N_CHUNK = re.compile(r"(^|/)n/(?!(zarr\.json|\.zarray|\.zattrs|\.zgroup)$)")


@pytest.mark.parametrize(
    ("name", "analysis"),
    [("dense_completed", "b"), ("hybrid_completed", "b"), ("ragged_completed", "a")],
)
def test_the_unclumped_hits_lead_labels_read_no_n(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    name: str,
    analysis: str,
) -> None:
    """`--unclumped` reads the N chunks of the hits it prints and no more: the stored Clumps'
    lead labels it joins to them are taken from rows nothing is derived from, so they read no
    N of their own. The reads are counted on the store (`store_reads`), against the library's
    plain answer of the same hits (review of b4a74f3)."""
    if name == "ragged_completed":
        release = _ragged_member_of_a(tmp_path, zero=None)
    else:
        release = copy_release(COMPLETED / name, tmp_path)
    reads = store_reads(monkeypatch, _N_CHUNK.search)
    with open_release(release).query() as query:
        plain = query.top_hits(analysis_ids=[analysis])
    wanted = list(reads)
    reads.clear()
    assert main(["top-hits", "-s", str(release), analysis, "--unclumped"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert len(rows) == plain.count and any(r["lead_cpra"] != "NA" for r in rows)
    assert wanted and sorted(reads) == sorted(wanted)


def test_a_bug_after_opening_is_not_a_refusal(
    run: Run,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: object, **__: object) -> None:
        raise OSError("disk fault")

    monkeypatch.setattr(ogquery.cli.top_hits, "top_hit_rows", fail)
    status, rows, err = run("-s", str(RELEASES / "dense_observed"), "--unclumped")
    assert (status, rows) == (INTERNAL_ERROR, []) and "disk fault" in err


def test_a_ragged_store_with_stored_clumps_reads_them_for_the_clumped_default(
    run: Run, tmp_path: Path
) -> None:
    """Stored Clumps, not the layout, decide whether the clumped default answers (#54): a
    Ragged Store's are read. This 0.3.0 fixture names its variants by ALID, so its leads have
    no CPRA to print, and that is what refuses it, not its layout."""
    path = _clumped_release(tmp_path, "ragged", CLUMPS_KB).path
    status, rows, err = run("-s", str(path), ANALYSIS)
    assert (status, rows) == (3, []) and "lead_cpra" in err and "Ragged" not in err


def test_without_s_a_store_with_no_stored_clumps_is_skipped(
    run: Run, tmp_path: Path
) -> None:
    """With no `-s`, the clumped default skips a Store that stores no Clumps, one stderr line
    naming it, before printing anything for it; named with `-s`, it is refused (#54)."""
    from ogquery.catalog.build import build_catalog

    clumped = native_clumped(tmp_path / "native")
    root = tmp_path / "root"
    for store_id in ("OGS-90001", "OGS-90002"):
        place = Path(shutil.copytree(clumped, root / store_id / "store.opengwasdb"))
        manifest = json.loads((place / "manifest.json").read_text(encoding="utf-8"))
        (place / "manifest.json").write_text(
            json.dumps({**manifest, "store_id": store_id}), encoding="utf-8"
        )
    remove_stored_clumps(root / "OGS-90001" / "store.opengwasdb", hybrid=False)
    build_catalog(root)
    alone = run("-s", str(root / "OGS-90002" / "store.opengwasdb"))
    assert alone[0] == 0 and alone[1]
    status, rows, err = run("--root", str(root))
    assert (status, rows) == (0, alone[1])
    assert err == (
        "ogquery: skipped 1 Store that cannot answer top-hits: OGS-90001 (no stored Clumps)\n"
    )
    status, rows, err = run("--root", str(root), "-s", "OGS-90001")
    assert (status, rows) == (3, []) and "--unclumped" in err


def test_the_common_fields_are_the_gwas_verbs_rows_exactly(
    capsys: pytest.CaptureFixture[str], native: Path
) -> None:
    """One association projection (decision 18): the same Analysis through `gwas` and through
    `top-hits --unclumped` prints identical common fields in JSON, a missing label and a `.`
    included."""
    assert main(["gwas", "-s", str(native), "a", "--format", "json"]) == 0
    asked = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert main(["top-hits", "-s", str(native), "a", "--unclumped", "--format", "json"]) == 0
    got = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # the fixture's Top Hit tiers hold other values than its data for the lead: compare the fields
    # that name a hit, which the projection owns
    common = [c for c in HEADER[:-4] if c not in ("z", "se", "beta", "p", "log10_p")]
    by_cpra = {row["cpra"]: {k: row[k] for k in common} for row in asked}
    assert len(got) == 6
    assert {row["cpra"]: {k: row[k] for k in common} for row in got} == {
        row["cpra"]: by_cpra[row["cpra"]] for row in got
    }
    assert {row["analysis_label"] for row in got} == {None}  # NA in both, never ""
