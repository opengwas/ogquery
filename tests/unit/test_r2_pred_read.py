"""Reading `r2_pred` from a 0.4.0 Reference-Completed Store (ogquery#35).

Fixtures are the bundle's completed releases rewritten as 0.4.0 with the `r2_pred` score
plane in place of `imputed` (`format_0_4`). The oracle is the stored plane read straight from
Zarr, never through the reader; `effective_n` is `sample_size x code / 254`, the contract's
arithmetic, with the sample sizes the fixture writes into `analyses.tsv` (10,000 and 25,000).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from contract_reader import BUNDLES, RELEASES, open_query
from format_0_4 import cpras, source_n
from release_edits import (
    copy_release,
    cut_row,
    drop_column,
    drop_n,
    record_reference_n,
    set_analysis,
)

import ogquery.associations.record as record
import ogquery.encoding.plan as plan
from ogquery.associations import Associations
from ogquery.encoding.plan import N_MISSING
from ogquery.hybrid import dense_to_shared_path
from ogquery.release import open_release

LAYOUTS = ["dense_completed", "ragged_completed", "hybrid_completed"]
#: A top-hit cell of every layout's fixture, and the code planted on it (`_plant`): the
#: bundle's tiers hold no imputed cell, so one is made, in every copy of the cell.
HIT = {"dense_completed": (50, 1), "hybrid_completed": (50, 1), "ragged_completed": (14, 1)}
PLANTED_CODE = 200
TIERS = ("p_5e_04", "p_5e_06", "p_5e_08")


def _reference_column(release: Path) -> str:
    """The `analyses.tsv` column the release's reference N is recorded in: the completed
    Ragged fixture keeps per-variant N and records `completion_reference_n` (`format_0_4`),
    the Dense and Hybrid ones keep none and were completed at `sample_size`."""
    header = (release / "analyses.tsv").read_text(encoding="utf-8").split("\n")[0]
    return "completion_reference_n" if "completion_reference_n" in header.split("\t") else (
        "sample_size"
    )


def _sizes(release: Path) -> list[float]:
    """Each Analysis's reference N as the release's own `analyses.tsv` records it, read
    straight from the file (`_reference_column`): the Hybrid fixture records `sample_size`
    1,000, the Dense one's blanks are filled by the 0.4.0 builder, and the Ragged one
    records its largest stored N."""
    lines = (release / "analyses.tsv").read_text(encoding="utf-8").split("\n")
    column = lines[0].lstrip("#").split("\t").index(_reference_column(release))
    return [float(line.split("\t")[column]) for line in lines[1:] if line]


def _data(release: Path, layout: str) -> Path:
    return release / ("dense/data.zarr" if layout == "hybrid_completed" else "data.zarr")


def _scores(release: Path, layout: str) -> dict[tuple[int, int], int]:
    """Every imputed cell of the stored primary plane: (component variant, Analysis) -> code."""
    group = zarr.open_group(str(_data(release, layout)), mode="r")
    out: dict[tuple[int, int], int] = {}
    if layout == "ragged_completed":
        ragged = group["ragged"]
        offsets = np.asarray(ragged["offsets"][:])
        variants = np.asarray(ragged["variant_index"][:])
        codes = np.asarray(ragged["r2_pred"][:])
        for analysis in range(len(offsets) - 1):
            for p in range(int(offsets[analysis]), int(offsets[analysis + 1])):
                if codes[p] != 255:
                    out[(int(variants[p]), analysis)] = int(codes[p])
        return out
    codes = np.asarray(group["r2_pred"][:])
    for v, a in np.argwhere(codes != 255):
        out[(int(v), int(a))] = int(codes[v, a])
    return out


def _shared(release: Path, layout: str, variant: int) -> int:
    if layout != "hybrid_completed":
        return variant
    return int(np.load(dense_to_shared_path(release))[variant])


def _plant(release: Path, layout: str) -> tuple[int, int]:
    """Mark the HIT cell imputed with PLANTED_CODE in every stored copy of it, and return it
    as (shared variant, Analysis)."""
    variant, analysis = HIT[layout]
    root = zarr.open_group(str(_data(release, layout)), mode="r+")
    for tier in TIERS:
        group = root["top_hits"][tier]
        rows = np.asarray(group["variant_index"][:])
        cols = np.asarray(group["analysis_index"][:])
        hit = np.flatnonzero((rows == variant) & (cols == analysis))
        assert len(hit) == 1, f"{tier} holds the cell once"
        group["r2_pred"][int(hit[0])] = PLANTED_CODE
    if layout == "ragged_completed":
        ragged = root["ragged"]
        offsets = np.asarray(ragged["offsets"][:])
        span = slice(int(offsets[analysis]), int(offsets[analysis + 1]))
        found = int(np.flatnonzero(np.asarray(ragged["variant_index"][span]) == variant)[0])
        ragged["r2_pred"][span.start + found] = PLANTED_CODE
        ragged["n"][span.start + found] = N_MISSING  # §15.1: an imputed row holds no N
        copy = ragged["by_variant"]
        v_offsets = np.asarray(copy["offsets"][:])
        lo, hi = int(v_offsets[variant]), int(v_offsets[variant + 1])
        where = int(np.flatnonzero(np.asarray(copy["analysis_index"][lo:hi]) == analysis)[0])
        copy["r2_pred"][lo + where] = PLANTED_CODE
        copy["n"][lo + where] = N_MISSING
    else:
        root["r2_pred"][variant, analysis] = PLANTED_CODE
    return _shared(release, layout, variant), analysis


def _by_cell(found: Associations) -> dict[tuple[int, int], dict[str, Any]]:
    return {
        (int(v), int(a)): {
            "status": str(s),
            "r2_pred": float(r),
            "effective_n": float(e),
            "n": None if found.n is None else float(found.n[i]),
        }
        for i, (v, a, s, r, e) in enumerate(
            zip(
                found.variant_index,
                found.analysis_index,
                found["association_status"],
                found["r2_pred"],
                found["effective_n"],
                strict=True,
            )
        )
    }


def _row_of(found: Associations, variant: int, analysis: int) -> int:
    return int(
        np.flatnonzero((found.variant_index == variant) & (found.analysis_index == analysis))[0]
    )


def _statuses(found: Associations) -> dict[tuple[int, int], str]:
    """Each row's Status, never touching the score (so a patched decoder is not asked)."""
    return {
        (int(v), int(a)): str(s)
        for v, a, s in zip(
            found.variant_index, found.analysis_index, found["association_status"], strict=True
        )
    }


@pytest.fixture(params=LAYOUTS)
def completed(request: Any, copy_built_0_4: Callable[[str], Path]) -> tuple[str, Path]:
    return request.param, copy_built_0_4(request.param)


def _expected(release: Path, layout: str) -> dict[tuple[int, int], int]:
    return {
        (_shared(release, layout, v), a): code for (v, a), code in _scores(release, layout).items()
    }


# --- the three paths agree ---------------------------------------------------------------


def test_the_stored_plane_is_the_score_plane_not_the_mask(completed: tuple[str, Path]) -> None:
    layout, release = completed
    names = set(zarr.open_group(str(_data(release, layout)), mode="r").array_keys())
    group = zarr.open_group(str(_data(release, layout)), mode="r")
    if layout == "ragged_completed":
        names = set(group["ragged"].array_keys())
    assert "r2_pred" in names and "imputed" not in names
    assert _scores(release, layout), "the fixture has imputed cells"


def test_an_analysis_reads_its_imputed_rows_with_score_and_effective_n(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    want = _expected(release, layout)
    with open_query(release) as q:
        got: dict[tuple[int, int], dict[str, Any]] = {}
        for row in q.analyses_table().values():
            found = q.analysis(row["analysis_id"])
            assert {"r2_pred", "effective_n"} <= set(found)
            got.update(_by_cell(found))
    imputed = {cell: v for cell, v in got.items() if v["status"] == "imputed"}
    assert set(imputed) == set(want)
    for (variant, analysis), code in want.items():
        cell = imputed[(variant, analysis)]
        assert cell["r2_pred"] == code / 254
        assert cell["effective_n"] == _sizes(release)[analysis] * code / 254
    for cell, v in got.items():
        if v["status"] != "imputed":
            assert np.isnan(v["r2_pred"]) and np.isnan(v["effective_n"]), cell


def test_effective_n_is_stated_from_the_recorded_reference_n(
    completed: tuple[str, Path],
) -> None:
    """opengwasdb#587 (owner ruling of 14 December 2026): a completion scales an Analysis
    that keeps per-variant N to its largest stored N, not its `sample_size`, and records
    that reference N as `completion_reference_n` for every completed Analysis; an imputed
    row's `effective_n` is it times the score. Where the column is absent, the release
    stores no per-variant N here, so both rules give `sample_size`
    (`test_an_analysis_reads_its_imputed_rows_with_score_and_effective_n`)."""
    layout, release = completed
    sizes = _sizes(release)
    want = _expected(release, layout)
    imputed = sorted({analysis for _, analysis in want})
    assert imputed, "fixture: an imputed Analysis"
    # The first imputed Analysis was scaled to 30% of its sample_size; every other records
    # its sample_size, as a completion writes it for an Analysis that keeps no N.
    scaled = imputed[0]
    reference = [n * 3 // 10 if i == scaled else n for i, n in enumerate(sizes)]
    record_reference_n(release, [str(int(n)) for n in reference])
    with open_query(release) as q:
        got: dict[tuple[int, int], dict[str, Any]] = {}
        for row in q.analyses_table().values():
            got.update(_by_cell(q.analysis(row["analysis_id"])))
    for (variant, analysis), code in want.items():
        assert got[(variant, analysis)]["effective_n"] == reference[analysis] * code / 254


#: `completion_reference_n` texts that are no reference N under any scope: blank, not
#: positive, not a number, past a float64, and numbers opengwasdb's writer never spells
#: (`model/analyses.py`, `spell_reference_n`: a whole count without a decimal point, any
#: other number as its shortest round-tripping decimal) -- underscores, an exponent on a
#: whole count, a trailing `.0` or `.`, padding, a sign.
NO_REFERENCE_N = [
    "", "0", "-5000", "nan", "inf", "10k", "1_000", "1e4", "1e+308", "10000.0", " 10000",
    "+10000", "10000.", "1" + "0" * 400,
]
#: Texts that are a reference N, with the value read and the scopes that may record it. A
#: `variant_level` Analysis records its largest stored N: a whole count the `n` plane can
#: hold, at most `N_MAX` (4,294,967,294; 4,294,967,295 is `N_MISSING`). An `analysis_level`
#: one records its `sample_size`, which may be fractional and is bounded by no plane.
READ_AS = [
    ("10000", 10_000.0, {"variant_level", "analysis_level"}),
    ("4294967294", 4_294_967_294.0, {"variant_level", "analysis_level"}),
    ("4294967295", 4_294_967_295.0, {"analysis_level"}),
    ("10000.5", 10_000.5, {"analysis_level"}),
    ("1e-05", 0.00001, {"analysis_level"}),
    (str(int(1e306)), 1e306, {"analysis_level"}),
]


@pytest.mark.parametrize("scope", ["variant_level", "analysis_level", "", "bogus"])
def test_what_a_recorded_reference_n_may_spell(scope: str) -> None:
    """The one parser of `completion_reference_n` (`analyses._recorded_reference_n`), in
    memory: every spelling case once, for each scope. Each kind of refusal is also asked
    of the public reads below. A blank scope, which a Ragged build may leave (opengwasdb
    `build_besd` keeps the manifest's), is not `variant_level` and is spelt as its
    `sample_size` is; a scope the writer never states says nothing of how the value was
    spelt, so it records no reference N (final review of PR #72)."""
    from ogquery.analyses import _recorded_reference_n

    for text in NO_REFERENCE_N:
        row = {"completion_reference_n": text, "sample_size_scope": scope}
        assert _recorded_reference_n(row) is None, text
    read_as = {"variant_level": "variant_level", "": "analysis_level"}.get(scope, scope)
    for text, value, scopes in READ_AS:
        row = {"completion_reference_n": text, "sample_size_scope": scope}
        assert _recorded_reference_n(row) == (value if read_as in scopes else None), text


#: The public reads ask one text of each refusal kind: blank (every layout), not a number,
#: and not the writer's spelling. A count past `N_MAX`, and an `effective_n` past a float64,
#: have their own tests below.
UNUSABLE_CASES = [(layout, "") for layout in LAYOUTS] + [
    ("dense_completed", "10k"), ("dense_completed", "1e4"),
]


@pytest.mark.parametrize(
    ("layout", "recorded"), UNUSABLE_CASES, ids=lambda r: r if r in LAYOUTS else repr(r)
)
def test_an_imputed_row_whose_recorded_reference_n_is_unusable_is_refused_not_given_sample_size(
    copy_built_0_4: Callable[[str], Path], layout: str, recorded: str
) -> None:
    """A release that records `completion_reference_n` records it for every completed
    Analysis, blank only where an Analysis was not completed (spec §7a). So an imputed row
    whose Analysis records it blank, or as anything but a positive number, is refused by
    name on every read that returns it: never stated from the `sample_size` the completion
    did not scale it to (the reader's error that #579 found, 403,506 for 5,773)."""
    release = copy_built_0_4(layout)
    sizes = _sizes(release)
    want = _expected(release, layout)
    target = sorted({analysis for _, analysis in want})[0]
    record_reference_n(
        release, [recorded if i == target else str(int(n)) for i, n in enumerate(sizes)]
    )
    variant = next(v for v, a in want if a == target)
    with open_query(release) as q:
        analysis_id = q.analyses_table()[target]["analysis_id"]
        cpra = _ids_of(q, [variant])[0]
        reads: list[Callable[[], Any]] = [
            lambda: q.analysis(analysis_id),
            lambda: q.lookup([cpra], [analysis_id]),
            lambda: q.phewas(cpra),
        ]
        for read in reads:
            with pytest.raises(record.MissingSampleSize, match="completion_reference_n") as no:
                read()
            assert f"{target} ({analysis_id}" in str(no.value)
            assert repr(recorded) in str(no.value)
        # The other Analyses' rows at the variant are read as before.
        others = [r["analysis_id"] for i, r in q.analyses_table().items() if i != target]
        q.lookup([cpra], others)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_bundle_states_effective_n_from_its_recorded_reference_n(layout: str) -> None:
    """opengwasdb's bundle 9, as built: `b` keeps per-variant N in Dense and Hybrid and
    records `completion_reference_n` 9,800 (its largest stored N) against a `sample_size` of
    10,000; `a` records its `sample_size`; Unassigned `c` was not completed, records a blank,
    holds no imputed row and is read without refusal. The oracle is the score plane read
    from Zarr and the reference N read from `analyses.tsv`."""
    release = BUNDLES["0.4.0"] / "releases" / layout
    lines = (release / "analyses.tsv").read_text(encoding="utf-8").split("\n")
    columns = lines[0].split("\t")
    rows = [dict(zip(columns, line.split("\t"), strict=True)) for line in lines[1:] if line]
    recorded = {r["analysis_id"]: r["completion_reference_n"] for r in rows}
    # The Hybrid's `d` lives in its Overflow; its completion records its `sample_size`.
    extra = {"d": "10000"} if layout == "hybrid_completed" else {}
    if layout != "ragged_completed":
        assert recorded == {"a": "10000", "b": "9800", "c": "", **extra}, recorded
    assert recorded["c"] == ""
    want = _expected(release, layout)
    assert {a for _, a in want} == {0, 1}, "fixture: a and b are imputed, c is not"
    with open_query(release) as q:
        got: dict[tuple[int, int], dict[str, Any]] = {}
        for row in rows:
            got.update(_by_cell(q.analysis(row["analysis_id"])))
    for (variant, analysis), code in want.items():
        reference = float(recorded[rows[analysis]["analysis_id"]])
        assert got[(variant, analysis)]["effective_n"] == reference * code / 254
    c_rows = [v for (_, a), v in got.items() if a == 2]
    assert c_rows and all(v["status"] != "imputed" for v in c_rows)
    assert all(np.isnan(v["effective_n"]) for v in c_rows)






@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_stripped_reference_n_on_n_aware_data_refuses_the_analysis_that_keeps_n(
    layout: str, tmp_path: Path
) -> None:
    """#579 (17 December): a missing column alone cannot establish which rule a completion
    used. Bundle 9's completed releases keep `b`'s per-variant N; stripped of
    `completion_reference_n` they look like an intermediate completed without it. `b`
    (`variant_level`) has no evidence of its reference N -- 9,800 under the ruling, 10,000
    before -- so its imputed rows are refused on every read, never stated from 10,000. `a`
    (`analysis_level`) stores no N, so both rules give its `sample_size`: it reads."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    drop_column(release, "completion_reference_n")
    want = _expected(release, layout)
    b_variant = next(v for v, a in want if a == 1)
    with open_query(release) as q:
        cpra = _ids_of(q, [b_variant])[0]
        for read in (lambda: q.analysis("b"), lambda: q.lookup([cpra], ["b"]),
                     lambda: q.phewas(cpra)):
            with pytest.raises(record.MissingSampleSize, match="variant_level") as refused:
                read()
            assert "records no completion_reference_n" in str(refused.value)
            assert "1 (b, " in str(refused.value)
        got = _by_cell(q.analysis("a"))
        assert all(v["status"] != "imputed" for v in _by_cell(q.analysis("c")).values())
    a_cells = {cell: code for cell, code in want.items() if cell[1] == 0}
    assert a_cells
    for cell, code in a_cells.items():
        assert got[cell]["effective_n"] == 10_000 * code / 254


def test_a_stripped_reference_n_on_a_ragged_plane_refuses_every_analysis_that_keeps_n(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    """The Ragged counterpart: the completed Ragged fixture keeps every Analysis's N in its
    plane (`variant_level`); without `completion_reference_n` no Analysis has evidence of
    its reference N, so each imputed row is refused, never stated from `sample_size`."""
    release = copy_built_0_4("ragged_completed")
    drop_column(release, "completion_reference_n")
    with open_query(release) as q:
        for row in q.analyses_table().values():
            with pytest.raises(record.MissingSampleSize, match="records no completion_ref"):
                q.analysis(row["analysis_id"])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_legacy_release_without_per_variant_n_reads_its_sample_size(
    layout: str, tmp_path: Path
) -> None:
    """Positive evidence of the legacy reference N without the column: a release that keeps
    no per-variant N (no `encoding.n_grid` or `encoding.n`) has no Analysis the ruling
    changed, whatever its scopes say, blank included. Bundle 9's releases with their N, the
    column and (for Ragged, which declares none) every scope removed: each imputed row's
    `effective_n` is its `sample_size`, 10,000, times the score."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    if layout == "ragged_completed":
        drop_column(release, "completion_reference_n", scopes="")
    else:
        drop_column(release, "completion_reference_n", scopes="analysis_level")
        drop_n(release)
    want = _expected(release, layout)
    with open_query(release) as q:
        got: dict[tuple[int, int], dict[str, Any]] = {}
        for analysis_id in ("a", "b", "c"):
            got.update(_by_cell(q.analysis(analysis_id)))
    assert want
    for cell, code in want.items():
        assert got[cell]["effective_n"] == 10_000 * code / 254




def _ids_of(query: Any, rows: list[int]) -> list[str]:
    table = query.variants_table()
    key = "cpra" if "cpra" in next(iter(table.values())) else "alid"
    return [table[int(v)][key] for v in rows]


def test_a_variant_read_gives_the_same_score_as_the_analysis_read(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    want = _expected(release, layout)
    names = cpras(release)
    with open_query(release) as q:
        for (variant, analysis), code in want.items():
            found = q.phewas(names[variant])
            cell = _by_cell(found)[(variant, analysis)]
            assert cell["status"] == "imputed"
            assert cell["r2_pred"] == code / 254
            assert cell["effective_n"] == _sizes(release)[analysis] * code / 254


def test_a_top_hit_gives_the_same_score_as_the_other_paths(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    variant, analysis = _plant(release, layout)
    names = cpras(release)
    expected_n = _sizes(release)[analysis] * PLANTED_CODE / 254
    with open_query(release) as q:
        analysis_id = q.analyses_table()[analysis]["analysis_id"]
        reads = {
            "analysis": q.analysis(analysis_id),
            "variant": q.phewas(names[variant]),
            "top hit": q.top_hits(threshold=5e-4, analysis_id=analysis_id),
            "all top hits": q.top_hits(threshold=5e-4),
        }
    for path, found in reads.items():
        cell = _by_cell(found)[(variant, analysis)]
        assert cell == {
            "status": "imputed",
            "r2_pred": PLANTED_CODE / 254,
            "effective_n": expected_n,
            "n": cell["n"],
        }, path
    # The same SE for the cell on every path (a Ragged tier holds the plane's float16 value).
    if layout == "ragged_completed":
        ses = {path: found.se[_row_of(found, variant, analysis)] for path, found in reads.items()}
        assert len(set(ses.values())) == 1, ses
        for path, found in reads.items():
            assert np.isnan(found["n"][_row_of(found, variant, analysis)]), path
    # Every row a top-hit read returns is as the Analysis read has it, NaN where NaN.
    everything = _by_cell(reads["analysis"])
    for cell, row in _by_cell(reads["top hit"]).items():
        for key in ("status", "r2_pred", "effective_n"):
            np.testing.assert_array_equal(row[key], everything[cell][key])


def test_an_indexed_subset_reads_the_same_plane(copy_built_0_4: Callable[[str], Path]) -> None:
    release = copy_built_0_4("dense_completed")
    subset = zarr.open_group(str(release / "data.zarr/indexed_subsets/contract"), mode="r")
    code = int(subset["r2_pred"][1, 66])
    variant = int(subset["variant_index"][66])
    assert code != 255
    with open_query(release) as q:
        analysis_id = q.analyses_table()[1]["analysis_id"]
        found = q.analysis(analysis_id, indexed_subset="contract")
        full = q.analysis(analysis_id)
    cell = _by_cell(found)[(variant, 1)]
    assert cell["status"] == "imputed"
    assert cell["r2_pred"] == code / 254
    assert cell["effective_n"] == _sizes(release)[1] * code / 254
    assert _by_cell(found)[(variant, 1)] == _by_cell(full)[(variant, 1)] | {"n": cell["n"]}


# --- observed rows ------------------------------------------------------------------------


def test_observed_rows_keep_n_exactly_and_carry_no_score(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    release = copy_built_0_4("ragged_completed")
    ragged = zarr.open_group(str(release / "data.zarr"), mode="r")["ragged"]
    stored = np.asarray(ragged["n"][:])
    offsets = np.asarray(ragged["offsets"][:])
    variants = np.asarray(ragged["variant_index"][:])
    with open_query(release) as q:
        for analysis in (0, 1):
            found = q.analysis(q.analyses_table()[analysis]["analysis_id"])
            status = found["association_status"]
            observed = status == "observed"
            assert observed.any() and (status == "imputed").any()
            span = slice(int(offsets[analysis]), int(offsets[analysis + 1]))
            raw = dict(zip(variants[span].tolist(), stored[span].tolist(), strict=True))
            for v, n in zip(found.variant_index[observed], found["n"][observed], strict=True):
                # The source N, unchanged, from the stored plane and from the contract's own
                # formula for the fixture (format_0_4.source_n).
                assert n == raw[int(v)] == source_n(int(v), analysis)
            assert np.isnan(found["n"][status == "imputed"]).all()
            assert np.isnan(found["r2_pred"][observed]).all()
            assert np.isnan(found["effective_n"][observed]).all()
    # Spot literal: variant 0 of Analysis 0 is observed here, with N = 40_000 + 0*7 + 0.
    assert source_n(0, 0) == 40_000


def test_observed_only_never_decodes_the_score(
    completed: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, release = completed

    def boom(_codes: Any) -> Any:
        raise AssertionError("decode_r2 was called")

    monkeypatch.setattr(plan, "decode_r2", boom)
    monkeypatch.setattr(record, "decode_r2", boom)
    with open_query(release) as q:
        for row in q.analyses_table().values():
            found = q.analysis(row["analysis_id"], observed_only=True)
            assert found.count and (found["association_status"] != "imputed").all()
            top = q.top_hits(threshold=5e-4, observed_only=True)
            assert (top["association_status"] != "imputed").all()
        # The by-variant filter returns exactly the unfiltered rows that are not imputed.
        names = cpras(release)
        for variant in sorted({v for v, _ in _expected(release, layout)}):
            everything = _statuses(q.phewas(names[variant]))
            filtered = _statuses(q.phewas(names[variant], observed_only=True))
            assert set(filtered) == {c for c, v in everything.items() if v != "imputed"}
            assert set(filtered) != set(everything)


# --- gates --------------------------------------------------------------------------------


def test_a_0_3_x_completed_store_still_reads_its_imputed_mask() -> None:
    with open_query(RELEASES / "dense_completed") as q:
        found = q.analysis(q.analyses_table()[1]["analysis_id"])
    assert "r2_pred" not in found and "effective_n" not in found
    assert (found["association_status"] == "imputed").sum() == 4


def test_a_0_4_0_completed_component_carrying_imputed_is_refused(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    group = zarr.open_group(str(_data(release, layout)), mode="r+")
    holder = group["ragged"] if layout == "ragged_completed" else group
    flags = holder.create_array("imputed", shape=holder["r2_pred"].shape, dtype="uint8")
    flags[...] = 0
    # Refused on opening, before any query is made.
    with pytest.raises(ValueError, match="imputed"):
        open_release(release)


def test_a_0_4_0_completed_component_without_r2_pred_is_refused(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    group = zarr.open_group(str(_data(release, layout)), mode="r+")
    holder = group["ragged"] if layout == "ragged_completed" else group
    del holder["r2_pred"]
    with pytest.raises(ValueError, match="r2_pred"):
        open_release(release)


def test_a_completed_analysis_with_no_positive_sample_size_is_refused_by_name(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    table = release / "analyses.tsv"
    lines = table.read_text(encoding="utf-8").split("\n")
    reference = _reference_column(release)
    size = lines[0].lstrip("#").split("\t").index(reference)
    for i in (1, 2):
        cells = lines[i].split("\t")
        cells[size] = ""
        lines[i] = "\t".join(cells)
    table.write_text("\n".join(lines), encoding="utf-8")
    with open_query(release) as q:
        analysis_id = q.analyses_table()[1]["analysis_id"]
        with pytest.raises(record.MissingSampleSize, match=reference) as refused:
            q.analysis(analysis_id)
    assert f"1 ({analysis_id}, {reference} '')" in str(refused.value)


def test_the_format_version_stays_0_4_0(completed: tuple[str, Path]) -> None:
    _, release = completed
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"


def test_resolved_rows_carry_the_score_columns(copy_built_0_4: Callable[[str], Path]) -> None:
    from ogquery.resolve import resolve_rows

    release = copy_built_0_4("dense_completed")
    with open_query(release) as q:
        found = q.analysis(q.analyses_table()[1]["analysis_id"])
        rows = list(resolve_rows(q._analyses, q._variant_axis, found))
    imputed = [r for r in rows if r["association_status"] == "imputed"]
    observed = [r for r in rows if r["association_status"] == "observed"]
    assert len(imputed) == 4
    assert all(isinstance(r["r2_pred"], float) and r["effective_n"] > 0 for r in imputed)
    assert all(r["r2_pred"] == "." and r["effective_n"] == "." for r in observed)


def test_panel_eaf_is_substituted_on_the_cells_the_score_plane_marks(
    completed: tuple[str, Path],
) -> None:
    """An imputed cell reads the panel's frequency, and an observed one its own: the same
    imputed predicate (`code != 255`) drives the substitution as drives the Status."""
    layout, release = completed
    group = zarr.open_group(str(_data(release, layout)), mode="r")
    holder = group["ragged"] if layout == "ragged_completed" else group
    panel = np.asarray(holder["eaf_reference"][:], dtype=np.float32)
    want = _scores(release, layout)
    names = cpras(release)
    with open_query(release) as q:
        for (variant, analysis), _ in want.items():
            component_variant = (
                variant
                if layout != "hybrid_completed"
                else int(np.flatnonzero(np.load(dense_to_shared_path(release)) == variant)[0])
            )
            found = q.phewas(names[variant])
            cell = np.flatnonzero(
                (found.variant_index == variant) & (found.analysis_index == analysis)
            )
            assert found["association_status"][cell[0]] == "imputed"
            assert found["eaf"][cell[0]] == panel[component_variant]


# --- opening ------------------------------------------------------------------------------


@pytest.mark.parametrize("array", ["imputed", "r2_pred"])
def test_an_observed_only_0_4_0_component_carrying_either_array_is_refused(
    array: str, copy_built_0_4: Callable[[str], Path]
) -> None:
    release = copy_built_0_4("dense_observed")
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    made = group.create_array(array, shape=group["z"].shape, dtype="uint8", fill_value=255)
    made[...] = 255
    with pytest.raises(ValueError, match=rf"Observed-Only 0.4.0.*{array}"):
        open_release(release)


def test_a_direct_open_of_a_scored_grid_reads_its_scores(
    built_0_4: Callable[[str], Path],
) -> None:
    from ogquery.associations import Cells, DenseGridReader

    release = built_0_4("dense_completed")
    manifest = open_release(release).manifest
    grid = DenseGridReader.open(
        zarr.open_group(str(release / "data.zarr"), mode="r"), manifest.encoding
    )
    assert grid.scored
    found = grid.read(Cells.analysis(1), expect_spaces=grid.spaces)
    assert (found["association_status"] == "imputed").sum() == 4
    assert np.isfinite(found["r2_pred"][found["association_status"] == "imputed"]).all()


def test_a_direct_open_of_an_imputed_only_0_4_0_completed_grid_is_refused(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    from ogquery.associations import DenseGridReader

    release = copy_built_0_4("dense_completed")
    manifest = open_release(release).manifest
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    made = group.create_array("imputed", shape=group["r2_pred"].shape, dtype="uint8")
    made[...] = 0
    del group["r2_pred"]
    with pytest.raises(ValueError, match="imputed"):
        DenseGridReader.open(group, manifest.encoding)


# --- derived after the final selection ----------------------------------------------------


def test_a_hybrid_top_hit_limit_judges_only_the_rows_it_returns(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    release = copy_built_0_4("hybrid_completed")
    variant, analysis = _plant(release, "hybrid_completed")
    table = release / "analyses.tsv"
    lines = table.read_text(encoding="utf-8").split("\n")
    column = lines[0].lstrip("#").split("\t").index("sample_size")
    cells = lines[1 + analysis].split("\t")
    cells[column] = ""
    lines[1 + analysis] = "\t".join(cells)
    table.write_text("\n".join(lines), encoding="utf-8")
    with open_query(release) as q:
        found = q.top_hits(threshold=5e-4, limit=7)
        # The imputed row of the Analysis with no sample_size is outside these seven.
        assert found.count == 7 and set(found.analysis_index.tolist()) == {0}
        # Asked for in full, it is among the rows returned, and refused by name.
        with pytest.raises(record.MissingSampleSize):
            q.top_hits(threshold=5e-4)


# --- the 0.3 interfaces -------------------------------------------------------------------


def test_the_0_3_top_hit_interfaces_keep_their_shape(tmp_path: Path) -> None:
    from ogquery.top_hits import TierRows, tier_arrays, tier_scores

    assert TierRows._fields == ("variant_index", "analysis_index", "z", "se", "eaf", "imputed")
    legacy = {
        "rows", "cols", "z_values", "se_values", "abs_z", "offsets", "imputed_values",
        "eaf_values",
    }

    def tier(mask: str | None) -> Any:
        group = zarr.open_group(str(tmp_path / f"tier-{mask}"), mode="w")
        for name, dtype in (
            ("variant_index", "int32"), ("analysis_index", "int32"), ("z", "float32"),
            ("se", "float32"),
        ):
            group.create_array(name, data=np.array([1, 2], dtype=dtype))
        group.create_array("analysis_offsets", data=np.array([0, 2], dtype="uint64"))
        if mask is not None:
            group.create_array(mask, data=np.array([255, 17], dtype="uint8"))
        return group

    old, new = tier("imputed"), tier("r2_pred")
    assert set(tier_arrays(old)) == legacy and tier_scores(old) is None
    assert set(tier_arrays(new)) == legacy and tier_arrays(new)["imputed_values"] is None
    assert tier_scores(new).tolist() == [255, 17]  # type: ignore[union-attr]


# --- empty answers --------------------------------------------------------------------------


def test_empty_answers_keep_both_columns_when_joined(completed: tuple[str, Path]) -> None:
    _, release = completed
    with open_query(release) as q:
        empty = q.lookup([], [])
        twice = Associations.concat([empty, empty])
        assert empty.count == 0 and twice.count == 0
        for answer in (empty, twice, Associations.concat([twice, empty])):
            assert {"r2_pred", "effective_n"} <= set(answer)
            for name in ("r2_pred", "effective_n"):
                assert answer[name].dtype == np.float64 and len(answer[name]) == 0
        # And joined with rows, an empty answer neither hides nor invents a column.
        rows = q.analysis(q.analyses_table()[1]["analysis_id"])
        both = Associations.concat([empty, rows, empty])
        assert both.count == rows.count and "effective_n" in set(both)
        np.testing.assert_array_equal(both["r2_pred"], rows["r2_pred"])


def test_a_column_is_advertised_only_where_it_can_be_returned() -> None:
    from ogquery.associations.record import Associations as Record

    scored = Record.from_decoded(
        np.array([0]), 0, np.array([1.0], np.float32), np.array([0.1], np.float32), None,
        np.array([254], np.uint8), scored=True,
    )
    assert "r2_pred" in scored and "effective_n" not in scored  # no sample sizes yet
    for key in list(scored):
        scored[key]  # every advertised key is returnable


def test_requires_mask_false_never_lets_a_completed_grid_read_as_observed(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    from ogquery.associations import DenseGridReader

    release = copy_built_0_4("dense_completed")
    manifest = open_release(release).manifest
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    del group["r2_pred"]
    for flag in (False, None):
        with pytest.raises(ValueError, match="r2_pred"):
            DenseGridReader.open(group, manifest.encoding, requires_mask=flag)


# --- tiers and subsets are judged on opening ----------------------------------------------


def _add_flags(group: Any) -> None:
    made = group.create_array("imputed", shape=group["z"].shape, dtype="uint8", fill_value=0)
    made[...] = 0


@pytest.mark.parametrize("layout", LAYOUTS + ["dense_observed", "ragged_observed"])
def test_a_top_hit_tier_with_the_wrong_mask_is_refused_on_opening(
    layout: str, copy_built_0_4: Callable[[str], Path]
) -> None:
    release = copy_built_0_4(layout)
    root = zarr.open_group(str(_data(release, layout)), mode="r+")
    tier = root["top_hits"]["p_5e_04"]
    if "r2_pred" in tier:
        del tier["r2_pred"]
    _add_flags(tier)
    with pytest.raises(ValueError, match=r"top-hit tier.*(imputed|Observed-Only)"):
        open_release(release)


def test_an_indexed_subset_with_the_wrong_mask_is_refused_on_opening(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    release = copy_built_0_4("dense_completed")
    subset = zarr.open_group(str(release / "data.zarr/indexed_subsets/contract"), mode="r+")
    del subset["r2_pred"]
    _add_flags(subset)
    with pytest.raises(ValueError, match=r"Indexed Variant Subset.*imputed"):
        open_release(release)


def test_a_tier_of_an_older_index_may_hold_no_mask(
    copy_built_0_4: Callable[[str], Path],
) -> None:
    release = copy_built_0_4("dense_completed")
    tier = zarr.open_group(str(release / "data.zarr/top_hits/p_5e_04"), mode="r+")
    del tier["r2_pred"]
    open_release(release)


def test_the_facade_compares_a_tier_mask_with_the_components_by_name() -> None:
    from ogquery.facade import _require_tier_mask

    class Tier:
        mask_name = "imputed"
        scored = False

    with pytest.raises(ValueError, match="'imputed'.*'None'|'imputed'.*None"):
        _require_tier_mask(Tier(), None, "source")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="r2_pred"):
        _require_tier_mask(Tier(), "r2_pred", "source")  # type: ignore[arg-type]
    _require_tier_mask(Tier(), "imputed", "source")  # type: ignore[arg-type]


# ── what `completion_reference_n` may hold (opengwasdb `spell_reference_n`) ──────────────


def _b_imputed(q: Any) -> tuple[int, str]:
    """`b`'s first imputed row's variant and its CPRA."""
    found = q.analysis("b")
    variant = int(found.variant_index[found["association_status"] == "imputed"][0])
    return variant, _ids_of(q, [variant])[0]


@pytest.mark.parametrize("recorded", ["9800.5", "4294967295"])
@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_variant_level_reference_n_is_a_count_the_n_plane_can_store(
    layout: str, recorded: str, tmp_path: Path
) -> None:
    """An Analysis that keeps per-variant N is completed at its largest stored N, a whole
    count of at most `N_MAX`: `b` recording 9,800.5 is malformed, and 4,294,967,295 is
    `N_MISSING`, the plane's "no N", which no stored N can be. Each is refused by name,
    never rounded or read as a count."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    set_analysis(release, "b", completion_reference_n=recorded)
    with open_query(release) as q:
        refused = f"1 \\(b, completion_reference_n '{recorded}'"
        with pytest.raises(record.MissingSampleSize, match=refused):
            q.analysis("b")


@pytest.mark.parametrize("recorded", ["9800.5", "9800"])
def test_a_reference_n_under_a_scope_the_writer_never_states_is_refused(
    recorded: str, tmp_path: Path
) -> None:
    """A Ragged release keeps no `n` grid, so nothing at opening asks its scopes: `b` stating
    `sample_size_scope` `bogus` beside a recorded 9,800.5 (or 9,800) is refused by name on
    its imputed rows, never read as an `analysis_level` value (final review of PR #72: 59
    rows of `effective_n`)."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / "ragged_completed", tmp_path)
    set_analysis(release, "b", sample_size_scope="bogus", completion_reference_n=recorded)
    with open_query(release) as q:
        refused = f"1 \\(b, completion_reference_n '{recorded}' with sample_size_scope 'bogus'"
        with pytest.raises(record.MissingSampleSize, match=refused):
            q.analysis("b")
        assert q.analysis("b", observed_only=True).count


def test_a_blank_scope_beside_a_recorded_reference_n_still_reads(tmp_path: Path) -> None:
    """The omission a Ragged build may leave: `b` with a blank scope and a fractional recorded
    reference N reads `effective_n` 9,800.5 x code / 254, the code read straight from Zarr."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / "ragged_completed", tmp_path)
    set_analysis(release, "b", sample_size_scope="", completion_reference_n="9800.5")
    data = zarr.open_group(str(release / "data.zarr" / "ragged"), mode="r")
    offsets = np.asarray(data["offsets"][:])
    codes = np.asarray(data["r2_pred"][offsets[1] : offsets[2]])
    codes = codes[codes != plan.R2_NONE]
    with open_query(release) as q:
        b = q.analysis("b")
    imputed = b["association_status"] == "imputed"
    assert imputed.sum() == len(codes) > 0
    assert sorted(b["effective_n"][imputed]) == sorted(9_800.5 * codes.astype(float) / 254)


def test_the_largest_count_the_n_plane_stores_is_a_reference_n(tmp_path: Path) -> None:
    """`N_MAX`, 4,294,967,294, is the bound's inclusive end: `b`'s imputed rows read
    `effective_n` 4,294,967,294 x code / 254."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / "dense_completed", tmp_path)
    set_analysis(release, "b", completion_reference_n="4294967294")
    with open_query(release) as q:
        b = q.analysis("b")
    imputed = b["association_status"] == "imputed"
    codes = np.rint(b["r2_pred"][imputed] * 254)
    assert imputed.any() and (b["effective_n"][imputed] == 4_294_967_294 * codes / 254).all()


def test_an_effective_n_past_a_float64_is_refused_at_the_scores_returned(
    tmp_path: Path,
) -> None:
    """An `analysis_level` reference N is bounded by no plane, so whether its `effective_n`
    (reference N x code, then / 254) is a number depends on the rows' own codes: `a` recording
    1e306, its codes 167 to 186 read straight from Zarr. Where the code is at most 179 the
    product is finite (1e306 x 167 = 1.67e308) and is returned; where it is 180 or more
    (1.8e308) no float64 holds it, and a read returning that row is refused by name, never
    given infinity. `a`'s observed rows still answer `n` 1e306."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / "dense_completed", tmp_path)
    huge = str(int(1e306))
    set_analysis(release, "a", sample_size=huge, completion_reference_n=huge)
    codes = np.asarray(zarr.open_group(str(release / "data.zarr"), mode="r")["r2_pred"][:, 0])
    finite = int(np.flatnonzero((codes != plan.R2_NONE) & (codes <= 179))[0])
    overflowing = int(np.flatnonzero((codes != plan.R2_NONE) & (codes >= 180))[0])
    with open_query(release) as q:
        at_finite, at_overflow = _ids_of(q, [finite, overflowing])
        found = q.lookup([at_finite], ["a"])
        assert found["association_status"].tolist() == ["imputed"]
        assert found["effective_n"][0] == 1e306 * float(codes[finite]) / 254
        assert np.isfinite(found["effective_n"][0])
        mixed: list[Callable[[], Any]] = [
            lambda: q.lookup([at_finite, at_overflow], ["a"]),
            lambda: q.phewas(at_overflow),
            lambda: q.analysis("a"),
        ]
        for read in mixed:
            with pytest.raises(record.MissingSampleSize, match="0 \\(a, completion_reference_n"):
                read()
        observed = q.analysis("a", observed_only=True)
        assert observed.count and (observed["n"] == 1e306).all()
        q.lookup([at_overflow], ["b", "c"])


@pytest.mark.parametrize(
    ("layout", "spelt"), [("dense_completed", "10000.5"), ("hybrid_completed", "1e-05")]
)
def test_an_analysis_level_reference_n_may_be_a_non_whole_sample_size(
    layout: str, spelt: str, tmp_path: Path
) -> None:
    """An `analysis_level` Analysis is completed at its `sample_size`, which may be
    fractional, and the writer keeps it as its shortest round-tripping decimal: `a`
    recording it for both reads, `effective_n` it x code / 254 and `n` it. That decimal has
    an exponent where Python's `repr` gives one, a fraction under 1e-4 (`spell_reference_n
    (0.00001)` is `1e-05`), and is read; a whole count with one (`1e4`) is not the writer's
    spelling and is refused (`NO_REFERENCE_N`)."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    set_analysis(release, "a", sample_size=spelt, completion_reference_n=spelt)
    with open_query(release) as q:
        found = q.analysis("a")
    imputed = found["association_status"] == "imputed"
    assert imputed.any()
    codes = np.rint(found["r2_pred"][imputed] * 254)
    assert (found["effective_n"][imputed] == float(spelt) * codes / 254).all()
    assert (found["n"] == float(spelt)).all()
    assert set(found["n_basis"].tolist()) == {"analysis_level"}


#: Finite sample sizes whose `effective_n` at code 254 would overflow a float64.
HUGE = ["1e306", "1e307", str(int(1e306))]


@pytest.mark.parametrize("value", HUGE, ids=lambda v: v[:6])
@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_huge_finite_sample_size_is_still_the_observed_n(
    layout: str, value: str, tmp_path: Path
) -> None:
    """The observed `n`'s fallback is the recorded `sample_size` as recorded: only a
    reference N must give a representable `effective_n`. `c` (`analysis_level`, no imputed
    row) answers its `sample_size` as `n`, and `b`'s rows with no stored N, its imputed ones
    included, answer it by `fallback`, while `b`'s `effective_n` is still made from its
    recorded `completion_reference_n`, 9,800: never NaN in its place."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    set_analysis(release, "c", sample_size=value)
    set_analysis(release, "b", sample_size=value)
    with open_query(release) as q:
        c, b = q.analysis("c"), q.analysis("b")
    assert c.count and (c["n"] == float(value)).all()
    assert set(c["n_basis"].tolist()) == {"analysis_level"}
    fallback = b["n_basis"] == "fallback"
    assert fallback.any() and (b["n"][fallback] == float(value)).all()
    imputed = b["association_status"] == "imputed"
    assert imputed.any()
    codes = np.rint(b["r2_pred"][imputed] * 254)
    assert (b["effective_n"][imputed] == 9_800 * codes / 254).all()


@pytest.mark.parametrize(
    "value", ["inf", "nan", "10k", "", "0", "-5", "1e400", "1" + "0" * 400],
    ids=lambda v: v[:8],
)
def test_a_malformed_observed_sample_size_is_no_n(value: str, tmp_path: Path) -> None:
    """A `sample_size` that is not a positive, finite number is no `n` (NaN), and one past a
    float64's range is NaN too, never an infinite `n` (ADR 0006 §2)."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / "dense_completed", tmp_path)
    set_analysis(release, "c", sample_size=value)
    with open_query(release) as q:
        c = q.analysis("c")
    assert c.count and np.isnan(c["n"]).all()


#: `sample_size` spellings opengwasdb's engine reads as 10,000 (`completion/r2_score.py`,
#: `float`; its manifest writer keeps the text as given, `model/analyses.py`), as did this
#: reader before #66: never the writer's spelling of `completion_reference_n`.
LOOSE_10000 = ["+10000", "10000.", " 10000 ", "1e4"]


@pytest.mark.parametrize("value", LOOSE_10000, ids=repr)
@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_sample_size_the_engine_reads_is_the_observed_n(
    layout: str, value: str, tmp_path: Path
) -> None:
    """`c` (`analysis_level`) answers 10,000 as its `n`, and `b`'s rows with no stored N
    answer it by `fallback`, while `b`'s `effective_n` is still made from its recorded
    `completion_reference_n`, 9,800."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    set_analysis(release, "c", sample_size=value)
    set_analysis(release, "b", sample_size=value)
    with open_query(release) as q:
        c, b = q.analysis("c"), q.analysis("b")
    assert c.count and (c["n"] == 10_000.0).all()
    assert set(c["n_basis"].tolist()) == {"analysis_level"}
    fallback = b["n_basis"] == "fallback"
    assert fallback.any() and (b["n"][fallback] == 10_000.0).all()
    imputed = b["association_status"] == "imputed"
    codes = np.rint(b["r2_pred"][imputed] * 254)
    assert imputed.any() and (b["effective_n"][imputed] == 9_800 * codes / 254).all()


@pytest.mark.parametrize("value", LOOSE_10000, ids=repr)
def test_a_legacy_reference_n_is_the_sample_size_the_engine_reads(
    value: str, tmp_path: Path
) -> None:
    """A release written before `completion_reference_n` that keeps no per-variant N: `a`'s
    reference N is its `sample_size`, as the engine's completion read it, so `a`'s imputed
    rows give 10,000 x code / 254, never a refusal."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / "dense_completed", tmp_path)
    drop_column(release, "completion_reference_n", scopes="analysis_level")
    drop_n(release)
    set_analysis(release, "a", sample_size=value)
    with open_query(release) as q:
        a = q.analysis("a")
    imputed = a["association_status"] == "imputed"
    codes = np.rint(a["r2_pred"][imputed] * 254)
    assert imputed.any() and (a["effective_n"][imputed] == 10_000 * codes / 254).all()


def test_the_top_hits_tsv_writes_the_sample_size_the_engine_reads(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """`ogquery top-hits` of `c`, recording `sample_size` `+10000`, writes `n` 10,000."""
    from ogquery.cli import main

    release = copy_release(BUNDLES["0.4.0"] / "releases" / "dense_completed", tmp_path)
    set_analysis(release, "c", sample_size="+10000")
    assert main(["top-hits", "-s", str(release), "c", "--unclumped", "--threshold", "5e-4"]) == 0
    lines = capsys.readouterr().out.splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"), strict=True)) for line in lines[1:]]
    assert rows and {(r["n"], r["n_basis"]) for r in rows} == {("10000", "analysis_level")}


@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_huge_legacy_sample_size_is_no_reference_n(layout: str, tmp_path: Path) -> None:
    """The reference path apart: a release without `completion_reference_n` that keeps no
    per-variant N reads `sample_size` as the reference N, and one whose `effective_n` would
    overflow is refused by name on `a`'s imputed rows; `a`'s observed rows still read."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    drop_column(release, "completion_reference_n", scopes="analysis_level")
    drop_n(release)
    set_analysis(release, "a", sample_size="1e306")
    with open_query(release) as q:
        with pytest.raises(record.MissingSampleSize, match="\\(a, sample_size '1e306'\\)"):
            q.analysis("a")
        assert q.analysis("a", observed_only=True).count
        q.analysis("b")


@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_short_row_refuses_only_its_own_imputed_rows(layout: str, tmp_path: Path) -> None:
    """`b`'s row cut short before `completion_reference_n` (a TSV row with fewer cells
    than its header): `b`'s imputed rows are refused by name, as for a blank; every other
    read -- `a`'s imputed and observed rows, `c`, `b`'s observed rows -- reads as before."""
    pristine = BUNDLES["0.4.0"] / "releases" / layout
    release = copy_release(pristine, tmp_path)
    cut_row(release, "b", before="completion_reference_n")
    with open_query(pristine) as q:
        want = {aid: _by_cell(q.analysis(aid)) for aid in ("a", "c")}
        want_b = _by_cell(q.analysis("b", observed_only=True))
        _, cpra = _b_imputed(q)
    with open_query(release) as q:
        for read in (lambda: q.analysis("b"), lambda: q.phewas(cpra)):
            with pytest.raises(record.MissingSampleSize, match="1 \\(b, completion_reference_n"):
                read()
        for aid in ("a", "c"):
            assert _same(_by_cell(q.analysis(aid)), want[aid])
        assert _same(_by_cell(q.analysis("b", observed_only=True)), want_b)
        q.lookup([cpra], ["a", "c"])


def _same(got: dict[Any, dict[str, Any]], want: dict[Any, dict[str, Any]]) -> bool:
    """Two answers by cell, equal value by value, NaN equal to NaN."""
    if got.keys() != want.keys():
        return False
    return all(
        got[cell].keys() == want[cell].keys()
        and all(
            got[cell][k] == want[cell][k]
            or (isinstance(want[cell][k], float) and np.isnan(want[cell][k])
                and np.isnan(got[cell][k]))
            for k in want[cell]
        )
        for cell in want
    )


@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_the_staged_gcst90624455_lookup_at_fixture_scale(layout: str, tmp_path: Path) -> None:
    """The #579 example, independently: OGS-00011's GCST90624455 keeps per-variant N,
    records `sample_size` 403,506 and `completion_reference_n` 5,773, and its imputed row
    at 6:32574861:T:C holds code 250. Given those to `b` and one of its imputed cells, the
    lookup answers `n` 403,506 by `fallback` and `effective_n` 5,773 x 250 / 254 =
    5,682.086614173229: the literals, not values the reader computed."""
    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    set_analysis(release, "b", sample_size="403506", completion_reference_n="5773")
    with open_query(release) as q:
        variant, cpra = _b_imputed(q)
    row = variant
    data = release / "data.zarr"
    if layout == "hybrid_completed":
        data = release / "dense" / "data.zarr"
        shared = np.load(dense_to_shared_path(release))
        row = int(np.flatnonzero(shared == variant)[0])
    grid = zarr.open_group(str(data), mode="r+")["r2_pred"]
    grid[row, 1] = 250
    with open_query(release) as q:
        found = q.lookup([cpra], ["b"])
    assert found.count == 1
    assert found["association_status"][0] == "imputed"
    assert found["n"][0] == 403_506.0
    assert found["n_basis"][0] == "fallback"
    assert found["effective_n"][0] == 5682.086614173229
    assert np.rint(found["r2_pred"][0] * 254) == 250


# ── a stated reference N (opengwasdb#599: the splice proof) ──────────────────


@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_stated_reference_n_reads_a_release_completed_before_it_was_recorded(
    layout: str, tmp_path: Path
) -> None:
    """The pre-#587 shape: no `completion_reference_n`, and `b` keeps per-variant N
    (`variant_level`), its largest 9,800 against a `sample_size` of 10,000. Read alone its
    imputed rows are refused; opened with the N its completion applied stated, they read at
    it -- not at `sample_size` -- in every read and in the digest walk."""
    from ogquery import digests
    from ogquery.facade import query_release

    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    drop_column(release, "completion_reference_n")
    want = {cell: code for cell, code in _expected(release, layout).items() if cell[1] == 1}
    assert want
    with query_release(open_release(release), reference_ns={"b": 9800}) as q:
        got = _by_cell(q.analysis("b"))
        cpra = _ids_of(q, [next(iter(want))[0]])[0]
        assert _by_cell(q.phewas(cpra))
    for cell, code in want.items():
        assert got[cell]["effective_n"] == 9800 * code / 254 != 10_000 * code / 254
    stated = digests.release_digests(release, reference_ns={"b": 9800})
    recorded = digests.release_digests(BUNDLES["0.4.0"] / "releases" / layout)
    shapes = [k for k in recorded["shapes"] if k.startswith("analysis/b/")]
    assert shapes and all(stated["shapes"][k] == recorded["shapes"][k] for k in shapes)
    reference = digests.reference_of(digests.open_query(release))
    first = next(digests.projected_answers(release, reference, reference_ns={"b": 9800}))
    assert first.section == "tables"


@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_stated_reference_n_never_fills_another(layout: str, tmp_path: Path) -> None:
    """Only the Analyses stated read at a stated N: `b`, unstated, is refused as before, and
    `a` (`analysis_level`, whose `sample_size` both rules give) may be stated only as that."""
    from ogquery.facade import query_release

    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    drop_column(release, "completion_reference_n")
    with query_release(open_release(release), reference_ns={"a": 10_000}) as q:
        with pytest.raises(record.MissingSampleSize, match="records no completion_reference_n"):
            q.analysis("b")
        q.analysis("a")
    with pytest.raises(ValueError, match=r"a: stated reference N 9000, .* 10000"):
        query_release(open_release(release), reference_ns={"a": 9000})


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_stated_reference_n_is_refused_against_a_recorded_one(layout: str) -> None:
    """A release that records `completion_reference_n` is read at it: a stated N that differs
    is refused by name, one that agrees is read; a stated N for an Analysis the release says
    was not completed (`c`, blank), for one it does not hold, or that is no positive number,
    is refused."""
    from ogquery.analyses import UnknownAnalysisError
    from ogquery.facade import query_release

    release = BUNDLES["0.4.0"] / "releases" / layout
    rows = (release / "analyses.tsv").read_text(encoding="utf-8").split("\n")
    columns = rows[0].split("\t")
    b = dict(zip(columns, rows[2].split("\t"), strict=True))
    assert b["analysis_id"] == "b"
    recorded = float(b["completion_reference_n"])
    with query_release(open_release(release), reference_ns={"b": recorded}) as q:
        q.analysis("b")
    with pytest.raises(ValueError, match=r"b: stated reference N .* records .*completion_ref"):
        query_release(open_release(release), reference_ns={"b": recorded + 1})
    # Named: the Analysis, the N stated and the blank the release records.
    blank = r"^c: stated reference N 5000 .*not completed \(completion_reference_n ''\)"
    with pytest.raises(ValueError, match=blank):
        query_release(open_release(release), reference_ns={"c": 5000})
    with pytest.raises(UnknownAnalysisError):
        query_release(open_release(release), reference_ns={"nope": 5000})
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            query_release(open_release(release), reference_ns={"b": bad})


@pytest.mark.parametrize("layout", ["dense_completed", "hybrid_completed"])
def test_a_boolean_reference_n_is_refused(layout: str, tmp_path: Path) -> None:
    """A bool is no reference N, though `float(True)` is 1.0: on the pre-#587 shape, where
    nothing recorded contradicts it, it would read `b`'s imputed rows at an effective N
    below 1. It is refused by name, before any conversion."""
    from ogquery.facade import query_release

    release = copy_release(BUNDLES["0.4.0"] / "releases" / layout, tmp_path)
    drop_column(release, "completion_reference_n")
    for flag in (True, False, np.bool_(True)):
        with pytest.raises(ValueError, match=r"^b: a stated reference N is a positive"):
            query_release(open_release(release), reference_ns={"b": flag})
