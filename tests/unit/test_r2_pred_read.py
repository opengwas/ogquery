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
from format_0_4 import SAMPLE_SIZES, cpras

import ogquery.associations.record as record
import ogquery.encoding.plan as plan
from ogquery.associations import Associations
from ogquery.hybrid import dense_to_shared_path
from ogquery.release import open_release

LAYOUTS = ["dense_completed", "ragged_completed", "hybrid_completed"]
#: A top-hit cell of every layout's fixture, and the code planted on it (`_plant`): the
#: bundle's tiers hold no imputed cell, so one is made, in every copy of the cell.
HIT = {"dense_completed": (50, 1), "hybrid_completed": (50, 1), "ragged_completed": (14, 1)}
PLANTED_CODE = 200
TIERS = ("p_5e_04", "p_5e_06", "p_5e_08")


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
        copy = ragged["by_variant"]
        v_offsets = np.asarray(copy["offsets"][:])
        lo, hi = int(v_offsets[variant]), int(v_offsets[variant + 1])
        where = int(np.flatnonzero(np.asarray(copy["analysis_index"][lo:hi]) == analysis)[0])
        copy["r2_pred"][lo + where] = PLANTED_CODE
    else:
        root["r2_pred"][variant, analysis] = PLANTED_CODE
    return _shared(release, layout, variant), analysis


def _open(path: Path) -> Any:
    return open_release(path).query()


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
    with _open(release) as q:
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
        assert cell["effective_n"] == SAMPLE_SIZES[analysis] * code / 254
    for cell, v in got.items():
        if v["status"] != "imputed":
            assert np.isnan(v["r2_pred"]) and np.isnan(v["effective_n"]), cell


def test_a_variant_read_gives_the_same_score_as_the_analysis_read(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    want = _expected(release, layout)
    names = cpras(release)
    with _open(release) as q:
        for (variant, analysis), code in want.items():
            found = q.phewas(names[variant])
            cell = _by_cell(found)[(variant, analysis)]
            assert cell["status"] == "imputed"
            assert cell["r2_pred"] == code / 254
            assert cell["effective_n"] == SAMPLE_SIZES[analysis] * code / 254


def test_a_top_hit_gives_the_same_score_as_the_other_paths(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    variant, analysis = _plant(release, layout)
    names = cpras(release)
    expected_n = SAMPLE_SIZES[analysis] * PLANTED_CODE / 254
    with _open(release) as q:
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
    with _open(release) as q:
        analysis_id = q.analyses_table()[1]["analysis_id"]
        found = q.analysis(analysis_id, indexed_subset="contract")
        full = q.analysis(analysis_id)
    cell = _by_cell(found)[(variant, 1)]
    assert cell["status"] == "imputed"
    assert cell["r2_pred"] == code / 254
    assert cell["effective_n"] == SAMPLE_SIZES[1] * code / 254
    assert _by_cell(found)[(variant, 1)] == _by_cell(full)[(variant, 1)] | {"n": cell["n"]}


# --- observed rows ------------------------------------------------------------------------


def test_observed_rows_keep_n_and_carry_no_score(copy_built_0_4: Callable[[str], Path]) -> None:
    release = copy_built_0_4("ragged_completed")
    with _open(release) as q:
        found = q.analysis(q.analyses_table()[0]["analysis_id"])
    observed = found["association_status"] == "observed"
    assert observed.any() and (~observed).any()
    assert np.isnan(found["r2_pred"][observed]).all()
    assert np.isnan(found["effective_n"][observed]).all()


def test_observed_only_never_decodes_the_score(
    completed: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, release = completed

    def boom(_codes: Any) -> Any:
        raise AssertionError("decode_r2 was called")

    monkeypatch.setattr(plan, "decode_r2", boom)
    monkeypatch.setattr(record, "decode_r2", boom)
    with _open(release) as q:
        for row in q.analyses_table().values():
            found = q.analysis(row["analysis_id"], observed_only=True)
            assert found.count and (found["association_status"] != "imputed").all()
            top = q.top_hits(threshold=5e-4, observed_only=True)
            assert (top["association_status"] != "imputed").all()
        assert q.phewas(cpras(release)[0], observed_only=True).count >= 0


# --- gates --------------------------------------------------------------------------------


def _manifests(release: Path) -> list[Path]:
    return [release / "manifest.json", *(release / "dense").glob("manifest.json")]


def test_a_0_3_x_completed_store_still_reads_its_imputed_mask() -> None:
    from contract_reader import RELEASES

    with _open(RELEASES / "dense_completed") as q:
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
    with pytest.raises(ValueError, match="imputed"):
        _open(release).close()


def test_a_0_4_0_completed_component_without_r2_pred_is_refused(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    group = zarr.open_group(str(_data(release, layout)), mode="r+")
    holder = group["ragged"] if layout == "ragged_completed" else group
    del holder["r2_pred"]
    with pytest.raises(ValueError, match="r2_pred"):
        _open(release).close()


def test_a_completed_analysis_with_no_positive_sample_size_is_refused_by_name(
    completed: tuple[str, Path],
) -> None:
    layout, release = completed
    table = release / "analyses.tsv"
    lines = table.read_text(encoding="utf-8").split("\n")
    size = lines[0].lstrip("#").split("\t").index("sample_size")
    for i in (1, 2):
        cells = lines[i].split("\t")
        cells[size] = ""
        lines[i] = "\t".join(cells)
    table.write_text("\n".join(lines), encoding="utf-8")
    with _open(release) as q:
        analysis_id = q.analyses_table()[1]["analysis_id"]
        with pytest.raises(record.MissingSampleSize, match="sample_size"):
            q.analysis(analysis_id)


def test_the_format_version_stays_0_4_0(completed: tuple[str, Path]) -> None:
    _, release = completed
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.4.0"


def test_resolved_rows_carry_the_score_columns(copy_built_0_4: Callable[[str], Path]) -> None:
    from ogquery.resolve import resolve_rows

    release = copy_built_0_4("dense_completed")
    with _open(release) as q:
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
    with _open(release) as q:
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
