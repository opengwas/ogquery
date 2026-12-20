"""`n` from a Dense or a Hybrid Store Release (opengwas/ogquery#66, ADR 0006).

The fixtures are opengwasdb's 0.4.0 contract bundle (`tests/contract/0.4.0`, version 9),
read only. Its `dense_observed` keeps Analysis `b`'s per-variant N in the `n` grid
(`b` is `sample_size_scope=variant_level`, `a` and `c` are not); its `hybrid_observed`
keeps `b`'s N in its Dense Component's grid beside an all-missing Overflow plane, and `d`
lives in the Overflow alone. Every Analysis records `sample_size` 10,000. The literals are
opengwasdb's `tests/cpra_contract_world.py` `n_of`: 9,000 to 9,800 by 100, missing at every
thirteenth site.

The oracle is the stored grid or plane read straight from Zarr, never through the reader.
A copy (`_copy`) is edited only where a test needs a state the bundle does not hold.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from contract_reader import BUNDLES, open_query
from release_edits import copy_release as _copy
from release_edits import drop_n
from release_edits import manifest_encoding as _manifest_encoding
from release_edits import set_analysis as _set_analysis
from store_reads import store_reads

from ogquery.encoding.plan import N_MISSING
from ogquery.hybrid import dense_to_shared_path

RELEASES = BUNDLES["0.4.0"] / "releases"
DENSE = RELEASES / "dense_observed"
HYBRID = RELEASES / "hybrid_observed"
SAMPLE_SIZE = 10_000.0
#: `n_of`'s values: what a stored cell of `b` may hold.
LITERALS = {float(9_000 + 100 * k) for k in range(9)}


# ── oracles ───────────────────────────────────────────────────────────────


def _grid(data: Path) -> np.ndarray:
    """The `n` grid's one column (Analysis `b`), decoded: NaN where the code is missing."""
    codes = np.asarray(zarr.open_group(str(data), mode="r")["n"][:, 0])
    out = codes.astype(np.float64)
    out[codes == N_MISSING] = np.nan
    return out


def _expect(answer: Any, stored_of: Callable[[int, int], float]) -> None:
    """Every row of `answer` follows the rule: `b`'s row its stored N (basis `stored`), or
    `sample_size` where none is stored (`fallback`); any other Analysis's `sample_size`
    (`analysis_level`)."""
    assert "n" in answer and "n_basis" in answer
    flagged = {1}
    for i, (v, a) in enumerate(zip(answer["variant_index"], answer["analysis_index"], strict=True)):
        n, basis = float(answer["n"][i]), str(answer["n_basis"][i])
        if int(a) in flagged:
            stored = stored_of(int(v), int(a))
            if np.isnan(stored):
                assert (n, basis) == (SAMPLE_SIZE, "fallback"), (v, a)
            else:
                assert stored in LITERALS, stored
                assert (n, basis) == (stored, "stored"), (v, a)
        else:
            assert (n, basis) == (SAMPLE_SIZE, "analysis_level"), (v, a)


def _dense_stored(release: Path = DENSE) -> Callable[[int, int], float]:
    grid = _grid(release / "data.zarr")
    return lambda v, a: float(grid[v])


def _hybrid_stored(release: Path = HYBRID) -> Callable[[int, int], float]:
    """Stored N by shared variant: the Dense grid at its panel row, NaN in the Overflow
    (whose plane holds only missing codes for `b`, which has no Overflow row)."""
    grid = _grid(release / "dense" / "data.zarr")
    panel = {int(s): p for p, s in enumerate(np.load(dense_to_shared_path(release)))}
    return lambda v, a: float(grid[panel[v]]) if v in panel else np.nan


def _ids(query: Any, rows: Any) -> list[str]:
    table = query.variants_table()
    key = "cpra" if "cpra" in next(iter(table.values())) else "alid"
    return [table[int(v)][key] for v in rows]


def _both_kinds(release: Path, data: Path, panel: np.ndarray | None = None) -> list[int]:
    """Two variants of `b`'s, as the facade numbers them: one with a stored N, one without."""
    grid = _grid(data)
    z = np.asarray(zarr.open_group(str(data), mode="r")["z"][:, 1])
    present = z != np.iinfo(np.int16).min
    stored = int(np.flatnonzero(present & ~np.isnan(grid))[0])
    missing = int(np.flatnonzero(present & np.isnan(grid))[0])
    rows = [stored, missing]
    return rows if panel is None else [int(panel[r]) for r in rows]


# ── Dense ─────────────────────────────────────────────────────────────────


def test_a_flagged_analysis_returns_its_stored_n_and_falls_back_where_none_is_stored() -> None:
    with open_query(DENSE) as q:
        found = q.analysis("b")
        _expect(found, _dense_stored())
        bases = set(found["n_basis"].tolist())
        assert bases == {"stored", "fallback"}, bases


def test_an_unflagged_analysis_returns_its_sample_size() -> None:
    with open_query(DENSE) as q:
        for analysis in ("a", "c"):
            found = q.analysis(analysis)
            assert found.count
            _expect(found, _dense_stored())


def test_phewas_lookup_range_and_top_hits_carry_n_on_every_row() -> None:
    with open_query(DENSE) as q:
        rows = _both_kinds(DENSE, DENSE / "data.zarr")
        ids = _ids(q, rows)
        for identifier in ids:
            _expect(q.phewas(identifier), _dense_stored())
        found = q.lookup(ids, ["a", "b", "c"])
        assert set(found["n_basis"].tolist()) == {"stored", "fallback", "analysis_level"}
        _expect(found, _dense_stored())
        _expect(q.range_phewas("1", 1, 300_000_000), _dense_stored())
        _expect(q.top_hits(threshold=5e-4), _dense_stored())
        _expect(q.top_hits(threshold=5e-4, rank="strength", limit=3), _dense_stored())


def test_an_empty_answer_carries_n_and_its_basis() -> None:
    with open_query(DENSE) as q:
        for found in (q.lookup([], ["b"]), q.phewas("rs999999999"), q.lookup(["1:1:A:C"], ["b"])):
            assert found.count == 0
            assert found["n"].dtype == np.float64 and len(found["n"]) == 0
            assert len(found["n_basis"]) == 0


def test_a_flagged_analysis_with_no_sample_size_falls_back_to_nan(tmp_path: Path) -> None:
    release = _copy(DENSE, tmp_path)
    _set_analysis(release, "b", sample_size="")
    with open_query(release) as q:
        found = q.analysis("b")
    grid = _grid(release / "data.zarr")
    gap = np.isnan(grid[found["variant_index"]])
    assert gap.any() and (~gap).any()
    assert np.isnan(found["n"][gap]).all()
    assert set(found["n_basis"][gap].tolist()) == {"fallback"}
    assert np.array_equal(found["n"][~gap], grid[found["variant_index"][~gap]])


# ── how much it reads ─────────────────────────────────────────────────────


#: A chunk (or shard) of an array named `n` (the Dense grid, the Overflow plane or its
#: by-variant copy), under any chunk-key encoding: `n/c/0/0`, `n/c.0.0`, `n/0.0`, `n/0/0`.
#: Every key under `n/` but its metadata is a chunk, so every one but the metadata counts.
_N_CHUNK = re.compile(r"(^|/)n/(?!(zarr\.json|\.zarray|\.zattrs|\.zgroup)$)")


@pytest.fixture
def n_reads(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Every N chunk read, as its path (`store_reads`, the spy on the store itself, under
    every array read path zarr has: selections, `blocks`, masks, asynchronous reads), so no
    path can read N unseen."""
    yield store_reads(monkeypatch, _N_CHUNK.search)


@pytest.mark.parametrize(
    "encoding",
    [
        {"name": "default", "separator": "/"},
        {"name": "default", "separator": "."},
        {"name": "v2", "separator": "."},
        {"name": "v2", "separator": "/"},
    ],
    ids=["c-slash", "c-dot", "v2-dot", "v2-slash"],
)
def test_the_spy_sees_an_n_chunk_under_every_key_encoding(
    tmp_path: Path, n_reads: list[str], encoding: dict[str, str]
) -> None:
    """A chunk of an array named `n` is seen whatever its key encoding (`n/c/0/0`,
    `n/c.0.0`, `n/0.0`, `n/0/0`); its metadata, and an array merely named like it, are not."""
    group = zarr.open_group(str(tmp_path / "g.zarr"), mode="w")
    for name in ("n", "nn"):
        made = group.create_array(
            name, shape=(4, 2), chunks=(2, 1), dtype="uint32", chunk_key_encoding=encoding
        )
        made[...] = 1
    reopened = zarr.open_group(str(tmp_path / "g.zarr"), mode="r")
    n_reads.clear()
    reopened["nn"].blocks[1, 1]
    assert n_reads == []
    reopened["n"].blocks[1, 1]
    assert len(n_reads) == 1 and n_reads[0].rsplit("/n/", 1)[1] != "zarr.json", n_reads


def test_an_unflagged_analysis_reads_no_n_array(n_reads: list[str]) -> None:
    with open_query(DENSE) as q:
        ids = _ids(q, _both_kinds(DENSE, DENSE / "data.zarr"))
        n_reads.clear()  # the oracle's own read
        q.analysis("a")
        q.lookup(ids, ["a", "c"])
        q.top_hits(analysis_id="c", threshold=5e-4)
        assert n_reads == []
        q.analysis("b")
        assert n_reads, "the spy sees a flagged Analysis's read"


def test_a_hybrid_s_unflagged_analyses_read_no_n_array(n_reads: list[str]) -> None:
    """No unflagged Analysis reads an N array: not the Dense Component's grid, not the
    Overflow's plane, not its by-variant copy, by Analysis, by variant (an Overflow variant's
    PheWAS holds only `d`'s rows) or by lookup. `b` reads only the grid."""
    with open_query(HYBRID) as q:
        off = [int(v) for v in q.analysis("d")["variant_index"][:3]]
        n_reads.clear()
        q.analysis("a")
        q.analysis("d")
        for identifier in _ids(q, off):
            assert set(q.phewas(identifier)["n_basis"].tolist()) == {"analysis_level"}
        q.lookup(_ids(q, range(q.variant_count())), ["a", "d"])
        q.top_hits(analysis_id="d", threshold=5e-4)
        assert n_reads == []
        q.analysis("b")
        assert n_reads and all("/dense/data.zarr/n/" in path for path in n_reads), n_reads


def _overflow_plane(reads: list[str]) -> list[str]:
    """The reads of a sequence's own `n` plane (not of its by-variant copy)."""
    return [path for path in reads if "/ragged/n/" in path]


def test_a_flagged_cell_reads_only_flagged_columns(tmp_path: Path, n_reads: list[str]) -> None:
    """With two columns in the grid, each its own chunk, a lookup of one of `b`'s cells reads
    `b`'s column chunk, and nothing of `c`'s."""
    release = _copy(DENSE, tmp_path)
    _flag_with_column(release, "c", release / "data.zarr", fill=lambda rows: rows + 20_000)
    with open_query(release) as q:
        identifier = _ids(q, [_both_kinds(release, release / "data.zarr")[0]])[0]
        n_reads.clear()
        found = q.lookup([identifier], ["b"])
    assert found.count == 1 and str(found["n_basis"][0]) == "stored"
    assert n_reads, "the flagged cell's N is read"
    assert all(path.endswith("/n/c/0/0") for path in n_reads), n_reads


# ── Hybrid ────────────────────────────────────────────────────────────────


def test_a_hybrid_merges_dense_and_overflow_rows_under_one_rule() -> None:
    panel = np.load(dense_to_shared_path(HYBRID))
    with open_query(HYBRID) as q:
        found = q.analysis("b")
        _expect(found, _hybrid_stored())
        assert set(found["n_basis"].tolist()) == {"stored", "fallback"}
        overflow = q.analysis("d")
        assert overflow.count and not np.isin(overflow["variant_index"], panel).any()
        _expect(overflow, _hybrid_stored())
        dense_ids = _ids(q, _both_kinds(HYBRID, HYBRID / "dense" / "data.zarr", panel))
        off = [int(v) for v in overflow["variant_index"][:2]]
        found = q.lookup([*dense_ids, *_ids(q, off)], ["b", "d", "a"])
        assert {"stored", "fallback", "analysis_level"} <= set(found["n_basis"].tolist())
        _expect(found, _hybrid_stored())
        for identifier in [*dense_ids, *_ids(q, off)]:
            _expect(q.phewas(identifier), _hybrid_stored())
        _expect(q.range_phewas("1", 1, 300_000_000), _hybrid_stored())
        _expect(q.top_hits(threshold=5e-4), _hybrid_stored())
        empty = q.lookup([], ["b"])
        assert len(empty["n"]) == 0 and len(empty["n_basis"]) == 0


@pytest.mark.parametrize(
    ("release", "stored_of"),
    [(DENSE, _dense_stored), (HYBRID, _hybrid_stored)],
    ids=["dense", "hybrid"],
)
def test_several_analyses_carry_n_once_on_every_row(
    release: Path, stored_of: Callable[[], Callable[[int, int], float]]
) -> None:
    """`analysis` over several Analyses, and `top_hits` over several (`analysis_ids`), plain
    and clumped, derive `n` and `n_basis` once, from the rows they return, as one Analysis's
    answer does: by the one rule, the singles' rows joined in the order asked."""
    with open_query(release) as q:
        many = q.analysis(["b", "a"])
        _expect(many, stored_of())
        singles = [q.analysis("b"), q.analysis("a")]
        assert many.count == sum(one.count for one in singles)
        for key in ("variant_index", "analysis_index", "n", "n_basis"):
            np.testing.assert_array_equal(
                many[key], np.concatenate([one[key] for one in singles]), err_msg=key
            )
        hits = q.top_hits(analysis_ids=["b", "a"], threshold=5e-4)
        assert set(hits["n_basis"].tolist()) == {"stored", "analysis_level"}
        _expect(hits, stored_of())
        clumped = q.top_hits(analysis_ids=["b", "a"], clump=True).associations
        assert {0, 1} <= set(clumped["analysis_index"].tolist())
        _expect(clumped, stored_of())


def test_a_hybrid_s_overflow_row_of_a_flagged_analysis_returns_its_plane_s_n(
    tmp_path: Path, n_reads: list[str]
) -> None:
    """`d` flagged, with its Overflow N in the plane and an all-missing grid column: the
    Overflow rows follow the rule the Dense rows do (the plane's N, else `sample_size`)."""
    release = _copy(HYBRID, tmp_path)
    want = _flag_d(release)
    with open_query(release) as q:
        assert q.analysis("a").count
        found = q.analysis("d")
        assert found.count == len(want)
        for v, n, basis in zip(found["variant_index"], found["n"], found["n_basis"], strict=True):
            stored = want[int(v)]
            assert (float(n), str(basis)) == (
                (SAMPLE_SIZE, "fallback") if np.isnan(stored) else (stored, "stored")
            )
        b = q.analysis("b")
        _expect(b, _hybrid_stored(release))
        # The Overflow's plane is read for the flagged Analysis's rows alone.
        n_reads.clear()
        q.analysis("a")
        q.lookup(_ids(q, list(want)), ["a"])
        assert n_reads == []
        q.lookup(_ids(q, list(want)), ["d"])
        assert _overflow_plane(n_reads) and len(_overflow_plane(n_reads)) == len(n_reads)


def test_a_ragged_release_reads_its_plane_as_before(
    built_0_4: Callable[[str], Path], n_reads: list[str]
) -> None:
    """The gate is a Hybrid's alone: a Ragged release's every read carries its plane."""
    with open_query(built_0_4("ragged_completed")) as q:
        first = q.analyses_table()[0]["analysis_id"]
        found = q.analysis(first)
        assert _overflow_plane(n_reads), n_reads
        n_reads.clear()
        q.phewas(_ids(q, [int(found["variant_index"][0])])[0])
        assert any("/by_variant/n/" in path for path in n_reads), n_reads


# ── completed: observed n beside effective_n ──────────────────────────────


@pytest.mark.parametrize("name", ["dense_completed", "hybrid_completed"])
def test_a_completed_release_s_fallback_n_is_sample_size_not_the_reference_n(name: str) -> None:
    """Bundle 9's completed releases keep `b`'s N and record its `completion_reference_n`,
    9,800, beside its `sample_size`, 10,000. `n` is the observed sample size: a row of `b`
    with no stored N (an observed row missing it, or an imputed row, whose grid cell holds
    the missing code) falls back to `sample_size` (ADR 0006 §2), and the reference N is
    `effective_n`'s alone, returned under its own name (§7; spec §8). Every read path."""
    release = RELEASES / name
    stored = _dense_stored(release) if name == "dense_completed" else _hybrid_stored(release)
    with open_query(release) as q:
        found = q.analysis("b")
        _expect(found, stored)
        imputed = found["association_status"] == "imputed"
        assert imputed.any() and set(found["n_basis"][imputed].tolist()) == {"fallback"}
        codes = np.rint(found["r2_pred"][imputed] * 254)
        assert (found["effective_n"][imputed] == 9_800 * codes / 254).all()
        ids = _ids(q, found.variant_index[imputed][:3])
        _expect(q.lookup(ids, ["a", "b", "c"]), stored)
        _expect(q.phewas(ids[0]), stored)
        _expect(q.top_hits(threshold=5e-4), stored)


# ── no N declared ─────────────────────────────────────────────────────────


def _without_n(name: str, tmp_path: Path) -> Path:
    """A copy of the 0.4.0 bundle's `name` that declares no per-variant N, as one built
    before #585 does: no grid, no plane, and `b` `analysis_level`. Bundle 9's completed
    releases keep `b`'s N, so the bundle itself holds no 0.4.0 Dense or Hybrid release
    without N."""
    release = _copy(RELEASES / name, tmp_path)
    _set_analysis(release, "b", sample_size_scope="analysis_level")
    drop_n(release)
    return release


@pytest.mark.parametrize(
    "release",
    [
        "dense_completed",
        "hybrid_completed",
        BUNDLES["0.3.0"] / "releases" / "dense_observed",
        BUNDLES["0.3.0"] / "releases" / "hybrid_observed",
    ],
    ids=lambda p: f"0.4.0/{p}" if isinstance(p, str) else f"{p.parents[1].name}/{p.name}",
)
def test_a_release_declaring_no_n_answers_without_the_keys(
    release: Path | str, tmp_path: Path
) -> None:
    if isinstance(release, str):
        release = _without_n(release, tmp_path)
    with open_query(release) as q:
        ids = list(q.analyses_table())
        first = q.analyses_table()[ids[0]]["analysis_id"]
        for found in (q.analysis(first), q.lookup([], [first])):
            assert "n" not in found and "n_basis" not in found
            assert found.n is None and found.n_basis is None


def test_a_ragged_release_s_n_is_unchanged(built_0_4: Callable[[str], Path]) -> None:
    with open_query(built_0_4("ragged_completed")) as q:
        found = q.analysis(q.analyses_table()[0]["analysis_id"])
        assert "n" in found and "n_basis" not in found


# ── a damaged release ─────────────────────────────────────────────────────


def _damaged_scope_unflagged(release: Path) -> None:
    _set_analysis(release, "b", sample_size_scope="analysis_level")


def _damaged_scope_no_column(release: Path) -> None:
    _set_analysis(release, "a", sample_size_scope="variant_level")


def _damaged_scope_unknown(release: Path) -> None:
    _set_analysis(release, "c", sample_size_scope="per_row")


def _damaged_absent(release: Path) -> None:
    shutil.rmtree(release / "data.zarr" / "n")


def _damaged_shape(release: Path) -> None:
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    rows = group["n"].shape[0]
    del group["n"]
    group.create_array("n", shape=(rows - 1, 1), dtype="uint32", fill_value=N_MISSING)


def _damaged_fill(release: Path) -> None:
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    _replace_array(group, "n", np.asarray(group["n"][:]), fill_value=0)


def _damaged_dtype(release: Path) -> None:
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    _replace_array(group, "n", np.asarray(group["n"][:]).astype(np.uint64))


def _damaged_declares_plane(release: Path) -> None:
    _manifest_encoding(release / "manifest.json", lambda e: e.update(n={"kind": "uint32"}))


@pytest.mark.parametrize(
    ("damage", "fault"),
    [
        (_damaged_scope_unflagged, r"column.*b.*not .*variant_level"),
        (_damaged_scope_no_column, r"\ba\b.*variant_level.*no column"),
        (_damaged_scope_unknown, r"sample_size_scope 'per_row'"),
        (_damaged_absent, r"no n array"),
        (_damaged_shape, r"shape"),
        (_damaged_fill, r"fill_value 0"),
        (_damaged_dtype, r"n grid is uint64"),
        (_damaged_declares_plane, r"Dense Store Release .*declares an n plane"),
    ],
    ids=["column-for-unflagged", "flagged-without-column", "unknown-scope", "absent", "shape",
         "fill", "dtype", "declares-plane"],
)
def test_a_damaged_dense_release_is_refused_naming_the_fault(
    tmp_path: Path, damage: Callable[[Path], None], fault: str
) -> None:
    release = _copy(DENSE, tmp_path)
    damage(release)
    with pytest.raises(ValueError, match=fault):
        with open_query(release) as q:
            q.analysis("b")


def test_a_hybrid_declaring_n_in_one_component_only_is_refused(tmp_path: Path) -> None:
    release = _copy(HYBRID, tmp_path)
    manifest = release / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    del data["encoding"]["n"]
    manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
    shutil.rmtree(release / "data.zarr" / "ragged" / "n")
    shutil.rmtree(release / "data.zarr" / "ragged" / "by_variant" / "n")
    with pytest.raises(ValueError, match="both components or neither"):
        with open_query(release) as q:
            q.analysis("b")


def _flag_d(release: Path) -> dict[int, float]:
    """Flag `d` in the Hybrid copy at `release`: an all-missing grid column, and its Overflow
    rows' N in the plane (`70_000 + v`, missing on its first row). Each Overflow variant's
    stored N, NaN where none is stored."""
    _flag_with_column(release, "d", release / "dense" / "data.zarr", fill=None)
    ragged = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]
    offsets = np.asarray(ragged["offsets"][:])
    variants = np.asarray(ragged["variant_index"][:])
    codes = np.asarray(ragged["n"][:])
    start, stop = int(offsets[3]), int(offsets[4])
    want = {}
    for p in range(start, stop):
        v = int(variants[p])
        codes[p] = N_MISSING if p == start else 70_000 + v
        want[v] = np.nan if p == start else float(70_000 + v)
    ragged["n"][...] = codes
    return want


def _replace_array(group: Any, name: str, values: np.ndarray, **options: Any) -> None:
    del group[name]
    made = group.create_array(name, shape=values.shape, dtype=values.dtype, **options)
    made[...] = values




def _hybrid_plane_float32(release: Path) -> None:
    ragged = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]
    _replace_array(ragged, "n", np.asarray(ragged["n"][:]).astype(np.float32))


def _hybrid_plane_short(release: Path) -> None:
    ragged = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]
    _replace_array(ragged, "n", np.asarray(ragged["n"][:1]))


def _hybrid_copy_short(release: Path) -> None:
    copy = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]["by_variant"]
    _replace_array(copy, "n", np.asarray(copy["n"][:1]))


def _hybrid_copy_int64(release: Path) -> None:
    copy = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]["by_variant"]
    _replace_array(copy, "n", np.asarray(copy["n"][:]).astype(np.int64))


def _hybrid_plane_absent(release: Path) -> None:
    shutil.rmtree(release / "data.zarr" / "ragged" / "n")


def _hybrid_copy_absent(release: Path) -> None:
    shutil.rmtree(release / "data.zarr" / "ragged" / "by_variant" / "n")


def _hybrid_root_declares_grid(release: Path) -> None:
    _manifest_encoding(
        release / "manifest.json",
        lambda e: e.update(n_grid={"kind": "uint32", "analysis_index": [1]}),
    )


def _hybrid_dense_declares_plane(release: Path) -> None:
    _manifest_encoding(
        release / "dense" / "manifest.json", lambda e: e.update(n={"kind": "uint32"})
    )


@pytest.mark.parametrize(
    ("damage", "fault"),
    [
        (_hybrid_plane_float32, r"n plane .*float32"),
        (_hybrid_plane_short, r"n plane .*shape"),
        (_hybrid_copy_short, r"by_variant/n .*shape"),
        (_hybrid_copy_int64, r"by_variant/n .*int64"),
        (_hybrid_root_declares_grid, r"root .*n_grid"),
        (_hybrid_dense_declares_plane, r"Dense Component .*declares an n plane"),
        (drop_n, r"\bb\b.*variant_level.*declares no per-variant N"),
        (_hybrid_plane_absent, r"declares an n plane but .* no n array"),
        (_hybrid_copy_absent, r"by_variant/n is present on one side only"),
    ],
    ids=["plane-dtype", "plane-shape", "copy-shape", "copy-dtype", "root-grid", "dense-plane",
         "flagged-without-n", "plane-absent", "copy-absent"],
)
def test_a_damaged_hybrid_is_refused_on_opening(
    tmp_path: Path, damage: Callable[[Path], None], fault: str
) -> None:
    release = _copy(HYBRID, tmp_path)
    damage(release)
    with pytest.raises(ValueError, match=fault):
        open_query(release).close()


@pytest.mark.parametrize("name", ["ragged_observed", "ragged_completed"])
def test_a_ragged_release_declaring_an_n_grid_is_refused_on_opening(
    tmp_path: Path, name: str
) -> None:
    """Only a Dense component declares `n_grid` (spec §6a): a Ragged release that declares it
    is refused when it is opened, as a Hybrid root that declares it is (`root-grid` above),
    never read as if the declaration were not there (final review of PR #72: `b` returned
    331 rows without `n`)."""
    release = _copy(RELEASES / name, tmp_path)
    _manifest_encoding(
        release / "manifest.json",
        lambda e: e.update(n_grid={"kind": "uint32", "analysis_index": [1]}),
    )
    with pytest.raises(ValueError, match=r"Ragged .*declares an n grid \(encoding.n_grid\)"):
        open_query(release).close()


def test_a_dense_release_with_a_flagged_analysis_and_no_n_is_refused_on_opening(
    tmp_path: Path,
) -> None:
    release = _copy(DENSE, tmp_path)
    drop_n(release)
    with pytest.raises(ValueError, match=r"\bb\b.*variant_level.*declares no per-variant N"):
        open_query(release).close()


@pytest.mark.parametrize("name", ["dense_completed", "hybrid_completed"])
@pytest.mark.parametrize("scope", ["per_row", ""])
def test_a_0_4_0_release_without_n_refuses_a_scope_it_cannot_read(
    tmp_path: Path, name: str, scope: str
) -> None:
    """A 0.4.0 Dense or Hybrid release states every Analysis's scope whether or not it keeps
    N (spec §8); one that is neither scope, blank included, is refused by the one parser."""
    release = _copy(RELEASES / name, tmp_path)
    _set_analysis(release, "a", sample_size_scope=scope)
    with pytest.raises(ValueError, match=rf"\ba\b.*sample_size_scope {scope!r}"):
        open_query(release).close()


def test_a_dense_grid_code_of_zero_is_refused_never_stored(tmp_path: Path) -> None:
    release = _copy(DENSE, tmp_path)
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    codes = np.asarray(group["n"][:])
    codes[np.flatnonzero(codes[:, 0] != N_MISSING)[0], 0] = 0
    group["n"][...] = codes
    with open_query(release) as q:
        with pytest.raises(ValueError, match="code 0"):
            q.analysis("b")


def test_an_overflow_code_of_zero_is_refused_never_stored(tmp_path: Path) -> None:
    release = _copy(HYBRID, tmp_path)
    _flag_d(release)
    ragged = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]
    codes = np.asarray(ragged["n"][:])
    codes[int(ragged["offsets"][3]) + 1] = 0
    ragged["n"][...] = codes
    with open_query(release) as q:
        with pytest.raises(ValueError, match="code 0"):
            q.analysis("d")


def test_the_sequence_reader_s_strict_gather_refuses_a_pair_it_does_not_hold() -> None:
    """`RaggedCSRReader.n_pairs(strict=True)`, the one gather a Hybrid's Overflow reads N
    through, refuses a pair the sequence lacks; unstrict, as Ragged reads it, it is NaN."""
    with open_query(HYBRID) as q:
        csr = q._csr
        held = q.analysis("d")
        vi = np.array([int(held["variant_index"][0]), 0], dtype=np.int64)
        ai = np.array([3, 0], dtype=np.int64)  # Analysis a holds no Overflow row
        assert np.isnan(csr.n_pairs(vi, ai, expect_spaces=csr.spaces)[1])
        with pytest.raises(ValueError, match=r"does not hold \(variant 0, Analysis 0\)"):
            csr.n_pairs(vi, ai, expect_spaces=csr.spaces, strict=True)


def test_a_by_variant_row_of_a_flagged_pair_the_sequence_lacks_is_refused(
    tmp_path: Path,
) -> None:
    """A by-variant entry naming `b` (flagged, with no Overflow row) at an Overflow variant:
    the sequence holds no such pair, so its N cannot be read, and the read raises."""
    release = _copy(HYBRID, tmp_path)
    _flag_d(release)
    copy = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]["by_variant"]
    analyses = np.asarray(copy["analysis_index"][:])
    analyses[0] = 1
    copy["analysis_index"][...] = analyses
    offsets = np.asarray(copy["offsets"][:])
    variant = int(np.searchsorted(offsets, 0, side="right") - 1)
    with open_query(release) as q:
        with pytest.raises(ValueError, match="does not hold"):
            q.phewas(_ids(q, [variant])[0])


def test_phewas_of_a_by_variant_row_the_sequence_lacks_exits_3_naming_the_pair(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The damage above, asked on the command line: a refusal of the release, not a bug.
    Exit 3, one stderr line naming the pair the sequence lacks, nothing on stdout; it exited 70
    (review of 0f0d653). The error is `UnheldSequencePair`, which the command line refuses by
    name: no other `ValueError` is (`test_a_bug_after_opening_is_not_a_refusal`)."""
    from ogquery.cli import main
    from ogquery.csr import UnheldSequencePair

    release = _copy(HYBRID, tmp_path)
    _flag_d(release)
    copy = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]["by_variant"]
    analyses = np.asarray(copy["analysis_index"][:])
    analyses[0] = 1
    copy["analysis_index"][...] = analyses
    offsets = np.asarray(copy["offsets"][:])
    variant = int(np.searchsorted(offsets, 0, side="right") - 1)
    with open_query(release) as q:
        cpra = _ids(q, [variant])[0]
        with pytest.raises(UnheldSequencePair):
            q.phewas(cpra)
    assert main(["phewas", "-s", str(release), cpra, "--format", "tsv"]) == 3
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1
    assert f"does not hold (variant {variant}, Analysis 1)" in captured.err


# ── the Overflow N gather's reads (review of 0f0d653) ─────────────────────


def _rechunked_overflow(release: Path) -> dict[int, float]:
    """`_flag_d` in the Hybrid copy at `release`, with its Overflow sequence's `variant_index`
    rewritten in chunks of one row: `d`'s ten rows, the whole sequence, are ten chunks, one
    store key each. Returns `_flag_d`'s oracle."""
    want = _flag_d(release)
    ragged = zarr.open_group(str(release / "data.zarr" / "ragged"), mode="r+")
    values = np.asarray(ragged["variant_index"][:])
    assert len(values) == 10
    _replace_array(ragged, "variant_index", values, chunks=(1,), fill_value=0)
    return want


class _SequenceReads:
    """The Overflow sequence's `variant_index` chunks a test's reads.chunks take, by store path: the
    store hands `store_reads` a key relative to the array, so its path names the array."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._all = store_reads(monkeypatch, lambda key: True)

    def clear(self) -> None:
        self._all.clear()

    @property
    def chunks(self) -> list[str]:
        return [path for path in self._all if "/ragged/variant_index/c/" in path]


def _sequence_chunk_reads(monkeypatch: pytest.MonkeyPatch) -> _SequenceReads:
    return _SequenceReads(monkeypatch)


#: The most chunks a bounded search of a ten-chunk segment reads.chunks for one variant: the halving
#: over ten chunks' tails, ceil(log2 10) = 4, and the chunk it lands in, each read once.
_ONE_SEARCH = 5


def test_a_sparse_overflow_n_gather_reads_a_bounded_search_not_the_segment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`n_pairs`, the strict gather a Hybrid's Overflow reads N through, read its Analysis's
    whole `variant_index` segment to place one pair: ten chunks for one cell. A few pairs are
    now placed by a bounded search of the segment, at most `_ONE_SEARCH` chunks each, every
    chunk read once; a duplicate pair is one search, an empty request reads nothing, an absent
    pair is NaN or, strict, refused by name, and an Analysis with no rows reads nothing. The
    N are `_flag_d`'s literals."""
    from ogquery.csr import UnheldSequencePair

    release = _copy(HYBRID, tmp_path)
    want = _rechunked_overflow(release)
    held = sorted(want)
    with open_query(release) as q:
        csr = q._csr
        reads = _sequence_chunk_reads(monkeypatch)

        def gathered(vi: list[int], ai: list[int], **strict: bool) -> np.ndarray:
            reads.clear()
            return csr.n_pairs(
                np.array(vi, dtype=np.int64), np.array(ai, dtype=np.int64),
                expect_spaces=csr.spaces, **strict,
            )  # fmt: skip

        for v in held:
            np.testing.assert_array_equal(gathered([v], [3], strict=True), [want[v]])
            chunks = reads.chunks
            assert 0 < len(chunks) <= _ONE_SEARCH and len(set(chunks)) == len(chunks), (v, chunks)
        np.testing.assert_array_equal(
            gathered([held[4], held[4]], [3, 3], strict=True), [want[held[4]]] * 2
        )
        chunks = reads.chunks
        assert len(chunks) <= _ONE_SEARCH and len(set(chunks)) == len(chunks)
        assert len(gathered([], [])) == 0 and reads.chunks == []
        absent = held[4] + 1  # between two of `d`'s variants
        assert np.isnan(gathered([absent], [3])).all() and len(reads.chunks) <= _ONE_SEARCH
        # `a` holds no Overflow row: nothing to search.
        assert np.isnan(gathered([held[0]], [0])).all() and reads.chunks == []
        with pytest.raises(UnheldSequencePair, match=rf"\(variant {absent}, Analysis 3\)"):
            gathered([held[2], absent], [3, 3], strict=True)


def test_a_dense_overflow_n_gather_reads_each_chunk_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A gather of an Analysis's every Overflow row, as `analysis` asks, reads its segment as
    one slice, each chunk once, and searches nothing: ten searches would issue a read per
    chunk where the slice issues one read of them all."""
    from ogquery.csr import RaggedCSRReader

    release = _copy(HYBRID, tmp_path)
    want = _rechunked_overflow(release)
    held = np.array(sorted(want), dtype=np.int64)
    searched: list[int] = []
    first = RaggedCSRReader._first_position

    def counted(self: Any, lo: int, hi: int, target: int, *rest: Any) -> int:
        searched.append(target)
        return first(self, lo, hi, target, *rest)

    monkeypatch.setattr(RaggedCSRReader, "_first_position", counted)
    with open_query(release) as q:
        csr = q._csr
        reads = _sequence_chunk_reads(monkeypatch)
        got = csr.n_pairs(held[::-1], np.full(10, 3), expect_spaces=csr.spaces, strict=True)
        np.testing.assert_array_equal(got, [want[int(v)] for v in held[::-1]])
        assert len(reads.chunks) == len(set(reads.chunks)) == 10
        assert searched == []
        csr.n_pairs(held[:1], np.full(1, 3), expect_spaces=csr.spaces, strict=True)
        assert searched == [int(held[0])]


def test_a_phewas_of_an_overflow_variant_reads_a_bounded_search_for_its_n(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reviewed path end to end: a PheWAS of one Overflow variant reads its rows from the
    by-variant copy and their N through the strict gather, which read all ten chunks of `d`'s
    segment; it reads at most `_ONE_SEARCH`, and the N is `_flag_d`'s literal (its first
    variant, which stores none, answers `d`'s `sample_size`, so it is not asked)."""
    release = _copy(HYBRID, tmp_path)
    want = _rechunked_overflow(release)
    held = [v for v in sorted(want) if np.isfinite(want[v])]
    with open_query(release) as q:
        identifiers = _ids(q, held)
        reads = _sequence_chunk_reads(monkeypatch)
        for v, cpra in zip(held, identifiers, strict=True):
            reads.clear()
            found = q.phewas(cpra)
            np.testing.assert_array_equal(found["n"], [want[v]])
            assert 0 < len(reads.chunks) <= _ONE_SEARCH, (v, reads.chunks)


# ── resolved rows ─────────────────────────────────────────────────────────


def test_a_resolved_row_carries_n_and_its_basis(tmp_path: Path) -> None:
    """The expected N come from this test's own literals, written into a copy's grid: `b`'s
    cell at variant v holds `70_000 + v`, or none where v is a multiple of 3, and `b`'s
    `sample_size` is the non-whole 12345.5, which a fallback row carries as it is."""
    release = _copy(DENSE, tmp_path)
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    rows = np.arange(group["n"].shape[0])
    codes = np.where(rows % 3 == 0, N_MISSING, 70_000 + rows).astype(np.uint32)
    group["n"][...] = codes[:, None]
    _set_analysis(release, "b", sample_size="12345.5")
    with open_query(release) as q:
        present = np.flatnonzero(
            np.asarray(zarr.open_group(str(release / "data.zarr"), mode="r")["z"][:, 1])
            != np.iinfo(np.int16).min
        )
        wanted = [int(v) for v in present[:12]]
        assert {v % 3 == 0 for v in wanted} == {True, False}
        found = q.lookup(_ids(q, wanted), ["a", "b"])
        rows_out = list(q.resolve(found))
    assert len(rows_out) == found.count
    seen = set()
    for row, v, a in zip(rows_out, found["variant_index"], found["analysis_index"], strict=True):
        v, a = int(v), int(a)
        if a == 0:
            want: tuple[object, str] = (10_000, "analysis_level")
        elif v % 3 == 0:
            want = (12345.5, "fallback")
        else:
            want = (70_000 + v, "stored")
        assert (row["n"], row["n_basis"]) == want, (v, a, row)
        assert type(row["n"]) is type(want[0])
        seen.add(want[1])
    assert seen == {"stored", "fallback", "analysis_level"}


def _top_hits_tsv(
    capsys: pytest.CaptureFixture[str], *argv: str
) -> tuple[list[str], list[dict[str, str]]]:
    from ogquery.cli import main

    assert main(["top-hits", *argv]) == 0
    out = capsys.readouterr().out.splitlines()
    header = out[0].split("\t")
    return header, [dict(zip(header, line.split("\t"), strict=True)) for line in out[1:]]


@pytest.mark.parametrize("clump", [False, True], ids=["unclumped", "clumped"])
@pytest.mark.parametrize("release", [DENSE, HYBRID], ids=["dense", "hybrid"])
def test_the_top_hits_tsv_carries_n_and_its_basis(
    capsys: pytest.CaptureFixture[str], release: Path, clump: bool
) -> None:
    """`ogquery top-hits` writes `n` and, after it, `n_basis`, as resolved, for the stored
    Clumps' answer (the default) and with `--unclumped`, for an unflagged and a flagged
    Analysis."""
    for analysis in ("a", "b"):
        header, rows = _top_hits_tsv(
            capsys, "-s", str(release), analysis,
            *([] if clump else ["--unclumped", "--threshold", "5e-4"]),
        )
        assert header[header.index("n") + 1] == "n_basis", header
        with open_query(release) as q:
            hits = q.top_hits(analysis_id=analysis, threshold=5e-8 if clump else 5e-4)
            want = {
                str(r["cpra"]): (float(r["n"]), str(r["n_basis"])) for r in q.resolve(hits)
            }
        assert rows and (clump or len(rows) == hits.count)
        assert {row["cpra"]: (float(row["n"]), row["n_basis"]) for row in rows} == {
            row["cpra"]: want[row["cpra"]] for row in rows
        }
        bases = {row["n_basis"] for row in rows}
        assert bases == {"analysis_level" if analysis == "a" else "stored"}


@pytest.mark.parametrize(
    ("release", "stored_of"),
    [(DENSE, _dense_stored), (HYBRID, _hybrid_stored)],
    ids=["dense", "hybrid"],
)
def test_the_gwas_tsv_carries_n_and_its_basis(
    capsys: pytest.CaptureFixture[str],
    release: Path,
    stored_of: Callable[[], Callable[[int, int], float]],
) -> None:
    """`ogquery gwas` of a flagged and an unflagged Analysis writes each row's `n` and
    `n_basis` by the one rule, in the order asked."""
    from ogquery.cli import main

    assert main(["gwas", "-s", str(release), "b", "a", "--format", "tsv"]) == 0
    out = capsys.readouterr().out.splitlines()
    header = out[0].split("\t")
    rows = [dict(zip(header, line.split("\t"), strict=True)) for line in out[1:]]
    stored = stored_of()
    with open_query(release) as q:
        index = {str(r["cpra"]): v for v, r in q.variants_table().items()}
    sizes = {"a": SAMPLE_SIZE}
    assert [row["analysis_id"] for row in rows] == sorted(
        (row["analysis_id"] for row in rows), key=["b", "a"].index
    )
    seen = set()
    for row in rows:
        want_n = sizes.get(row["analysis_id"], stored(index[row["cpra"]], 1))
        basis = "analysis_level" if row["analysis_id"] == "a" else (
            "fallback" if np.isnan(want_n) else "stored"
        )
        if basis == "fallback":
            want_n = SAMPLE_SIZE
        assert (float(row["n"]), row["n_basis"]) == (want_n, basis), row
        seen.add(basis)
    assert seen == {"stored", "fallback", "analysis_level"}


def test_gwas_on_a_stored_n_code_0_exits_3_printing_nothing(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A stored N code of 0 on a returned row is a refusal (spec §6a): exit 3, one stderr
    line naming the code, nothing on stdout; an Analysis that reads no N array answers."""
    from ogquery.cli import main

    release = _copy(DENSE, tmp_path)
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    codes = np.asarray(group["n"][:])
    codes[np.flatnonzero(codes[:, 0] != N_MISSING)[0], 0] = 0
    group["n"][...] = codes
    assert main(["gwas", "-s", str(release), "b", "--format", "tsv"]) == 3
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1
    assert captured.err.startswith("ogquery: ") and "code 0" in captured.err
    assert main(["gwas", "-s", str(release), "a", "--format", "tsv"]) == 0
    assert capsys.readouterr().out.count("\tanalysis_level\t") > 0


def test_the_top_hits_tsv_of_a_ragged_n_plane_carries_n_and_no_basis(
    capsys: pytest.CaptureFixture[str], built_0_4: Callable[[str], Path]
) -> None:
    """A Ragged release with an `n` plane: `n` is the count the fixture stored for each
    observed cell (`source_n`), and `n_basis`, which only a Dense or Hybrid release gives, is
    NA (ADR 0005, decision 18)."""
    from format_0_4 import source_n

    release = built_0_4("ragged_completed")
    _, rows = _top_hits_tsv(capsys, "-s", str(release), "a", "--unclumped")
    with open_query(release) as q:
        hits = q.top_hits(analysis_id="a")
    assert len(rows) == hits.count
    observed = [
        (row["n"], str(source_n(int(v), 0)))
        for row, v in zip(rows, hits.variant_index, strict=True)
        if row["association_status"] == "observed"
    ]
    assert observed and all(got == want for got, want in observed)
    assert {row["n_basis"] for row in rows} == {"NA"}


def test_the_top_hits_tsv_of_a_release_without_n_writes_na(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    release = _without_n("dense_completed", tmp_path)
    _, rows = _top_hits_tsv(
        capsys, "-s", str(release), "a", "--unclumped", "--threshold", "5e-4"
    )
    assert rows and {(row["n"], row["n_basis"]) for row in rows} == {("NA", "NA")}


# ── helpers ───────────────────────────────────────────────────────────────






def _flag_with_column(
    release: Path,
    analysis_id: str,
    data: Path,
    *,
    fill: Callable[[np.ndarray], np.ndarray] | None,
) -> None:
    """Flag `analysis_id` and give it a second column of the grid in `data` (all missing
    without `fill`), declared in that component's manifest."""
    _set_analysis(release, analysis_id, sample_size_scope="variant_level")
    index = {"a": 0, "b": 1, "c": 2, "d": 3}[analysis_id]
    group = zarr.open_group(str(data), mode="r+")
    old = np.asarray(group["n"][:])
    rows = old.shape[0]
    column = (
        np.full(rows, N_MISSING, dtype=np.uint32)
        if fill is None
        else fill(np.arange(rows)).astype(np.uint32)
    )
    del group["n"]
    made = group.create_array(
        "n", shape=(rows, 2), chunks=(rows, 1), dtype="uint32", fill_value=N_MISSING
    )
    made[...] = np.column_stack([old[:, 0], column])
    manifest = data.parent / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["encoding"]["n_grid"]["analysis_index"] = sorted([1, index])
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
