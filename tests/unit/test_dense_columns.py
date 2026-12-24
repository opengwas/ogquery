"""Whole Analyses read together, by row band and chunk column group (opengwas/ogquery#58,
opengwas/opengwasdb#599).

The fixture is the 0.4.0 bundle's completed Hybrid (`tests/contract/0.4.0`), copied
(`release_edits.copy_release`) and regrouped: its Dense Component's planes rechunked to 40
rows by 3 Analyses, so its four Analyses lie in two chunk column groups, the second partial,
and its 334 rows in nine bands, the last partial. EAF exceptions and Z overflows are written
on the groups' edge columns at the bands' edge rows, on cells that hold an association; the
Overflow keeps its rows. The bundle is never written.

The oracle is each Analysis read alone through the column reads the facade used before #58
(`DenseZPlane.column`, `DenseEafPlane.read_column`, `DenseSePlane.column`), which
`DenseGridReader._analysis` still takes where the bands are read in this process.
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import zarr
from contract_reader import BUNDLES, open_query
from forking import FORK, WORKERS, needs_fork
from release_edits import copy_release
from store_reads import store_reads

from ogquery import banded, digests
from ogquery.associations import dense_columns
from ogquery.associations.dense_columns import chunk_groups, holding_analyses
from ogquery.encoding.plan import EAF_ABSENT, EAF_EXCEPTION, Z_MISSING, Z_OVERFLOW

HYBRID = BUNDLES["0.4.0"] / "releases" / "hybrid_completed"
ROWS, COLS = 40, 3
#: Planes rechunked, and whose chunks the read-count test counts.
PLANES = ("z", "se", "eaf", "r2_pred", "n")
#: The first column group's edge columns: the fixture's fourth Analysis, alone in the
#: partial group, has no Dense cell (it is Overflow-only), so the edges written are these.
EDGE_COLS = (0, COLS - 1)


def _rewrite(
    group: Any,
    name: str,
    values: np.ndarray,
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None = None,
) -> None:
    old = group[name]
    fill, attributes = old.fill_value, dict(old.attrs)
    del group[name]
    made = group.create_array(
        name, shape=values.shape, dtype=values.dtype, chunks=chunks, shards=shards,
        fill_value=fill, attributes=attributes,
    )
    made[...] = values


def _regrouped(tmp_path: Path, source: Path = HYBRID) -> Path:
    release = copy_release(source, tmp_path)
    group = zarr.open_group(str(release / "dense" / "data.zarr"), mode="r+")
    z, eaf = np.asarray(group["z"][:]), np.asarray(group["eaf"][:])
    n_analyses = z.shape[1]
    eaf_at, z_at = [], []
    held = (z != Z_MISSING) & (eaf != EAF_ABSENT) & (eaf != EAF_EXCEPTION)
    for lo in range(0, z.shape[0], ROWS):
        for col in EDGE_COLS:
            rows = lo + np.flatnonzero(held[lo : lo + ROWS, col])
            for row in sorted({int(rows[0]), int(rows[-1])} if len(rows) else set()):
                eaf_at.append(row * n_analyses + col)
                eaf[row, col] = EAF_EXCEPTION
                if row % 2 == 0:
                    z[row, col] = Z_OVERFLOW
                    z_at.append(row * n_analyses + col)
    assert len(eaf_at) >= 6 and z_at, "the fixture holds associations at the edges"
    for name in (plane for plane in PLANES if plane in group):
        values = {"z": z, "eaf": eaf}.get(name)
        values = np.asarray(group[name][:]) if values is None else values
        _rewrite(group, name, values, (ROWS, min(COLS, values.shape[1])))
    for index, value, at, of in (
        ("eaf_exception_index", "eaf_exception_value", eaf_at, lambda p: 0.0625 + p / 8192),
        ("z_overflow_index", "z_overflow_value", z_at, lambda p: 70.0 + p / 64),
    ):
        positions = np.asarray(sorted(at), dtype=np.int64)
        _rewrite(group, index, positions, (2,))
        _rewrite(group, value, np.asarray([of(p) for p in positions], dtype=np.float32), (2,))
    return release


@pytest.fixture
def regrouped(tmp_path: Path) -> Path:
    return _regrouped(tmp_path)


@pytest.fixture
def serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bands read in this process, so an Analysis read alone takes the column reads (the
    oracle) and a spy on the store sees every read."""
    monkeypatch.setattr(banded, "DEFAULT_WORKERS", 1)


def _ids(q: Any) -> list[str]:
    return [row["analysis_id"] for _, row in sorted(q.analyses_table().items())]


def _same(a: Any, b: Any) -> bool:
    """Equal arrays, byte for byte: dtype, shape and every value, NaN payloads included."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype == object:
        return bool(a.tolist() == b.tolist())
    return a.tobytes() == b.tobytes()


def _answers(q: Any, ids: list[str]) -> dict[tuple[str, bool], dict[str, Any]]:
    return {
        (a, o): dict(q.analysis(a, observed_only=o)) for a in ids for o in (False, True)
    }


def test_the_fixture_has_two_column_groups_the_last_partial(regrouped: Path) -> None:
    group = zarr.open_group(str(regrouped / "dense" / "data.zarr"), mode="r")
    assert group["z"].chunks == (ROWS, COLS) and group["z"].shape[1] == 4
    assert chunk_groups(range(4), COLS) == [(0, 3, [0, 1, 2]), (3, 6, [3])]
    with open_query(regrouped) as q:
        found = [q.analysis(a) for a in _ids(q)]
        on_panel = [q._panel_split(f.variant_index.astype(np.int64))[0] for f in found]
    assert all(f.count for f in found)
    grid = q._dense._grid
    assert len(banded.bands_of(grid.n_variants, banded.row_unit(grid._z.array))) > 1, "bands"
    assert any((~at).any() for at in on_panel), "an Analysis has Overflow rows"


@pytest.mark.parametrize("workers", WORKERS)
@pytest.mark.parametrize(
    "cols", [[0, 1, 2, 3], [0, 2], [1], [2, 3]], ids=["all", "edges", "one", "across"]
)
def test_a_grouped_read_answers_as_each_analysis_read_alone(
    regrouped: Path, serial: None, workers: int, cols: list[int]
) -> None:
    """Every Analysis held, Observed-Only and not, answers row for row and array for array
    as it does read alone: a whole group, its two edge columns, one column, two groups; the
    partial group and band, the exceptions and overflows on the edges, the Overflow's rows
    and `n`."""
    with open_query(regrouped) as q:
        ids = [_ids(q)[c] for c in cols]
        alone = _answers(q, ids)
        with holding_analyses(q, ids, workers=workers):
            assert sorted(q._dense._grid._held) == cols
            held = _answers(q, ids)
        assert q._dense._grid._held == {}
    assert sum(len(answer["z"]) for answer in alone.values()) > 0
    for key, answer in alone.items():
        assert sorted(answer) == sorted(held[key]), key
        for name, values in answer.items():
            assert _same(values, held[key][name]), (key, name)


def test_the_exceptions_on_the_edges_are_read(regrouped: Path, serial: None) -> None:
    """The edits are seen: an exception's exact EAF and an overflow's exact Z are answered."""
    with open_query(regrouped) as q:
        found = [q.analysis(_ids(q)[col]) for col in EDGE_COLS]
    assert all(np.nanmax(np.abs(np.asarray(f["z"]))) >= 70.0 for f in found)


@needs_fork
def test_one_analysis_read_on_forked_bands_answers_as_read_alone(
    regrouped: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The single-Analysis read, its bands read on forked processes, is the column read."""
    with open_query(regrouped) as q:
        ids = _ids(q)
        monkeypatch.setattr(banded, "DEFAULT_WORKERS", 1)
        alone = _answers(q, ids)
        monkeypatch.setattr(banded, "DEFAULT_WORKERS", 2)
        assert dense_columns.reads_in_parallel(q._dense._grid)
        by_band = _answers(q, ids)
    for key, answer in alone.items():
        for name, values in answer.items():
            assert _same(values, by_band[key][name]), (key, name)


# ── each chunk read once ─────────────────────────────────────────────────────


@pytest.fixture
def dense_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every chunk of the Dense Component's planes the walk reads, as its path."""

    def keep(key: str) -> bool:
        parts = key.split("/")
        return bool(parts) and parts[0] in PLANES and parts[-1] != "zarr.json"

    return store_reads(monkeypatch, keep)


def _tagged(monkeypatch: pytest.MonkeyPatch, reads: list[str]) -> list[tuple[str, str]]:
    """The walk's Dense chunk reads, each with what read it: a whole-Analysis question
    (``analysis``), any other question, or no question (``walk``: the walk's own reads)."""
    tagged: list[tuple[str, str]] = []
    asking = {"now": "walk"}
    original = digests.questions

    def flush() -> None:
        tagged.extend((asking["now"], path) for path in reads)
        reads.clear()

    def tagging(*args: Any, **kwargs: Any) -> Iterator[digests.Question]:
        for question in original(*args, **kwargs):
            def ask(question: digests.Question = question) -> Any:
                flush()
                asking["now"] = (
                    "analysis" if digests._whole_analysis(question) is not None else "other"
                )
                try:
                    return question.ask()
                finally:
                    flush()
                    asking["now"] = "walk"

            yield replace(question, ask=ask)

    monkeypatch.setattr(digests, "questions", tagging)
    return tagged


def test_a_walk_reads_each_chunk_of_the_analyses_it_asks_once(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch, dense_reads: list[str]
) -> None:
    """The whole-Analysis questions of a walk -- every Analysis, Observed-Only and not --
    read each chunk of each Dense plane (Z, SE, EAF, `r2_pred`, `n`) once between them: not
    once per Analysis of a chunk's column group, and not once per flag."""
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    tagged = _tagged(monkeypatch, dense_reads)
    for _ in digests.projected_answers(regrouped, reference):
        pass
    tagged.extend(("walk", path) for path in dense_reads)
    mine = [path for by, path in tagged if by in ("analysis", "walk") and "/dense/" in path]
    assert mine, "the whole-Analysis questions read the Dense planes"
    counts: dict[str, int] = {}
    for path in mine:
        counts[path] = counts.get(path, 0) + 1
    again = {path: n for path, n in counts.items() if n > 1}
    assert not again, f"{len(again)} chunks read more than once, e.g. {sorted(again)[:3]}"
    planes = {path.split("/dense/data.zarr/")[1].split("/")[0] for path in mine}
    assert planes == set(PLANES), planes


# ── the walk, streamed ───────────────────────────────────────────────────────


def test_projected_answers_are_projected_arrays_one_at_a_time(regrouped: Path) -> None:
    """`projected_answers` yields what `projected_arrays` holds, in its order, and two
    releases walked in lockstep compare answer by answer."""
    with open_query(HYBRID) as q:
        reference = digests.reference_of(q)
    whole = digests.projected_arrays(HYBRID, reference)
    streamed: dict[str, dict[str, Any]] = {}
    pairs = zip(
        digests.projected_answers(HYBRID, reference),
        digests.projected_answers(regrouped, reference),
        strict=True,
    )
    differing = []
    for ours, theirs in pairs:
        assert (ours.section, ours.name) == (theirs.section, theirs.name)
        streamed.setdefault(ours.section, {})[ours.name] = ours.answer
        differing += digests.array_differences(
            {ours.section: {ours.name: ours.answer}}, {theirs.section: {theirs.name: theirs.answer}}
        )
    assert digests.array_differences(whole, streamed) == []
    for section, answers in whole.items():
        assert list(answers) == list(streamed.get(section, {})), section
    # The regrouped release's edited cells are seen through the walk.
    assert any(d.startswith("shapes/analysis/") for d in differing), differing


def test_the_variant_columns_are_the_variant_table() -> None:
    """`variant_columns` holds `variants_table()`'s rows, column by column, every value of
    the same type, on every bundle release."""
    for release in sorted((BUNDLES["0.4.0"] / "releases").iterdir()):
        with open_query(release) as q:
            table = q.variants_table()
            columns = digests.variant_columns(q)
        assert list(columns) == list(table), release.name
        for key, row in table.items():
            got = columns[key]
            assert list(got) == list(row), release.name
            for name, value in row.items():
                assert type(got[name]) is type(value) and got[name] == value, (release.name, name)


# ── n, scattered ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("workers", WORKERS)
def test_scattered_n_cells_read_by_band_are_the_coordinate_read(
    tmp_path: Path, workers: int
) -> None:
    """`read_n_cells` -- a wide scatter's `n`, by band and chunk column group -- answers each
    cell, in the order asked, as zarr's coordinate read does: across bands, groups, the
    partial last band and group, repeated cells and an unsorted order."""
    group = zarr.open_group(str(tmp_path / "n.zarr"), mode="w")
    made = group.create_array("n", shape=(334, 5), chunks=(ROWS, 2), dtype="uint32")
    made[...] = np.arange(334 * 5, dtype=np.uint32).reshape(334, 5) + 1
    array = zarr.open_group(str(tmp_path / "n.zarr"), mode="r")["n"]
    rng = np.random.default_rng(58)
    rows = rng.integers(0, 334, 500)
    cols = rng.integers(0, 5, 500)
    rows[:3], cols[:3] = [333, 0, 333], [4, 0, 4]
    want = np.asarray(array.vindex[rows, cols])
    got = dense_columns.read_n_cells(SimpleNamespace(_array=array), rows, cols, workers=workers)
    assert _same(got, want)


@pytest.mark.parametrize("workers", WORKERS)
@pytest.mark.parametrize("bounds", [(0, 1000), (7, 993), (0, 0), (40, 80)])
def test_a_slice_read_by_band_is_the_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int, bounds: tuple[int, int]
) -> None:
    """`banded.read_slice` -- a whole top-hit tier's rows -- is the slice, read whole."""
    monkeypatch.setattr(banded, "BANDED_SLICE", 1)
    group = zarr.open_group(str(tmp_path / "t.zarr"), mode="w")
    made = group.create_array("z", shape=(1000,), chunks=(10,), shards=(40,), dtype="float32")
    made[...] = np.arange(1000, dtype=np.float32) / 7
    array = zarr.open_group(str(tmp_path / "t.zarr"), mode="r")["z"]
    start, stop = bounds
    assert _same(banded.read_slice(array, start, stop, workers=workers), array[start:stop])
    assert banded.bands_of(stop, 40, start) == [
        (lo, min(hi, stop)) for lo, hi in _edges(start, stop, 40)
    ]


def _edges(start: int, stop: int, step: int) -> list[tuple[int, int]]:
    out, lo = [], start
    while lo < stop:
        hi = (lo // step + 1) * step
        out.append((lo, min(hi, stop)))
        lo = hi
    return out


def test_a_projected_walk_holds_one_answer_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """`projected_answers` lets go of an answer -- the rows asked, projected and in the
    release's own indices -- before it projects the next: a whole tier's answer is
    gigabytes on a large release, and two at once were OGS-00011's peak (opengwasdb#599)."""
    import gc
    import weakref

    release = BUNDLES["0.4.0"] / "releases" / "hybrid_completed"
    with digests.open_query(release) as q:
        reference = digests.reference_of(q)
    yielded: list[weakref.ref[np.ndarray]] = []
    apply = digests._Projector.apply

    def checked(self: Any, question: Any, answer: Any) -> Any:
        gc.collect()
        assert not [r for r in yielded if r() is not None], f"held at {question.name}"
        return apply(self, question, answer)

    monkeypatch.setattr(digests._Projector, "apply", checked)
    asked = 0
    # Each collection then walks the walk's own objects, not the whole test session's.
    gc.collect()
    gc.freeze()
    try:
        for _, _, arrays in digests.projected_answers(release, reference):
            if isinstance(arrays, dict) and isinstance(arrays.get("z"), np.ndarray):
                yielded.append(weakref.ref(arrays["z"]))
                asked += 1
            del arrays
    finally:
        gc.unfreeze()
    assert asked > 20


# ── two releases read at once (opengwas/opengwasdb#599 round 4) ──────────────


@needs_fork
def test_two_releases_read_at_once_each_answer_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two threads each read a whole Analysis of its own release on forked bands, their pools
    started together: each answer is its own release's, never the other's. Each pool's
    workers are given their read; none is published where another read could take it."""
    releases = [
        _regrouped(tmp_path / "completed"),
        _regrouped(tmp_path / "observed", BUNDLES["0.4.0"] / "releases" / "hybrid_observed"),
    ]
    monkeypatch.setattr(banded, "DEFAULT_WORKERS", 1)
    alone = []
    for release in releases:
        with open_query(release) as q:
            alone.append(dict(q.analysis(_ids(q)[0])))
    assert not _same(alone[0]["z"], alone[1]["z"]), "the releases answer differently"

    monkeypatch.setattr(banded, "DEFAULT_WORKERS", 2)
    real = multiprocessing.get_context
    together = threading.Barrier(2, timeout=60)

    def meeting(method: str | None = None) -> Any:
        if method == "fork":
            together.wait()  # both reads have started; neither has forked
        return real(method)

    monkeypatch.setattr(multiprocessing, "get_context", meeting)
    found: list[Any] = [None, None]

    def read(k: int) -> None:
        with open_query(releases[k]) as q:
            assert dense_columns.reads_in_parallel(q._dense._grid)
            try:
                found[k] = dict(q.analysis(_ids(q)[0]))
            except BaseException as error:  # the assertion below names it
                found[k] = error

    threads = [threading.Thread(target=read, args=(k,)) for k in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    for k in (0, 1):
        assert isinstance(found[k], dict), found[k]
        for name, values in alone[k].items():
            assert _same(values, found[k][name]), (releases[k].name, name)


# ── the walk's worker budget (opengwas/opengwasdb#599 round 4) ───────────────


def _tiers_rechunked(release: Path) -> Path:
    """`release` with every top-hit tier array of both components cut into chunks of two
    rows: a whole tier is several bands (`banded.read_slice`), as OGS-00011's are."""
    for root in (release / "data.zarr", release / "dense" / "data.zarr"):
        tiers = zarr.open_group(str(root), mode="r+")["top_hits"]
        for _, tier in tiers.groups():
            for name in [n for n, _ in tier.arrays() if n != "analysis_offsets"]:
                values = np.asarray(tier[name][:])
                _rewrite(tier, name, values, (2,))
    return release


@pytest.fixture
def banded_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every read that can be banded is: a whole tier, a scatter of `n` cells, the
    Overflow's pair placement, each on several workers unless a budget says otherwise."""
    monkeypatch.setattr(banded, "DEFAULT_WORKERS", 4)
    monkeypatch.setattr(banded, "BANDED_SLICE", 1)
    monkeypatch.setattr(banded, "BANDED_CELLS", 1)


@pytest.fixture
def forks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Each fork this process makes from now on."""
    made: list[int] = []
    real = getattr(os, "fork", None)
    if real is None:  # Windows: nothing here can fork, and there is nothing to spy on
        return made

    def counted() -> int:
        made.append(1)
        return real()

    monkeypatch.setattr(os, "fork", counted)
    return made


def test_a_walk_with_one_worker_forks_nothing(
    tmp_path: Path, banded_everywhere: None, forks: list[int]
) -> None:
    """`workers=1` bounds every banded read of the walk -- the whole Analyses, each whole
    top-hit tier of both components, `n`, the Overflow's placement -- to this process, on a
    Hybrid whose grid and tiers are several bands each; given two, the same walk forks."""
    release = _tiers_rechunked(_regrouped(tmp_path))
    with open_query(release) as q:
        reference = digests.reference_of(q)
    forks.clear()
    for _ in digests.projected_answers(release, reference, workers=1):
        pass
    digests.release_digests(release, workers=1)
    assert forks == []
    if FORK:
        for _ in digests.projected_answers(release, reference, workers=2):
            pass
        assert forks, "the fixture's reads are banded"


@pytest.mark.parametrize("workers", [0, -2, 1.5, True, "2"])
def test_a_walk_refuses_a_worker_count_that_is_none(workers: Any) -> None:
    """A worker count is a positive int: anything else is refused when the walk is asked
    for, before the release is opened, never rounded or defaulted."""
    with open_query(HYBRID) as q:
        reference = digests.reference_of(q)
    for walk in (
        lambda: digests.projected_answers(HYBRID, reference, workers=workers),
        lambda: digests.release_digests(HYBRID, workers=workers),
    ):
        with pytest.raises(ValueError, match="workers must be a positive int"):
            walk()


# ── a hold bounded by its memory, not by its request (opengwasdb#599 round 4) ─


@pytest.mark.parametrize("workers", WORKERS)
def test_a_hold_larger_than_its_memory_is_spilled_and_answers_alike(
    regrouped: Path, serial: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """Whole Analyses whose decoded columns exceed `dense_columns.HELD_BYTES` -- the
    splice's Increment asks 435 of 24.4 M rows, 138 GB -- are written to disk band by band
    as they are read, none held in memory, and each is read back alone when asked: every
    answer is the Analysis read alone, and the files are gone once the hold ends."""
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spill))
    monkeypatch.setattr(dense_columns, "HELD_BYTES", 1)
    with open_query(regrouped) as q:
        ids = _ids(q)
        alone = _answers(q, ids)
        with holding_analyses(q, ids, workers=workers):
            grid, n_grid = q._dense._grid, q._n_grid
            assert grid._held.held_bytes == 0 and n_grid._held.held_bytes == 0
            assert sorted(grid._held) == [0, 1, 2, 3]
            assert any(spill.rglob("*")), "the decoded columns are on disk"
            held = _answers(q, ids)
        assert grid._held == {} and n_grid._held == {}
    assert not any(spill.rglob("*")), "the files are removed when the hold ends"
    for key, answer in alone.items():
        for name, values in answer.items():
            assert _same(values, held[key][name]), (key, name)


def test_a_hold_within_its_memory_is_held_in_place(regrouped: Path, serial: None) -> None:
    """Below `HELD_BYTES` the columns are held in memory, each plane one block its bands
    are written into, never a list of bands joined at the end (which doubles them)."""
    with open_query(regrouped) as q:
        ids = _ids(q)
        with holding_analyses(q, ids, workers=1):
            held = q._dense._grid._held
            rows = q._dense._grid.n_variants
            assert held.held_bytes == len(ids) * rows * (4 + 4 + 4 + 1)


# ── one pass over each top-hit tier (opengwasdb#599 round 4) ─────────────────

#: A tier's row arrays: what a whole-tier read reads (not its offsets, not its Clumps).
TIER_ROWS = ("variant_index", "analysis_index", "z", "se", "eaf", "r2_pred", "imputed")


def _tier_chunk(key: str) -> bool:
    parts = key.split("/")
    return (
        len(parts) >= 4 and parts[0] == "top_hits" and parts[2] in TIER_ROWS
        and parts[-1] != "zarr.json"
    )


@pytest.mark.parametrize("release", ["hybrid", "legacy_dense"])
def test_a_walk_reads_each_top_hit_tier_chunk_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release: str
) -> None:
    """Every top-hit question of a walk -- the whole release's, unrestricted and
    Observed-Only, and each Analysis's -- reads each chunk of each tier once between them:
    on a Hybrid, both components' tiers, cut into chunks of two rows; on the 0.3.0 bundle's
    `dense_completed`, whose 5e-4 tier has no offsets and answers each Analysis from the
    whole tier."""
    if release == "hybrid":
        path = _tiers_rechunked(_regrouped(tmp_path))
    else:
        path = copy_release(BUNDLES["0.3.0"] / "releases" / "dense_completed", tmp_path)
        tier = zarr.open_group(str(path / "data.zarr"), mode="r")["top_hits/p_5e_04"]
        assert "analysis_offsets" not in tier, "the legacy tier has no offsets"
    with open_query(path) as q:
        reference = digests.reference_of(q)
    kept = tmp_path / "kept"
    kept.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(kept))
    reads = store_reads(monkeypatch, _tier_chunk)
    for _ in digests.projected_answers(path, reference):
        pass
    assert reads, "the walk reads the tiers"
    assert not any(kept.iterdir()), "the kept tiers are removed when the walk ends"
    counts: dict[str, int] = {}
    for key in reads:
        counts[key] = counts.get(key, 0) + 1
    again = {key: n for key, n in counts.items() if n > 1}
    assert not again, f"{len(again)} tier chunks read more than once, e.g. {sorted(again)[:3]}"


# ── sparse questions gather, never read a spilled column whole (round 5) ─────


def test_a_sparse_question_gathers_its_rows_from_a_spilled_hold(
    regrouped: Path, serial: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While whole Analyses are held on disk, a question that wants a few of their rows --
    an Analysis's top hits, the whole release's -- reads those rows of the spilled `n`
    column, never the column whole (97.55 MB a column on the Increment, asked 2,434 times
    a walk), and answers as it does unheld."""
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spill))
    monkeypatch.setattr(dense_columns, "HELD_BYTES", 1)
    whole_reads: list[str] = []
    column = dense_columns._Planes.column

    def counted(self: Any, name: str, col: int) -> np.ndarray:
        whole_reads.append(name)
        return column(self, name, col)

    monkeypatch.setattr(dense_columns._Planes, "column", counted)
    with open_query(regrouped) as q:
        ids = _ids(q)

        def sparse() -> list[dict[str, Any]]:
            asked = [q.top_hits(threshold=5e-4), q.top_hits(threshold=5e-4, observed_only=True)]
            asked += [q.top_hits(analysis_id=a, threshold=5e-4) for a in ids]
            return [dict(found) for found in asked]

        unheld = sparse()
        with holding_analyses(q, ids, workers=1):
            assert q._n_grid._held.spilled
            held = sparse()
    assert "n" not in whole_reads, whole_reads
    assert any(len(found["n"]) for found in unheld), "the questions read N"
    for want, got in zip(unheld, held, strict=True):
        for name, values in want.items():
            assert _same(values, got[name]), name


def test_a_legacy_tier_s_kept_files_are_read_once_a_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 0.3.0 `dense_completed` 5e-4 tier has no offsets: its Analyses' questions read
    their own rows of the tier kept by Analysis, not the whole kept tier each. Across the
    walk no kept file is read for more than twice its rows -- once a flag."""
    from ogquery import top_hits

    path = copy_release(BUNDLES["0.3.0"] / "releases" / "dense_completed", tmp_path)
    with open_query(path) as q:
        reference = digests.reference_of(q)
    read_rows: dict[tuple[str, str], int] = {}
    lengths: dict[tuple[str, str], int] = {}
    read, keep = top_hits.SharedTiers.read, top_hits.SharedTiers.keep

    def counted(self: Any, key: tuple[str, str], start: int, stop: int) -> Any:
        found = read(self, key, start, stop)
        if found is not None:
            read_rows[key] = read_rows.get(key, 0) + len(found)
        return found

    def kept(self: Any, key: tuple[str, str], whole: np.ndarray) -> None:
        lengths[key] = len(whole)
        keep(self, key, whole)

    monkeypatch.setattr(top_hits.SharedTiers, "read", counted)
    monkeypatch.setattr(top_hits.SharedTiers, "keep", kept)
    for _ in digests.projected_answers(path, reference):
        pass
    legacy = {key: n for key, n in read_rows.items() if "p_5e_04" in key[0]}
    assert legacy, "the legacy tier's kept files are read"
    over = {key: (n, lengths[key]) for key, n in legacy.items() if n > 2 * lengths[key]}
    assert not over, f"kept files read for more than twice their rows: {over}"


def _with_se_exceptions(release: Path) -> list[int]:
    """SE exceptions on every band's edge columns, the two column groups' each: the flat
    positions written."""
    from ogquery.encoding.plan import SE_EXCEPTION, SE_MISSING

    group = zarr.open_group(str(release / "dense" / "data.zarr"), mode="r+")
    se, eaf = np.asarray(group["se"][:]), np.asarray(group["eaf"][:])
    n_analyses = se.shape[1]
    held = (se != SE_MISSING) & (se != SE_EXCEPTION) & (eaf != EAF_ABSENT)
    at: list[int] = []
    for lo in range(0, se.shape[0], ROWS):
        for col in (0, n_analyses - 1):
            rows = lo + np.flatnonzero(held[lo : lo + ROWS, col])
            if len(rows):
                se[int(rows[0]), col] = SE_EXCEPTION
                at.append(int(rows[0]) * n_analyses + col)
    _rewrite(group, "se", se, (ROWS, COLS))
    positions = np.asarray(sorted(at), dtype=np.int64)
    _rewrite(group, "se_exception_index", positions, (2,))
    values = np.asarray([0.03125 + p / 65536 for p in positions], dtype=np.float32)
    _rewrite(group, "se_exception_value", values, (2,))
    return at


def test_a_band_reads_its_se_exceptions_once_for_every_column_group(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each band's SE exceptions are read once, as one span, and every column group's window
    decodes against them: never a search of the stored table per group. The exact values
    are answered as each Analysis read alone answers them."""
    from ogquery.encoding.codec import WindowedExactTable

    written = _with_se_exceptions(regrouped)
    calls: list[tuple[str, str]] = []
    for name in ("lookup", "between"):
        real = getattr(WindowedExactTable, name)

        def spy(self: Any, *args: Any, _real: Any = real, _name: str = name) -> Any:
            calls.append((self.what_name, _name))
            return _real(self, *args)

        monkeypatch.setattr(WindowedExactTable, name, spy)
    with open_query(regrouped) as q:
        ids = _ids(q)
        grid = q._dense._grid
        n_bands = len(banded.bands_of(grid.n_variants, banded.row_unit(grid._z.array)))
        calls.clear()
        with holding_analyses(q, ids, workers=1):
            se_calls = [kind for what, kind in calls if what == "se exception"]
            held = _answers(q, ids)
        alone = _answers(q, ids)
    assert len({p // 4 // ROWS for p in written}) == n_bands, "every band has exceptions"
    assert se_calls == ["between"] * n_bands
    for key, answer in alone.items():
        for name, values in answer.items():
            assert _same(values, held[key][name]), (key, name)


# ── N read once per top-hit tier (round 6) ───────────────────────────────────


def test_a_walk_reads_each_tier_s_n_once(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every top-hit question of one tier -- the whole release's and each Analysis's,
    unrestricted and Observed-Only -- takes its `n` from one read between them, in both
    components: the cells the first asks are kept for the rest, however few, and the whole
    Analyses the walk holds keep their `n` through the Observed-Only top hits. No `n` chunk,
    the Dense grid's or the Overflow's plane's, is read twice for one tier."""
    # Two of the four Analyses asked, so held: the whole release's top hits read the others.
    monkeypatch.setattr(digests, "N_ANALYSES_ASKED", 2)
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    assert len(reference.ids) == 2
    # The Dense grid's chunks and the Overflow's (its store is `data.zarr/ragged`) alike.
    reads = store_reads(monkeypatch, lambda key: key.startswith("n/c/"))
    by_tier: dict[str, list[str]] = {}
    original = digests.questions

    def tagging(*args: Any, **kwargs: Any) -> Iterator[digests.Question]:
        for question in original(*args, **kwargs):
            def ask(question: digests.Question = question) -> Any:
                reads.clear()
                try:
                    return question.ask()
                finally:
                    if question.name.startswith("top_hits/"):
                        tier = question.name.split("/")[1]
                        by_tier.setdefault(tier, []).extend(reads)

            yield replace(question, ask=ask)

    monkeypatch.setattr(digests, "questions", tagging)
    for _ in digests.projected_answers(regrouped, reference):
        pass
    read = [p for paths in by_tier.values() for p in paths]
    assert any("/dense/" in p for p in read), "the top hits read the Dense n grid"
    for tier, paths in by_tier.items():
        again = sorted({p for p in paths if paths.count(p) > 1})
        assert not again, f"tier {tier}: n chunks read again, e.g. {again[:3]}"


def test_an_overflow_n_gather_is_kept_for_the_tier_s_later_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Overflow's N, gathered for a top-hit answer's Overflow rows, is kept as the Dense
    grid's is (`keeping_n`): the other flag's answer and an Analysis's slice of the same
    rows read none of the sequence's `n` plane again, however few the cells."""
    from ogquery.associations.dense_n import KeptN, keeping_n

    with open_query(HYBRID) as q:
        found = q.analysis("d")
        on_panel, _ = q._panel_split(found.variant_index.astype(np.int64))
        variants = found.variant_index.astype(np.int64)[~on_panel]
        analyses = found.analysis_index.astype(np.int64)[~on_panel]
        assert len(variants) > 1, "the fixture's Overflow holds rows"
        want = q._overflow_n(variants, analyses)
        reads = store_reads(monkeypatch, lambda key: key.startswith("n/c/"))
        with keeping_n(KeptN()):
            first = q._overflow_n(variants, analyses)
            assert reads and all("/ragged/" in r for r in reads), reads
            reads.clear()
            again = q._overflow_n(variants, analyses)
            part = q._overflow_n(variants[1:], analyses[1:])
        assert reads == [], "a kept gather is read again"
    assert _same(first, want) and _same(again, want) and _same(part, want[1:])


# ── whole-Analysis holds in bounded batches (round 8) ────────────────────────


def test_a_walk_asking_more_whole_analyses_than_a_batch_holds_them_in_batches(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch, dense_reads: list[str]
) -> None:
    """A reference asking more whole Analyses than one hold's budget allows
    (`dense_columns.hold_batch_columns`; here two columns, of the fixture's four) holds
    them in consecutive batches: no hold holds more columns than a batch, each hold reads
    each chunk once, and every answer is the one a single hold gives."""
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    assert len(reference.ids) == 4
    one = list(digests.projected_answers(regrouped, reference))

    # The budget of two columns: two columns' spill fills `SPILL_BYTES`.
    with open_query(regrouped) as q:
        per_column = q._dense._grid.n_variants * dense_columns.COLUMN_ROW_BYTES
    monkeypatch.setattr(dense_columns, "SPILL_BYTES", 2 * per_column)
    with open_query(regrouped) as q:
        assert dense_columns.hold_batch_columns(q._dense._grid) == 2

    held: list[list[int]] = []
    reads_by_hold: list[list[str]] = []
    real = dense_columns.read_columns

    def counting(reader: Any, cols: Any, **kwargs: Any) -> Any:
        dense_reads.clear()
        held.append(sorted(cols))
        try:
            return real(reader, cols, **kwargs)
        finally:
            reads_by_hold.append(
                [p for p in dense_reads if "/n/" not in p]  # `n` is read by its own hold
            )

    monkeypatch.setattr(dense_columns, "read_columns", counting)
    batched = list(digests.projected_answers(regrouped, reference))
    assert len(held) > 2, held
    assert max(len(cols) for cols in held) <= 2, held
    for paths in reads_by_hold:
        again = sorted({p for p in paths if paths.count(p) > 1})
        assert not again, f"a hold reads chunks again, e.g. {again[:3]}"
    assert [(a.section, a.name) for a in batched] == [(a.section, a.name) for a in one]

    def arrays(answers: list[Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for answer in answers:
            out.setdefault(answer.section, {})[answer.name] = answer.answer
        return out

    assert digests.array_differences(arrays(one), arrays(batched)) == []


# ── a hold's whole Analyses asked on workers (round 9) ───────────────────────


def _arrays(answers: list[Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for answer in answers:
        out.setdefault(answer.section, {})[answer.name] = answer.answer
    return out


@needs_fork
def test_a_walk_asks_a_hold_s_whole_analyses_on_workers_in_order(
    regrouped: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole-Analysis questions a hold holds are asked on forked workers and handed back
    through files: the walk yields the answers a walk in this process gives, in the same
    order, and never has more answered and not taken than its window."""
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    alone = list(digests.projected_answers(regrouped, reference, workers=1))

    waiting: list[int] = []
    real = digests.taken

    def counting(handed: Any) -> Any:
        if handed.path is not None:
            waiting.append(len(os.listdir(os.path.dirname(handed.path))))
        return real(handed)

    monkeypatch.setattr(digests, "taken", counting)
    monkeypatch.setattr(digests, "_answer_workers", lambda q, workers: 2)
    # The whole Analyses' answers alone are handed: a tier's per-Analysis top hits are
    # asked here (their own test asks them on workers).
    monkeypatch.setattr(digests, "_top_hit_slice", lambda question: False)
    together = list(digests.projected_answers(regrouped, reference, workers=4))

    whole = [a for a in together if a.section == "shapes" and a.name.startswith("analysis/")]
    assert len(waiting) == len(whole) == 2 * len(reference.ids), waiting
    assert max(waiting) <= banded.window(2), waiting
    assert [(a.section, a.name) for a in together] == [(a.section, a.name) for a in alone]
    assert digests.array_differences(_arrays(alone), _arrays(together)) == []


@needs_fork
def test_a_worker_s_refusal_is_the_question_s_answer(
    regrouped: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole-Analysis question a worker asks that refuses as the question expects answers
    with the refusal, as asked in this process."""
    from ogquery.top_hits import UnstoredThresholdError

    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    refused = f"analysis/{reference.ids[1]}/"
    shapes, expected = digests.query_shapes, digests.expects_refusal

    def refusing() -> Any:
        raise UnstoredThresholdError(1e-9, [5e-8])

    def posed(*args: Any, **kwargs: Any) -> Any:
        asked = shapes(*args, **kwargs)
        return {name: refusing if name.startswith(refused) else ask for name, ask in asked.items()}

    monkeypatch.setattr(digests, "query_shapes", posed)
    monkeypatch.setattr(
        digests, "expects_refusal", lambda q, name: name.startswith(refused) or expected(q, name)
    )
    alone = _arrays(list(digests.projected_answers(regrouped, reference, workers=1)))
    together = _arrays(list(digests.projected_answers(regrouped, reference, workers=4)))
    names = [n for n in together["shapes"] if n.startswith(refused)]
    assert len(names) == 2
    for name in names:
        assert isinstance(together["shapes"][name], UnstoredThresholdError)
        assert digests.refusal_digest(together["shapes"][name]) == digests.refusal_digest(
            alone["shapes"][name]
        )


@needs_fork
def test_a_worker_s_damaged_read_is_an_unreadable_release(regrouped: Path) -> None:
    """Damage a worker meets asking a whole Analysis -- an Overflow chunk, which no hold
    reads -- fails the walk as `UnreadableRelease`, naming the chunk, as asked here."""
    from ogquery.opening import UnreadableRelease

    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    chunk = regrouped / "data.zarr" / "ragged" / "z" / "c" / "0"
    data = bytearray(chunk.read_bytes())
    data[-1] ^= 0xFF
    chunk.write_bytes(bytes(data))
    paths, wholes = [], []
    for workers in (1, 4):
        whole = 0
        with pytest.raises(UnreadableRelease) as raised:
            for answer in digests.projected_answers(regrouped, reference, workers=workers):
                whole += answer.section == "shapes" and answer.name.startswith("analysis/")
        paths.append(Path(raised.value.path).as_posix())
        wholes.append(whole)
    # Raised while the whole Analyses were asked, at the same question either way.
    assert wholes[0] == wholes[1] < 2 * len(reference.ids), wholes
    assert paths[0] == paths[1] and paths[0].endswith("ragged/z/c/0"), paths


# ── a spilled walk's whole Analyses held once (round 10) ─────────────────────


def test_a_walk_holds_its_spilled_whole_analyses_once_each_chunk_read_once(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole Analyses spilled to disk are held together within the spill's budget
    (`dense_columns.SPILL_BYTES`), not the memory a band holds: a spilled hold's bands are
    written into its files group by group, so what a band holds in memory does not grow with
    the columns asked. Each plane's chunk is read once a hold, and the EAF exceptions every
    column's band shares in one pass."""
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    monkeypatch.setattr(dense_columns, "HELD_BYTES", 1)  # every hold spills

    def keep(key: str) -> bool:
        parts = key.split("/")
        return parts[0] in (*PLANES, "eaf_exception_index", "eaf_exception_value") and (
            parts[-1] != "zarr.json"
        )

    reads = store_reads(monkeypatch, keep)
    held: list[list[int]] = []
    by_hold: list[list[str]] = []
    real = dense_columns.read_columns

    def counting(reader: Any, cols: Any, **kwargs: Any) -> Any:
        reads.clear()
        held.append(sorted(cols))
        try:
            return real(reader, cols, **kwargs)
        finally:
            by_hold.append([p for p in reads if "/n/" not in p])

    monkeypatch.setattr(dense_columns, "read_columns", counting)
    alone = list(digests.projected_answers(regrouped, reference))
    assert held == [[0, 1, 2, 3]], held
    paths = by_hold[0]
    # The exceptions are read by row band, every column's at once: each band's span found by
    # a bisect of the index, whose chunks neighbouring bands share.
    assert any("eaf_exception" in p for p in paths), "the hold reads the exceptions"
    planes = [p for p in paths if "eaf_exception" not in p]
    again = sorted({p for p in planes if planes.count(p) > 1})
    assert not again, f"a chunk read twice in the hold, e.g. {again[:3]}"
    monkeypatch.setattr(dense_columns, "read_columns", real)
    monkeypatch.setattr(dense_columns, "HELD_BYTES", 4 << 30)
    together = list(digests.projected_answers(regrouped, reference))
    assert digests.array_differences(_arrays(together), _arrays(alone)) == []


def test_a_hold_reads_each_shard_s_bytes_once(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A band reads a shard's wanted chunk column groups in one read, not one read a group:
    a shard keeps its chunks in Morton order and the store coalesces nearby byte ranges, so a
    read a group also reads its neighbours' chunks, and the next group's read reads them again
    (the splice's staged release: 128 MB of `z` a band where its chunks hold 37 MB). Each
    shard's bytes are read at most once a hold, its index included, and the columns held are
    those each column's own read gives."""
    import zarr.storage._local as local

    group = zarr.open_group(str(regrouped / "dense" / "data.zarr"), mode="r+")
    sharded = [name for name in ("z", "se", "eaf", "r2_pred") if name in group]
    for name in sharded:
        values = np.asarray(group[name][:])
        _rewrite(group, name, values, (ROWS, 1), (ROWS, values.shape[1]))
    with open_query(regrouped) as q:
        grid = q._dense._grid
        cols = list(range(grid.n_analyses))
        assert len(chunk_groups(cols, int(grid._z.array.chunks[1]))) > 1
        alone = {}
        for col in cols:
            with dense_columns.read_columns(grid, [col]) as held:
                alone[col] = held[col]
        read: dict[str, int] = {}
        real = local._get

        def counting(path: Any, prototype: Any, byte_range: Any) -> Any:
            out = real(path, prototype, byte_range)
            key = str(path).replace("\\", "/").split("/data.zarr/")[-1]
            if key.split("/")[0] in sharded and "/c/" in key:
                read[str(path)] = read.get(str(path), 0) + len(out)
            return out

        monkeypatch.setattr(local, "_get", counting)
        with dense_columns.read_columns(grid, cols) as held:
            together = {col: held[col] for col in cols}
    assert read, "the hold reads the shards"
    again = {Path(p).relative_to(regrouped).as_posix(): (n, Path(p).stat().st_size)
             for p, n in read.items() if n > Path(p).stat().st_size}
    assert not again, f"a shard's bytes read more than once: {again}"
    for col in cols:
        for a, b in zip(alone[col], together[col], strict=True):
            assert (a is None and b is None) or _same(a, b), col



def test_a_wide_scatter_of_n_cells_reads_each_shard_s_bytes_once(
    tmp_path: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole-release top-hit answer's `n` cells, in every column, read by band
    (`read_n_cells`): a shard's wanted chunk column groups are read together, so each shard's
    bytes are read at most once, and each cell is the cell's own code."""
    import zarr.storage._local as local

    values = np.arange(80 * 12, dtype=np.uint32).reshape(80, 12) * 7919 % 100_003
    group = zarr.open_group(str(tmp_path / "n.zarr"), mode="w")
    made = group.create_array(
        "n", shape=values.shape, dtype=values.dtype, chunks=(20, 2), shards=(40, 12)
    )
    made[...] = values
    n_grid = SimpleNamespace(_array=zarr.open_group(str(tmp_path / "n.zarr"), mode="r")["n"])
    rows, cols = (a.ravel() for a in np.indices(values.shape))
    read: dict[str, int] = {}
    real = local._get

    def counting(path: Any, prototype: Any, byte_range: Any) -> Any:
        out = real(path, prototype, byte_range)
        if "/n/c/" in str(path).replace("\\", "/"):
            read[str(path)] = read.get(str(path), 0) + len(out)
        return out

    monkeypatch.setattr(local, "_get", counting)
    codes = dense_columns.read_n_cells(n_grid, rows, cols)  # type: ignore[arg-type]
    assert read, "the cells are read from the shards"
    again = {p: (n, Path(p).stat().st_size) for p, n in read.items() if n > Path(p).stat().st_size}
    assert not again, f"a shard's bytes read more than once: {again}"
    assert _same(codes, values[rows, cols])


# ── a walk's exceptions read once (round 11) ─────────────────────────────────


def test_a_walk_of_several_holds_reads_the_exceptions_once(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walk whose whole Analyses take several holds reads each band's EAF and SE exceptions
    from the release once a walk, not once a hold: the first hold to read a band keeps the
    walk's columns' entries, and each later hold reads those. Each plane's chunk is read
    once a hold, and every answer is the one a single hold gives."""
    from ogquery.encoding.codec import WindowedExactTable

    _with_se_exceptions(regrouped)
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
        grid = q._dense._grid
        n_bands = len(banded.bands_of(grid.n_variants, banded.row_unit(grid._z.array)))
        per_column = grid.n_variants * dense_columns.COLUMN_ROW_BYTES
    one = list(digests.projected_answers(regrouped, reference))

    spans: list[tuple[str, int, int]] = []
    real_between = WindowedExactTable.between

    def between(self: Any, low: int, high: int) -> Any:
        spans.append((self.what_name, int(low), int(high)))
        return real_between(self, low, high)

    monkeypatch.setattr(WindowedExactTable, "between", between)
    reads = store_reads(
        monkeypatch,
        lambda key: key.split("/")[0] in ("z", "se", "eaf", "r2_pred")
        and not key.endswith("zarr.json"),
    )
    by_hold: list[list[str]] = []
    real = dense_columns.read_columns

    def counting(reader: Any, cols: Any, **kwargs: Any) -> Any:
        reads.clear()
        try:
            return real(reader, cols, **kwargs)
        finally:
            by_hold.append(list(reads))

    monkeypatch.setattr(dense_columns, "read_columns", counting)
    monkeypatch.setattr(dense_columns, "SPILL_BYTES", 2 * per_column)
    batched = list(digests.projected_answers(regrouped, reference))

    assert len(by_hold) > 2, "the walk holds its Analyses in several holds"
    for what in ("eaf exception", "se exception"):
        read = [(low, high) for name, low, high in spans if name == what]
        assert len(read) == n_bands, (what, len(read), n_bands, len(by_hold))
        assert len(set(read)) == n_bands, (what, read)
    for paths in by_hold:
        again = sorted({p for p in paths if paths.count(p) > 1})
        assert not again, f"a hold reads a column's chunk twice, e.g. {again[:3]}"
    assert [(a.section, a.name) for a in batched] == [(a.section, a.name) for a in one]
    assert digests.array_differences(_arrays(one), _arrays(batched)) == []


# ── a projected walk's variant table read on workers (round 11) ──────────────


@needs_fork
def test_a_projected_walk_reads_its_variant_table_on_workers(
    regrouped: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The variant table a projected walk yields first is read on the walk's workers, in
    slices of rows (`digests.TABLE_ROWS`) -- each row's key mapped onto the reference, and
    the kept rows' columns read from the sidecars -- and joined here: the same table, and
    the same answers, as read in this process."""
    from ogquery.variant_axis import VariantAxis
    from ogquery.variant_keys import VariantKeys

    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
    alone = list(digests.projected_answers(regrouped, reference, workers=1))

    seen = tmp_path / "pids"
    seen.mkdir()

    def recorded(real: Any, kind: str) -> Any:
        def spy(*args: Any, **kwargs: Any) -> Any:
            (seen / f"{kind}-{os.getpid()}-{threading.get_ident()}").touch()
            return real(*args, **kwargs)

        return spy

    monkeypatch.setattr(
        VariantAxis, "variant_columns_of", recorded(VariantAxis.variant_columns_of, "columns")
    )
    monkeypatch.setattr(
        VariantKeys, "lookup_packed", recorded(VariantKeys.lookup_packed, "keys")
    )
    monkeypatch.setattr(digests, "TABLE_ROWS", 40)
    together = list(digests.projected_answers(regrouped, reference, workers=4))

    def pids(kind: str) -> set[int]:
        return {int(p.name.split("-")[1]) for p in seen.iterdir() if p.name.startswith(kind)}

    # The walk's own first row is read here; the table's rows on workers.
    # On how many is the scheduler's choice: one may take every slice on a busy machine.
    assert pids("columns") - {os.getpid()}, pids("columns")
    assert pids("keys") - {os.getpid()}, pids("keys")
    assert os.getpid() not in pids("keys")
    assert [(a.section, a.name) for a in together] == [(a.section, a.name) for a in alone]
    assert digests.array_differences(_arrays(alone), _arrays(together)) == []
    for name in ("variants_table",):
        mine = next(a.answer for a in together if a.name == name)
        theirs = next(a.answer for a in alone if a.name == name)
        assert sorted(mine) == sorted(theirs)
        for column in mine:
            assert _same(mine[column], theirs[column]), column


# ── a tier's per-Analysis top hits asked on workers (round 11) ───────────────


@needs_fork
def test_a_walk_asks_a_tier_s_per_analysis_top_hits_on_workers(
    regrouped: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each run of one tier's per-Analysis top-hit questions is asked on the walk's workers,
    forked once the tier's whole-release question has read the tier here, and taken in
    question order: the answers, and their order, those asked in this process give."""
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
        facade = type(q)
    alone = list(digests.projected_answers(regrouped, reference, workers=1))

    seen = tmp_path / "pids"
    seen.mkdir()
    real = facade.top_hits

    def top_hits(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("analysis_id") in reference.ids:  # not a refusal's absent Analysis
            (seen / f"{os.getpid()}-{kwargs['analysis_id']}-{kwargs['threshold']}").touch()
        return real(self, *args, **kwargs)

    monkeypatch.setattr(facade, "top_hits", top_hits)
    together = list(digests.projected_answers(regrouped, reference, workers=4))

    pids = {int(p.name.split("-")[0]) for p in seen.iterdir()}
    assert pids, "the walk asks per-Analysis top hits"
    assert os.getpid() not in pids, pids
    assert [(a.section, a.name) for a in together] == [(a.section, a.name) for a in alone]
    assert digests.array_differences(_arrays(alone), _arrays(together)) == []


def test_a_hold_reads_the_kept_exceptions_of_its_own_column_groups(
    regrouped: Path, serial: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exceptions a walk keeps are kept by chunk column group: a later hold reads the
    entries of its own groups' columns, never every held column's. The planes are chunked a
    column wide here, so each column is a group of its own."""
    _with_se_exceptions(regrouped)
    group = zarr.open_group(str(regrouped / "dense" / "data.zarr"), mode="r+")
    for name in ("z", "se", "eaf", "r2_pred"):
        if name in group:
            _rewrite(group, name, np.asarray(group[name][:]), (ROWS, 1))
    with open_query(regrouped) as q:
        reference = digests.reference_of(q)
        grid = q._dense._grid
        n_analyses = grid.n_analyses
        width = int(grid._z.array.chunks[1])
        per_column = grid.n_variants * dense_columns.COLUMN_ROW_BYTES
    monkeypatch.setattr(dense_columns, "SPILL_BYTES", 2 * per_column)
    found: list[tuple[set[int], set[int]]] = []
    holding: list[set[int]] = []
    real = dense_columns.KeptExceptions.band
    real_read = dense_columns.read_columns

    def read_columns(reader: Any, cols: Any, **kwargs: Any) -> Any:
        holding.append({int(c) // width for c in cols})
        return real_read(reader, cols, **kwargs)

    def band(self: Any, *args: Any) -> Any:
        tables = real(self, *args)
        got = {int(p) % n_analyses // width for t in tables if t is not None for p in t.index}
        found.append((holding[-1], got))
        return tables

    monkeypatch.setattr(dense_columns, "read_columns", read_columns)
    monkeypatch.setattr(dense_columns.KeptExceptions, "band", band)
    for _ in digests.projected_answers(regrouped, reference):
        pass
    assert found and all(len(held) < n_analyses for held, _ in found), found
    for held, got in found:
        assert got <= held, (held, got)
