"""A splice's answer proof reads its source only at the Analyses the splice keeps
(ogquery#66; opengwasdb ADR 0112 §8b: "SOURCE's rows for kept Analyses must equal the
spliced release's").

`projected_arrays` and `release_answers` with a `reference` ask a release the reference's
questions and project each answer onto the reference's index space. A row of an Analysis
the reference does not map is dropped by that projection; it is dropped **before**
anything is derived from it (`effective_n`, `n`, `n_basis`), so an Analysis the splice drops
cannot stop the proof with a refusal that belongs to it alone. A row the reference keeps is
derived exactly as an ordinary read derives it: an imputed row of a kept Analysis with no
usable reference N is still refused by name, and an ordinary read of the release refuses
every such row as before.

The fixtures are opengwasdb's 0.4.0 contract bundle, copied, with Analysis `b`'s reference
N made unusable: its recorded `completion_reference_n` blanked (every layout), or the
column removed from a Dense or Hybrid release that keeps `b`'s per-variant N, the older
source of opengwasdb's two splice cases. The oracle is the unaltered release's projection
onto the same reference.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from contract_reader import BUNDLES, open_query
from release_edits import copy_release, drop_column, set_analysis
from test_digest_projection import swapped

import ogquery.associations.record as record
from ogquery import digests

RELEASES = BUNDLES["0.4.0"] / "releases"
LAYOUTS = ["dense_completed", "ragged_completed", "hybrid_completed"]
#: How `b`'s reference N is made unusable: its recorded value blanked, or (a release keeping
#: `b`'s per-variant N) the column removed, which no rule can read past.
BREAKS = [(layout, "blank") for layout in LAYOUTS] + [
    ("dense_completed", "strip"),
    ("hybrid_completed", "strip"),
]
#: The dropped cases: the column removed where the release keeps `b`'s N (opengwasdb's
#: older source), the value blanked in the Ragged fixture. The Dense release stripped is
#: `test_a_dropped_analysis_is_dropped_under_swapped_numbering_too`'s, under swapped numbering.
DROPPED = [
    ("ragged_completed", "blank"),
    ("hybrid_completed", "strip"),
]


#: What the projected tables lose besides: a release stripped of the column lacks it in
#: `analyses.tsv`, which the comparison reports, and nothing else.
_TABLE = {"blank": [], "strip": ["tables/analyses_table/completion_reference_n"]}


def _broken(layout: str, how: str, tmp_path: Path) -> Path:
    release = copy_release(RELEASES / layout, tmp_path)
    if how == "blank":
        set_analysis(release, "b", completion_reference_n="")
    else:
        drop_column(release, "completion_reference_n")
    return release


@cache
def _reference(layout: str, *, without: str | None = None) -> digests.Reference:
    with open_query(RELEASES / layout) as q:
        reference = digests.reference_of(q)
    if without is None:
        return reference
    return replace(
        reference,
        analyses={a: i for a, i in reference.analyses.items() if a != without},
        ids=[a for a in reference.ids if a != without],
    )


def _imputed_b_variant(release: Path) -> str:
    """A variant at which `b` has an imputed row, by its CPRA: what an ordinary read of the
    broken release must still refuse."""
    with open_query(RELEASES / release.name) as q:
        found = q.analysis("b")
        at = int(found.variant_index[found["association_status"] == "imputed"][0])
        return str(q.variants_table()[at]["cpra"])


def _derived(found: dict[str, dict[str, Any]]) -> int:
    """How many projected association answers carry an imputed row with its derived
    `effective_n`: the comparison must have something to compare."""
    count = 0
    for answers in found.values():
        for answer in answers.values():
            if isinstance(answer, dict) and "effective_n" in answer:
                imputed = np.asarray(answer["association_status"]) == "imputed"
                count += int(np.isfinite(np.asarray(answer["effective_n"])[imputed]).any())
    return count


@cache
def _want(layout: str) -> dict[str, dict[str, Any]]:
    """The unaltered release's projection onto its own reference without `b`: the oracle."""
    return digests.projected_arrays(RELEASES / layout, _reference(layout, without="b"))


@pytest.mark.parametrize(("layout", "how"), DROPPED)
def test_a_dropped_analysis_with_no_usable_reference_n_does_not_stop_the_proof(
    layout: str, how: str, tmp_path: Path
) -> None:
    """The reproduction: a projected PheWAS, range and top-hit question of the whole release
    read `b`'s imputed rows and refused them, though the reference does not map `b`. Now
    every answer equals the unaltered release's, its derived columns included."""
    broken = _broken(layout, how, tmp_path)
    got = digests.projected_arrays(broken, _reference(layout, without="b"))
    assert digests.array_differences(_want(layout), got) == _TABLE[how]
    assert _derived(got)


def test_the_projected_digests_drop_the_analysis_before_deriving_too(tmp_path: Path) -> None:
    """`release_digests` with a reference walks the same questions through the same scope:
    the release with `b` blanked and dropped digests every answer, where an ordinary read of
    it refuses `b`'s imputed rows (`test_a_kept_analysis_with_no_usable_reference_n_still_
    stops_the_proof`). The values are compared by `projected_arrays` above."""
    broken = _broken("dense_completed", "blank", tmp_path)
    digested = digests.release_digests(broken, reference=_reference("dense_completed", without="b"))
    assert "effective_n" in digested["shapes"]["analysis/a/all"]


@pytest.mark.parametrize(("layout", "how"), BREAKS)
def test_a_kept_analysis_with_no_usable_reference_n_still_stops_the_proof(
    layout: str, how: str, tmp_path: Path
) -> None:
    """A row the reference keeps is derived as an ordinary read derives it: `b`'s imputed
    rows are refused by name, by the projected proof and by every ordinary read that returns
    one (the bundle's Top-Hit tiers hold no imputed cell, so a top-hit read returns none)."""
    broken = _broken(layout, how, tmp_path)
    with pytest.raises(record.MissingSampleSize, match=r"\(b\)|1 \(b, "):
        digests.projected_arrays(broken, _reference(layout))
    with pytest.raises(record.MissingSampleSize, match=r"\(b\)|1 \(b, "):
        digests.release_answers(broken, reference=_reference(layout))
    cpra = _imputed_b_variant(broken)
    with open_query(broken) as q:
        for read in (lambda: q.phewas(cpra), lambda: q.lookup([cpra], ["a", "b"]),
                     lambda: q.analysis("b"), lambda: q.range_phewas(*_span(q, cpra))):
            with pytest.raises(record.MissingSampleSize):
                read()


def _span(q: Any, cpra: str) -> tuple[str, int, int]:
    row = next(iter(q.variants([cpra]).values()))
    return str(row["chromosome"]), int(row["position"]), int(row["position"])


def test_a_dropped_analysis_is_dropped_under_swapped_numbering_too(tmp_path: Path) -> None:
    """The release reads `a` and `b` the other way round (`swapped`): the scope follows the
    `analysis_id`, never an index, so `b` is still the one dropped, and the answers equal
    the unaltered release's. The kept `c` records its `sample_size` 10,000 as `+10000`,
    which the engine reads as 10,000: only the table's text differs, never its `n`."""
    layout = "dense_completed"
    broken = _broken(layout, "strip", tmp_path)
    set_analysis(broken, "c", sample_size="+10000")
    reference = _reference(layout, without="b")
    got = digests.projected_arrays(broken, reference, query=lambda p: swapped(p))
    assert sorted(digests.array_differences(_want(layout), got)) == sorted(
        [*_TABLE["strip"], "tables/analyses_table/sample_size"]
    )




def test_the_scoped_proof_still_sees_a_kept_analysis_s_n_change(tmp_path: Path) -> None:
    """The mutation the proof exists to catch, under the scope and swapped numbering: `b`
    dropped and unreadable, and the kept `a` (observed and imputed rows mixed) recording
    another reference N and `c` another `sample_size`. Every answer holding their rows
    reports `effective_n` (`a`'s imputed rows) and `n` (`c`'s rows), and nothing else does."""
    broken = _broken("dense_completed", "blank", tmp_path)
    set_analysis(broken, "a", completion_reference_n="12000")
    set_analysis(broken, "c", sample_size="20000")
    reference = _reference("dense_completed", without="b")
    got = digests.projected_arrays(broken, reference, query=lambda p: swapped(p))
    found = digests.array_differences(_want("dense_completed"), got)
    fields = {d.rsplit("/", 1)[1] for d in found if not d.startswith("tables/")}
    assert fields == {"effective_n", "n"}
    assert "tables/analyses_table/completion_reference_n" in found
    assert "tables/analyses_table/sample_size" in found
    assert {"shapes/analysis/a/all/effective_n", "shapes/lookup/all/n"} <= set(found)


def test_the_scope_leaves_the_facade_it_came_from_as_it_was(tmp_path: Path) -> None:
    """`_answering_only` returns another facade: the one it was asked of still refuses `b`'s
    imputed rows, and the scoped one takes no limit, which would apply before the cut."""
    broken = _broken("dense_completed", "blank", tmp_path)
    cpra = _imputed_b_variant(broken)
    with open_query(broken) as q:
        scoped = q._answering_only(np.array([True, False, True]))
        assert set(scoped.phewas(cpra).analysis_index.tolist()) <= {0, 2}
        with pytest.raises(record.MissingSampleSize):
            q.phewas(cpra)
        with pytest.raises(ValueError, match="takes no limit"):
            scoped.top_hits(threshold=5e-4, limit=3)
        assert q.top_hits(threshold=5e-4, limit=3).count == 3


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_scoped_gwas_of_a_dropped_analysis_derives_nothing(layout: str, tmp_path: Path) -> None:
    """A GWAS of an Analysis the scope drops is empty on every layout: a Hybrid derives once,
    from its merged rows, as `top_hits` does, never first in its Dense Component, which
    would score `b`'s rows before the cut (final review of PR #72)."""
    broken = _broken(layout, "blank", tmp_path)
    with open_query(broken) as q:
        kept = np.ones(len(q.analyses_table()), dtype=bool)
        kept[1] = False  # `b`
        assert q._answering_only(kept).analysis("b").count == 0
        with pytest.raises(record.MissingSampleSize):
            q.analysis("b")


class _Adapter:
    """A `query=` opener's answer that wraps the native facade, as a caller's adapter does:
    it answers `analysis` itself (counting the calls) and forwards every other public name,
    and, with `private`, every private one too, the scope hook included."""

    def __init__(self, path: Path, *, private: bool) -> None:
        self._q = open_query(path)
        self._private = private
        self.asked = 0

    def __enter__(self) -> _Adapter:
        return self

    def __exit__(self, *exc: object) -> None:
        self._q.close()

    def analysis(self, *args: Any, **kwargs: Any) -> Any:
        self.asked += 1
        return self._q.analysis(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") and not self._private:
            raise AttributeError(name)
        return getattr(self._q, name)


@pytest.mark.parametrize("private", [False, True], ids=["public-only", "forwarding"])
def test_a_query_adapter_is_projected_as_it_answers(private: bool) -> None:
    """The documented `query=` opener keeps working (ogquery ADR 0001): an adapter that is
    not the native facade is asked every question itself, and its answers are projected
    as they come, rows of an Analysis the reference drops removed by the projection. The
    scope hook is the native facade's own: never found through an adapter's forwarding,
    which would answer from the facade behind it, past the adapter. On the unaltered
    release the answers equal the native, scoped projection's."""
    layout = "ragged_completed"
    opened: list[_Adapter] = []

    def query(path: Path) -> _Adapter:
        opened.append(_Adapter(path, private=private))
        return opened[-1]

    got = digests.projected_arrays(RELEASES / layout, _reference(layout, without="b"), query=query)
    assert digests.array_differences(_want(layout), got) == []
    assert opened[0].asked > 0


# ── a dropped Ragged Analysis's stored N (opengwas/ogquery#66 review) ─────────────────────


def _zero_ragged_n(release: Path, plane: str) -> int:
    """One of `b`'s stored N codes made 0, which no valid release holds (spec §6a): in the
    by-variant copy, which PheWAS and range reads decode, or in the sequence's plane at one
    of `b`'s Top Hits, which a top-hit read gathers. Returns the variant it is at."""
    ragged = zarr.open_group(str(release / "data.zarr" / "ragged"), mode="r+")
    if plane == "by_variant":
        copy = ragged["by_variant"]
        row = int(np.flatnonzero(np.asarray(copy["analysis_index"][:]) == 1)[0])
        offsets = np.asarray(copy["offsets"][:])
        variant = int(np.searchsorted(offsets, row, side="right")) - 1
        codes = np.asarray(copy["n"][:])
        codes[row] = 0
        copy["n"][...] = codes
        return variant
    tier = zarr.open_group(str(release / "data.zarr" / "top_hits" / "p_5e_08"), mode="r")
    hit = int(np.flatnonzero(np.asarray(tier["analysis_index"][:]) == 1)[0])
    variant = int(tier["variant_index"][hit])
    offsets = np.asarray(ragged["offsets"][:])
    segment = np.asarray(ragged["variant_index"][int(offsets[1]) : int(offsets[2])])
    position = int(offsets[1]) + int(np.searchsorted(segment, variant))
    codes = np.asarray(ragged["n"][:])
    codes[position] = 0
    ragged["n"][...] = codes
    return variant


@cache
def _ragged_oracle(
    original: Path,
) -> tuple[digests.Reference, digests.Reference, dict[str, dict[str, Any]]]:
    """The 0.4.0 Ragged release's reference, it without `b`, and the unaltered release's
    projection onto the latter: the oracle, walked once for both planes."""
    with open_query(original) as q:
        full = digests.reference_of(q)
    without = replace(
        full, analyses={a: i for a, i in full.analyses.items() if a != "b"},
        ids=[a for a in full.ids if a != "b"],
    )  # fmt: skip
    return full, without, digests.projected_arrays(original, without)


@pytest.mark.parametrize("plane", ["by_variant", "sequence"])
def test_a_dropped_ragged_analysis_s_damaged_n_does_not_stop_the_proof(
    plane: str, built_0_4: Any, tmp_path: Path
) -> None:
    """A Ragged release decodes its N as it reads: `b`, which the reference drops, holding a
    stored N code of 0 in the by-variant copy (PheWAS, range) or in the sequence's plane at a
    Top Hit (top-hit reads) stopped the proof, though every kept row was unchanged. The scope
    now reaches the reader, which decodes no dropped Analysis's N: the answers equal the
    unaltered release's. In scope, and in an ordinary read, the code is still refused."""
    from ogquery.encoding.codec import InvalidSampleSizeCode

    original = built_0_4("ragged_completed")
    full, without, want = _ragged_oracle(original)
    broken = copy_release(original, tmp_path)
    variant = _zero_ragged_n(broken, plane)
    got = digests.projected_arrays(broken, without)
    assert digests.array_differences(want, got) == []
    with pytest.raises(InvalidSampleSizeCode):
        digests.projected_arrays(broken, full)
    with open_query(broken) as q:
        cpra = str(q.variants_table()[variant]["cpra"])
        with pytest.raises(InvalidSampleSizeCode):
            if plane == "by_variant":
                q.phewas(cpra)
            else:
                q.top_hits(analysis_id="b")
