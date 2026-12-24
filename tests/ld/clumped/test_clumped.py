"""What `ogquery.clumped` does beyond the parity table (ogquery#84): the rows no contract release
holds, what a request reads, damage, and the stages in processes of their own."""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from clumped_cases import CLUMPS, OTHER, _edited, ld_resource, release
from store_reads import store_reads
from test_clumped_top_hit_query import (  # noqa: F401 -- the fixture, used by name
    ANALYSIS,
    NO_ANCESTRY,
    Prepared,
    prepared,
)

import ogquery.ld
from ogquery import clumped
from ogquery.analyses import UnknownAnalysisError
from ogquery.ld import InputError, Refusal
from ogquery.release import open_release
from ogquery.top_hits import MalformedClumps

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")


@pytest.fixture(scope="module")
def other_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """The contract's LD Store: not the resource the releases' Clumps record."""
    with ogquery.ld.open(ld_resource(OTHER, tmp_path_factory.mktemp("clumped-ld"))) as store:
        yield store


def leads_of(answer: clumped.Answer) -> list[tuple[int, int, int, str]]:
    """Each lead's Analysis, variant, clump size and source, in the answer's order."""
    found = answer.leads
    return list(zip(found.analysis_index.tolist(), found.variant_index.tolist(),
                    answer.clump_size.tolist(), answer.clump_source.tolist(), strict=True))


@pytest.mark.parametrize("layout", ["dense", "ragged", "hybrid"])
@pytest.mark.parametrize("threshold", [5e-8, 1e-13])
@pytest.mark.parametrize("observed_only", [False, True])
def test_stored_leads_and_counts_are_the_clumped_top_hits_own(
    prepared: Prepared, layout: str, threshold: float, observed_only: bool,  # noqa: F811
) -> None:
    """The release of #419: an imputed hit, one absent, two spellings of one indel, and a member
    whose lead is in a Hybrid's other component. Several Analyses read together answer as
    `top_hits` does of each, row by row."""
    with open_release(prepared(layout, unassigned_as="EUR").path).query() as query:
        got = clumped.answer(query, [NO_ANCESTRY, ANALYSIS], threshold=threshold,
                             observed_only=observed_only)
        expected = []
        for one in (ANALYSIS, NO_ANCESTRY):
            hits = query.top_hits(analysis_id=one, clump=True, threshold=threshold,
                                  observed_only=observed_only)
            rows = np.flatnonzero(hits.clump_status == "lead")
            expected += [(int(hits.associations.analysis_index[i]),
                          int(hits.associations.variant_index[i]), int(hits.n_in_clump[i]),
                          "stored") for i in rows]
            status = Counter(hits.clump_status.tolist())
            report = got.reports[one]
            assert (report.hits, report.leads, report.absent, report.ambiguous, report.imputed) == (
                len(hits.clump_status),
                *(status[name] for name in ("lead", "absent", "ambiguous", "imputed")))
            assert report.n_unclumped == status["absent"] + status["ambiguous"]
    assert leads_of(got) == expected
    if threshold == 5e-8:
        assert got.reports[ANALYSIS].ambiguous == 2 and got.reports[ANALYSIS].absent == 1
        assert got.reports[ANALYSIS].imputed == (0 if observed_only else 1)


# -- what a request reads ---------------------------------------------------------------------


@pytest.mark.parametrize("apart", [False, True])
def test_a_request_reads_the_offsets_and_the_clumps_metadata_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, apart: bool
) -> None:
    """However many Analyses it names, and whether they are read together or one at a time."""
    if apart:
        monkeypatch.setattr(clumped, "RUN_ROWS", 1)
    path = release("hybrid_completed", tmp_path / "release")
    with open_release(path).query() as query:
        reads = store_reads(monkeypatch, lambda key: "p_5e_08" in key)
        clumped.answer(query, ["a", "b", "d"])
    found = Counter(reads)
    offsets = {key: n for key, n in found.items() if "/analysis_offsets/c" in key}
    metadata = {key: n for key, n in found.items() if "/clumps/" in key and key.endswith(".json")}
    assert len(offsets) == 2 and set(offsets.values()) == {1}, "a Hybrid's two tiers, once each"
    # Judging the group lists it and opens each array twice; the count is the request's, not an
    # Analysis's.
    assert metadata and max(metadata.values()) <= 3


def test_adjacent_analyses_are_read_as_one_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ogquery.top_hits import TopHitTier

    asked: list[Any] = []
    original = TopHitTier.read

    def read(self: TopHitTier, analysis_index: Any = None, **kwargs: Any) -> Any:
        asked.append(analysis_index)
        return original(self, analysis_index, **kwargs)

    monkeypatch.setattr(TopHitTier, "read", read)
    path = release("unassigned_as_eur", tmp_path / "release")
    with open_release(path).query() as query:
        whole = clumped.answer(query, ["a", "b", "c"])
        assert asked == [range(0, 3)]
        asked.clear()
        # `b`, between them, is read through and dropped; with no gap allowed it is not read.
        outer = clumped.answer(query, ["a", "c"])
        assert asked == [range(0, 3)]
        asked.clear()
        monkeypatch.setattr(clumped, "GAP_ROWS", 0)
        apart = clumped.answer(query, ["a", "c"])
        assert asked == [range(0, 1), range(2, 3)]
        asked.clear()
        monkeypatch.setattr(clumped, "RUN_ROWS", 9)  # `a` has 8 rows, `b` 2
        cut = clumped.answer(query, ["a", "b", "c"])
        assert asked == [range(0, 1), range(1, 3)]
    assert leads_of(cut) == leads_of(whole)
    assert leads_of(outer) == leads_of(apart) == [one for one in leads_of(whole) if one[0] != 1]
    assert list(outer.reports) == ["a", "c"]
    assert outer.reports == apart.reports


def test_analyses_of_two_ancestries_are_read_together(tmp_path: Path) -> None:
    """Each judged by the LD resource its own ancestry's Clumps record."""
    path = release("dense_completed", tmp_path / "release")
    with open_release(path).query() as query:
        expected = leads_of(clumped.answer(query, ["a", "b"]))

    def second(attribute: dict[str, Any]) -> None:
        for key in ("ld_stores", "ld_stores_mt"):
            attribute[key]["AFR"] = {**attribute[key]["EUR"], "name": "an-AFR-panel"}

    _edited(path, second)
    table = path / "analyses.tsv"
    with open(table, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    rows[1]["assigned_ancestry"] = "AFR"
    with open(table, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open_release(path).query() as query:
        got = clumped.answer(query, ["a", "b"])
    assert leads_of(got) == expected
    assert [(one.planned.ancestry, one.planned.label) for one in got.reports.values()] == [
        ("EUR", "store-reader-contract-EUR"), ("AFR", "an-AFR-panel")]


# -- damage -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("row", "lead", "r"), [
    (9, 7, 511),  # `b`'s second row, led from past its own slice, by a row of `c`
    (9, 0, 0),    # a member at r² 0, which joins no clump
    (9, -9, -32768),
], ids=["another-analysis", "r2", "marker"])
def test_damaged_clumps_are_refused_naming_the_analysis_and_only_when_asked_for(
    tmp_path: Path, row: int, lead: int, r: int
) -> None:
    path = release("unassigned_as_eur", tmp_path / "release")
    default = zarr.open_group(str(path / CLUMPS), mode="r+")
    default["lead"][row] = lead
    default["r"][row] = r
    with open_release(path).query() as query:
        with pytest.raises(MalformedClumps, match="Analysis 'b'"):
            clumped.answer(query, ["a", "b", "c"])
        assert len(leads_of(clumped.answer(query, ["a", "c"]))) == 5


def test_malformed_clumps_are_never_passed_over_for_ld(tmp_path: Path, other_store: Any) -> None:
    path = release("dense_completed", tmp_path / "release")
    _edited(path, lambda attribute: attribute.update(kb=5_000))  # a window never written
    with open_release(path).query() as query, pytest.raises(MalformedClumps, match="kb 5000"):
        clumped.answer(query, ["a"], ld_store=other_store)


@pytest.mark.parametrize("key", ["r2", "provenance_sha256", "name"])
@pytest.mark.parametrize("threshold", [5e-8, 1e-10])
def test_a_recorded_resource_missing_a_field_is_refused_never_read_as_another(
    tmp_path: Path, other_store: Any, key: str, threshold: float
) -> None:
    """The match is made from what the Clumps record, so a field they lack is damage: never a
    resource that is not the recorded one, clumped on the fly in its place."""
    path = release("dense_completed", tmp_path / "release")
    _edited(path, lambda attribute: attribute["ld_stores"]["EUR"].pop(key))
    with open_release(path).query() as query:
        for asked in ({}, {"ld_store": other_store}):
            with pytest.raises(MalformedClumps, match="ld_stores for 'EUR'"):
                clumped.answer(query, ["a"], threshold=threshold, **asked)


# -- the request -----------------------------------------------------------------------------


def test_with_no_ld_resource_every_analysis_that_needs_one_is_named(tmp_path: Path) -> None:
    path = release("dense_completed", tmp_path / "release")
    with open_release(path).query() as query:
        with pytest.raises(Refusal, match="b \\(EUR\\), c \\(Unassigned\\)") as refused:
            clumped.answer(query, ["c", "b"], kb=1000)
        assert refused.value.analyses == {"b": "EUR", "c": ""}
        with pytest.raises(Refusal) as refused:  # `a` is answered, `c` is not covered
            clumped.answer(query, ["a", "c"])
        assert refused.value.analyses == {"c": ""}


def test_another_ancestrys_ld_never_stands_in(tmp_path: Path, other_store: Any) -> None:
    path = release("unclumped", tmp_path / "release")
    with open_release(path).query() as query, pytest.raises(Refusal) as refused:
        clumped.answer(query, ["a"], ld_stores={"AFR": other_store})
    assert refused.value.analyses == {"a": "EUR"}


@pytest.mark.parametrize("request_", [
    {"threshold": 0.0}, {"threshold": 1.0}, {"threshold": float("nan")}, {"limit": 0},
    {"r2": "0.1"}, {"kb": True},
], ids=str)
def test_a_malformed_request_is_an_input_error(tmp_path: Path, request_: dict[str, Any]) -> None:
    path = release("dense_completed", tmp_path / "release")
    with open_release(path).query() as query:
        with pytest.raises(InputError, match=next(iter(request_))):
            clumped.answer(query, ["a"], **request_)
        with pytest.raises(UnknownAnalysisError):
            clumped.answer(query, ["a", "nobody"])


# -- the stages ------------------------------------------------------------------------------


def _over_json(value: Any) -> Any:
    """`value` as another process gets it from JSON."""
    return type(value)(**json.loads(json.dumps(asdict(value))))


def test_the_stages_run_in_processes_of_their_own(tmp_path: Path, other_store: Any) -> None:
    """As the Data API runs them: planned where nothing is open, the stored Analyses read by a
    worker with no LD resource, the others by one that holds it, and reported from both."""
    path = release("dense_completed", tmp_path / "release")
    resources = {"EUR": other_store}
    with open_release(path).query() as query:
        assert clumped.ancestries(query, ["c", "a"]) == {"a": "EUR", "c": ""}
        facts = clumped.recorded(query)
        assert facts is not None
        resource = _over_json(clumped.describe(other_store, "eur"))
        assert resource == clumped.describe(other_store, "eur")
        planned = _over_json(clumped.plan(
            {"a": "EUR", "b": "EUR"}, _over_json(facts), ld_by_ancestry={"EUR": resource}
        ))
        assert [one.source for one in planned.analyses] == ["stored"] * 2
        mixed = clumped.plan(
            {"a": "EUR", "b": "EUR"}, facts, kb=1000, ld_by_ancestry={"EUR": resource}
        )
        assert [one.source for one in mixed.analyses] == ["computed"] * 2
        both = _over_json(clumped.Plan(
            (planned.analyses[0], mixed.analyses[1]), mixed.threshold, None, False, None, 1000.0,
            facts,
        ))
        stored = clumped.read(query, both, source="stored")
        with pytest.raises(InputError, match="clumps b in eur"):
            clumped.read(query, both)
        computed = clumped.read(query, both, source="computed", ld_stores=resources)
        whole = clumped.read(query, both, ld_stores=resources)
    assert leads_of(stored) + leads_of(computed) == leads_of(whole)
    reports = {key: _over_json(one) for key, one in {**stored.reports, **computed.reports}.items()}
    assert reports == whole.reports
    assert clumped.metadata(both, reports) == whole.metadata()
    assert whole.metadata()["source"] == "mixed"


def test_a_plan_with_nothing_to_read_in_a_worker_answers_no_rows(tmp_path: Path) -> None:
    path = release("dense_completed", tmp_path / "release")
    with open_release(path).query() as query:
        planned = clumped.plan({"a": "EUR"}, clumped.recorded(query))
        nothing = clumped.read(query, planned, source="computed")
        assert (leads_of(nothing), nothing.reports, nothing.truncated) == ([], {}, False)
        assert list(query.resolve(nothing.leads)) == []
