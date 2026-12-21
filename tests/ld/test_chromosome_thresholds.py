"""Each chromosome's own Far Threshold for a threshold-free clump or proxies request (#60)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from store_copies import TEST_STORE
from test_genotype_masks import X_POSITIONS, Y_POSITIONS, Y_T_FAR
from test_partner_row_reads import counted_reads

import ogquery.ld
from ogquery.ld.store import StoreReader

pytest_plugins = ("test_genotype_masks",)


def _assert_clumps_equal(actual: Any, expected_parts: tuple[Any, ...]) -> None:
    """Rows equal the independent explicit calls, without depending on part concatenation order."""
    expected = {
        str(alid): (chrom, position, score, lead, r)
        for part in expected_parts
        for alid, chrom, position, score, lead, r in zip(
            part.alid, part.chrom, part.position, part.score, part.lead, part.r, strict=True
        )
    }
    assert len(actual) == len(expected)
    for alid, chrom, position, score, lead, r in zip(
        actual.alid, actual.chrom, actual.position, actual.score, actual.lead, actual.r, strict=True
    ):
        want = expected[str(alid)]
        assert (str(chrom), int(position), float(score), str(lead)) == (
            str(want[0]), int(want[1]), float(want[2]), str(want[3])
        )
        np.testing.assert_array_equal(r, want[4])


@pytest.mark.genotype
def test_clump_none_uses_each_masked_chromosome_s_own_t_far(masked: Any) -> None:
    x = [f"X:{p}:A:C" for p in X_POSITIONS]
    y = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    alids = [*x, *y]
    score = np.arange(len(alids), 0, -1.0)
    expected = (
        masked.clump(x, score[: len(x)], r2=masked.t_far_of("X"), kb=5000),
        masked.clump(y, score[len(x) :], r2=Y_T_FAR, kb=5000),
    )

    actual = masked.clump(alids, score, r2=None, kb=5000)

    _assert_clumps_equal(actual, expected)
    assert actual.r2 is None
    assert actual.r2_by_chromosome == {"X": masked.t_far_of("X"), "Y": Y_T_FAR}


def _assert_proxies_equal(actual: Any, expected_parts: tuple[Any, ...]) -> None:
    for column, values in actual.columns().items():
        np.testing.assert_array_equal(
            values,
            np.concatenate([getattr(part, column) for part in expected_parts]),
            err_msg=column,
        )
    assert actual.absent == tuple(key for part in expected_parts for key in part.absent)


@pytest.mark.genotype
def test_proxies_none_uses_each_masked_chromosome_s_own_t_far(masked: Any) -> None:
    x = [f"X:{p}:A:C" for p in X_POSITIONS]
    y = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    expected = (
        masked.proxies(x, r2=masked.t_far_of("X"), kb=5000),
        masked.proxies(y, r2=Y_T_FAR, kb=5000),
    )

    actual = masked.proxies([*x, *y], r2=None, kb=5000)

    _assert_proxies_equal(actual, expected)
    assert actual.r2_min is None
    assert actual.r2_by_chromosome == {"X": masked.t_far_of("X"), "Y": Y_T_FAR}
    assert actual.t_far == max(masked.t_far_of("X"), Y_T_FAR)


def test_proxies_none_equals_the_test_store_s_explicit_t_far() -> None:
    store = ogquery.ld.open(TEST_STORE)
    rows = np.arange(1056, dtype=np.int64)[::11]
    alids = store._reader.alids_of(rows).tolist()
    expected = store.proxies(alids, r2=store.t_far, kb=3000)

    actual = store.proxies(alids, r2=None, kb=3000)

    _assert_proxies_equal(actual, (expected,))
    assert actual.r2_min is None
    assert actual.r2_by_chromosome == {"21": store.t_far, "22": store.t_far}
    assert actual.t_far == expected.t_far


@pytest.mark.genotype
@pytest.mark.parametrize("query", ["clump", "proxies"])
@pytest.mark.parametrize("requested", [None, 0.8])
def test_the_report_names_present_and_absent_chromosomes_at_the_requested_r2(
    masked: Any, query: str, requested: float | None
) -> None:
    alids = [f"X:{X_POSITIONS[0]}:A:C", "Y:1:A:C"]
    if query == "clump":
        actual = masked.clump(alids, [2.0, 1.0], r2=requested, kb=5000)
        assert actual.r2 is requested
    else:
        actual = masked.proxies(alids, r2=requested, kb=5000)
        assert actual.r2_min is requested
    expected = 0.8 if requested is not None else None
    assert actual.r2_by_chromosome == {
        "X": masked.t_far_of("X") if expected is None else expected,
        "Y": Y_T_FAR if expected is None else expected,
    }
    assert actual.absent == ("Y:1:A:C",)


def test_clump_none_reads_each_lead_s_partner_row_once_like_explicit_r2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = np.arange(1056, dtype=np.int64)[::7]
    alids = ogquery.ld.open(TEST_STORE)._reader.alids_of(rows).tolist()
    score = np.abs(np.linspace(1.0, 6.0, len(alids)))
    row_reads: list[tuple[str, int]] = []
    original = StoreReader.partner_row

    def counted(self: StoreReader, chrom: str, local_row: int) -> Any:
        row_reads.append((chrom, local_row))
        return original(self, chrom, local_row)

    monkeypatch.setattr(StoreReader, "partner_row", counted)
    explicit_store = ogquery.ld.open(TEST_STORE)
    with counted_reads(explicit_store._reader, monkeypatch) as explicit_frames:
        expected = explicit_store.clump(alids, score, r2=explicit_store.t_far, kb=3000)
    expected_rows = sorted(row_reads)
    expected_frames = (sorted(explicit_frames.preads), sorted(explicit_frames.ranges))

    row_reads.clear()
    actual_store = ogquery.ld.open(TEST_STORE)
    with counted_reads(actual_store._reader, monkeypatch) as actual_frames:
        actual = actual_store.clump(alids, score, r2=None, kb=3000)

    assert sorted(row_reads) == expected_rows
    assert len(row_reads) == len(set(row_reads)) == len(actual.leads())
    assert (sorted(actual_frames.preads), sorted(actual_frames.ranges)) == expected_frames
    assert actual_frames.total > 0
    _assert_clumps_equal(actual, (expected,))


def test_clump_none_has_the_same_answer_at_one_and_two_workers() -> None:
    rows = np.arange(1056, dtype=np.int64)[::7]
    alids = ogquery.ld.open(TEST_STORE)._reader.alids_of(rows).tolist()
    score = np.abs(np.linspace(1.0, 6.0, len(alids)))
    answers = []
    for workers in (1, 2):
        store = ogquery.ld.open(TEST_STORE)
        store._reader._set_query_workers(workers)
        answers.append(store.clump(alids, score, r2=None, kb=100))
    for column, values in answers[0].columns().items():
        np.testing.assert_array_equal(answers[1].columns()[column], values, err_msg=column)
    assert answers[0].r2_by_chromosome == answers[1].r2_by_chromosome
    assert answers[0].leads().tolist() == answers[1].leads().tolist()


def test_clump_none_equals_the_test_store_s_explicit_t_far() -> None:
    store = ogquery.ld.open(TEST_STORE)
    rows = np.arange(1056, dtype=np.int64)[::7]
    alids = store._reader.alids_of(rows).tolist()
    score = np.abs(np.linspace(1.0, 6.0, len(alids)))
    expected = store.clump(alids, score, r2=store.t_far, kb=3000)

    actual = store.clump(alids, score, r2=None, kb=3000)

    _assert_clumps_equal(actual, (expected,))
    assert actual.absent == expected.absent
    assert actual.r2 is None
    assert actual.r2_by_chromosome == {"21": store.t_far, "22": store.t_far}
