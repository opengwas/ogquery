"""A scored cell's Status, and the r2_pred / effective_n columns (ogquery#35).

Expected values are literals from the contract: `decode(code) = code / 254`,
`effective_n = sample_size x decode(code)`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import ogquery.associations as oa
import ogquery.encoding.plan as plan

NAN = np.nan
OBSERVED_ROWS = {"z": [1.0, 2.0, NAN], "se": [0.1, 0.2, NAN]}


def _record(
    codes: list[int], z: list[float], se: list[float], analysis: Any = 0
) -> oa.Associations:
    return oa.Associations.from_decoded(
        np.arange(len(z)),
        analysis,
        np.array(z, np.float32),
        np.array(se, np.float32),
        None,
        np.array(codes, np.uint8),
        scored=True,
    )


@pytest.mark.parametrize(
    ("z", "se", "code", "expected"),
    [
        (1.0, 0.1, 255, oa.State.OBSERVED),
        (1.0, 0.1, 254, oa.State.IMPUTED),
        (1.0, 0.1, 127, oa.State.IMPUTED),
        (1.0, 0.1, 1, oa.State.IMPUTED),
        (NAN, NAN, 255, oa.State.MISSING),
        (NAN, NAN, 127, oa.State.IMPUTED_MISSING),
        (1.0, NAN, 255, oa.State.PARTIAL),
        (1.0, NAN, 127, oa.State.PARTIAL),
        # A fill with code 0 is dropped by a writer, so a stored 0 is invalid.
        (1.0, 0.1, 0, oa.State.FLAG_INVALID),
    ],
)
def test_a_scored_cell_is_imputed_when_its_code_is_not_the_sentinel(z, se, code, expected) -> None:
    got = oa.classify(
        np.array([z], np.float32), np.array([se], np.float32), np.array([code], np.uint8),
        scored=True,
    )
    assert oa.State(int(got[0])) is expected


def test_code_one_is_a_score_not_the_old_imputed_flag() -> None:
    # Under 0.3.x flag 1 is "imputed" and flag 0 "observed"; here 1 is a score of 1/254.
    flagged = oa.classify(np.array([1.0], np.float32), np.array([0.1], np.float32), np.array([0]))
    scored = oa.classify(
        np.array([1.0], np.float32), np.array([0.1], np.float32), np.array([0], np.uint8),
        scored=True,
    )
    assert oa.State(int(flagged[0])) is oa.State.OBSERVED
    assert oa.State(int(scored[0])) is oa.State.FLAG_INVALID


def test_r2_pred_is_the_decoded_score_on_imputed_rows_and_nan_elsewhere() -> None:
    found = _record([255, 254, 127, 255], [1.0, 2.0, 3.0, NAN], [0.1, 0.2, 0.3, NAN])
    assert found["association_status"].tolist() == ["observed", "imputed", "imputed", "missing"]
    got = found["r2_pred"]
    assert got.dtype == np.float64
    assert got[1:3].tolist() == [1.0, 0.5]
    assert np.isnan(got[[0, 3]]).all()


def test_effective_n_is_sample_size_times_the_score_exactly() -> None:
    found = _record([255, 254, 127, 1], [1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4])
    found = found.with_sample_sizes(np.array([1000.0]))
    got = found["effective_n"]
    assert got.dtype == np.float64
    assert got[1] == 1000.0
    assert got[2] == 500.0
    assert got[3] == 1000.0 * 1 / 254
    assert np.isnan(got[0])


def test_effective_n_follows_each_rows_own_analysis() -> None:
    found = oa.Associations.from_decoded(
        np.array([0, 1]), np.array([0, 2]), np.array([1.0, 2.0], np.float32),
        np.array([0.1, 0.2], np.float32), None, np.array([254, 127], np.uint8), scored=True,
    ).with_sample_sizes(np.array([100.0, np.nan, 40000.0]))
    assert found["effective_n"].tolist() == [100.0, 20000.0]


def test_observed_rows_keep_n_and_carry_no_score() -> None:
    found = oa.Associations.from_decoded(
        np.array([0, 1]), 0, np.array([1.0, 2.0], np.float32), np.array([0.1, 0.2], np.float32),
        None, np.array([255, 254], np.uint8), np.array([555.0, np.nan]), scored=True,
    ).with_sample_sizes(np.array([1000.0]))
    assert found["n"][0] == 555.0 and np.isnan(found["n"][1])
    assert np.isnan(found["r2_pred"][0]) and np.isnan(found["effective_n"][0])
    assert found["effective_n"][1] == 1000.0


def test_an_imputed_row_of_an_analysis_without_a_positive_sample_size_is_refused() -> None:
    found = _record([254], [1.0], [0.1])
    for bad in (np.nan, 0.0, -5.0):
        with pytest.raises(oa.MissingSampleSize, match="sample_size"):
            found.with_sample_sizes(np.array([bad]))


def test_a_blank_sample_size_does_not_matter_where_nothing_is_imputed() -> None:
    found = _record([255, 255], [1.0, 2.0], [0.1, 0.2]).with_sample_sizes(np.array([np.nan]))
    assert np.isnan(found["effective_n"]).all()


def test_the_columns_survive_row_selection_and_joining() -> None:
    found = _record([255, 254, 127], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3])
    found = found.with_sample_sizes(np.array([1000.0]))
    picked = found.take(np.array([2, 1]))
    assert picked["r2_pred"].tolist() == [0.5, 1.0]
    assert picked["effective_n"].tolist() == [500.0, 1000.0]
    both = oa.Associations.concat([found, picked])
    assert both["effective_n"].tolist()[3:] == [500.0, 1000.0]
    assert list(found.observed_only().status) == [oa.Status.OBSERVED]


def test_observed_only_never_decodes_the_score(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_codes: Any) -> Any:
        raise AssertionError("decode_r2 called")

    found = _record([255, 254, 127], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3])
    monkeypatch.setattr(plan, "decode_r2", boom)
    monkeypatch.setattr(oa.record, "decode_r2", boom, raising=False)
    kept = found.observed_only()
    assert kept.count == 1 and kept.status.tolist() == [oa.Status.OBSERVED]


def test_an_unscored_record_has_neither_column() -> None:
    found = oa.Associations.from_decoded(
        np.array([0]), 0, np.array([1.0], np.float32), np.array([0.1], np.float32),
        None, np.array([1]),
    )
    assert "r2_pred" not in found and "effective_n" not in found
    with pytest.raises(KeyError):
        found["r2_pred"]
