"""`array_differences(eaf_logit_tolerance=)`: `eaf` compared in logit (ADR 0109 §5 / D2,
opengwas/opengwasdb#522)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ogquery import digests

DELTA = 0.00787


def _eaf(*values: float) -> dict[str, dict[str, Any]]:
    return {"shapes": {"q": {"eaf": np.array(values, dtype=np.float64)}}}


def _differ(a: float, b: float, **tolerance: float) -> bool:
    found = digests.array_differences(_eaf(a), _eaf(b), **tolerance)
    assert found in ([], ["shapes/q/eaf"])
    return bool(found)


def test_a_pair_the_subtraction_forgives_differs_in_logit() -> None:
    # logit(0.011) - logit(0.010) = -4.498799058824342 - -4.59511985013459 = 0.0963 (math.log).
    assert not _differ(0.010, 0.011, eaf_tolerance=DELTA)
    assert _differ(0.010, 0.011, eaf_logit_tolerance=DELTA)


# (centre, a value at logit distance DELTA * (1 - 1e-4), one at DELTA * (1 + 1e-4)): each value is
# expit(logit(centre) + DELTA * factor), computed once in 40-digit decimal arithmetic.
HAIRS = [
    (0.5, 0.50196729309803823, 0.50196768659194524),
    (0.02, 0.020154820567559462, 0.020154851651885283),
]


@pytest.mark.parametrize(("centre", "inside", "outside"), HAIRS)
def test_a_hair_inside_agrees_and_a_hair_outside_differs(
    centre: float, inside: float, outside: float
) -> None:
    assert not _differ(centre, inside, eaf_logit_tolerance=DELTA)
    assert _differ(centre, outside, eaf_logit_tolerance=DELTA)
    assert not _differ(inside, centre, eaf_logit_tolerance=DELTA)
    assert _differ(outside, centre, eaf_logit_tolerance=DELTA)


def test_a_float32_pair_at_the_threshold() -> None:
    # float32 values whose logit distance from 0.5 is 0.0077913 (inside DELTA) and 0.0079487
    # (outside), from expit(DELTA * 0.99) and expit(DELTA * 1.01) in decimal arithmetic.
    centre = np.array([0.5], np.float32)
    inside = np.array([0.501947820186615], np.float32)
    outside = np.array([0.5019871592521667], np.float32)

    def found(other: np.ndarray) -> list[str]:
        return digests.array_differences(
            {"s": {"q": {"eaf": centre}}}, {"s": {"q": {"eaf": other}}}, eaf_logit_tolerance=DELTA
        )

    assert found(inside) == []
    assert found(outside) == ["s/q/eaf"]


def test_a_longdouble_just_above_one_is_not_rounded_onto_one() -> None:
    one = np.longdouble(1)
    above = np.nextafter(one, np.longdouble(2))
    assert above > one
    for delta in (DELTA, 1e9):
        found = digests.array_differences(
            {"s": {"q": {"eaf": np.array([one])}}},
            {"s": {"q": {"eaf": np.array([above])}}},
            eaf_logit_tolerance=delta,
        )
        assert found == ["s/q/eaf"]


def test_a_non_float_eaf_differs_in_logit_mode() -> None:
    ints = {"s": {"q": {"eaf": np.array([0, 1])}}}
    assert digests.array_differences(ints, ints, eaf_logit_tolerance=DELTA) == ["s/q/eaf"]


@pytest.mark.parametrize("delta", [0.0, DELTA, 1e9])
def test_the_ends_agree_only_with_themselves(delta: float) -> None:
    assert not _differ(0.0, 0.0, eaf_logit_tolerance=delta)
    assert not _differ(1.0, 1.0, eaf_logit_tolerance=delta)
    assert _differ(0.0, 1e-9, eaf_logit_tolerance=delta)
    assert _differ(1e-9, 0.0, eaf_logit_tolerance=delta)
    assert _differ(1.0, 1 - 1e-9, eaf_logit_tolerance=delta)
    assert _differ(0.0, 1.0, eaf_logit_tolerance=delta)


def test_nan_and_infinity_rules_are_kept() -> None:
    assert not _differ(np.nan, np.nan, eaf_logit_tolerance=DELTA)
    assert _differ(np.nan, 0.5, eaf_logit_tolerance=DELTA)
    assert _differ(0.5, np.nan, eaf_logit_tolerance=DELTA)
    assert not _differ(np.inf, np.inf, eaf_logit_tolerance=DELTA)
    assert _differ(np.inf, 0.5, eaf_logit_tolerance=1e9)


@pytest.mark.parametrize("bad", [1.2, -0.1])
@pytest.mark.parametrize("delta", [DELTA, 1e9])
def test_a_value_outside_zero_one_is_never_within_a_tolerance(bad: float, delta: float) -> None:
    assert _differ(bad, bad, eaf_logit_tolerance=delta)
    assert _differ(bad, 0.5, eaf_logit_tolerance=delta)
    assert _differ(0.5, bad, eaf_logit_tolerance=delta)


def test_other_fields_stay_exact_under_the_logit_tolerance() -> None:
    def shape(z: float) -> dict[str, dict[str, Any]]:
        return {"shapes": {"q": {"z": np.array([z]), "eaf": np.array([0.5])}}}

    assert digests.array_differences(shape(1.0), shape(1.0 + 1e-9), eaf_logit_tolerance=1.0) == [
        "shapes/q/z"
    ]


def test_both_tolerances_are_refused() -> None:
    found = _eaf(0.5)
    with pytest.raises(ValueError, match="eaf_tolerance.*eaf_logit_tolerance"):
        digests.array_differences(found, found, eaf_tolerance=0.1, eaf_logit_tolerance=0.1)


@pytest.mark.parametrize("delta", [float("nan"), float("inf"), -float("inf"), -1e-3])
def test_a_logit_tolerance_that_is_not_finite_and_non_negative_is_refused(delta: float) -> None:
    found = _eaf(0.5)
    with pytest.raises(ValueError, match="eaf_logit_tolerance"):
        digests.array_differences(found, found, eaf_logit_tolerance=delta)


def test_the_docstring_states_the_logit_rule() -> None:
    doc = digests.array_differences.__doc__ or ""
    assert "logit" in doc and "§5" in doc and "D2" in doc
