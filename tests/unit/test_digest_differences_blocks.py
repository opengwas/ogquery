"""`array_differences` over whole answers, compared a block of rows at a time in numpy
(opengwas/opengwasdb#599): the splice proof's judge spent 88% of its Increment walk there.

The rules are `array_differences`' own (its docstring); the oracle here is those rules
written as whole-array numpy, as the comparison was before it was blocked, and every planted
difference -- at a block's edge, in its middle, in the last partial block -- is found."""

from __future__ import annotations

import math
import tracemalloc
from typing import Any

import numpy as np
import pytest

from ogquery import digests
from ogquery.encoding import codec

ROWS = 3 * digests.COMPARED_ROWS + 1234
DELTA = 0.00787


def _finite_pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    nan = np.isnan(a)
    if not np.array_equal(nan, np.isnan(b)):
        return None
    infinite = np.isinf(a)
    if not np.array_equal(infinite, np.isinf(b)) or not np.array_equal(a[infinite], b[infinite]):
        return None
    finite = ~(nan | infinite)
    return a[finite], b[finite]


def _oracle(a: np.ndarray, b: np.ndarray, tolerance: float, logit: float) -> bool:
    """Whether `a` and `b` agree, by the rules as whole arrays."""
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        if logit and max(a.itemsize, b.itemsize) > 8:
            return False
        pairs = _finite_pairs(a, b)
        if pairs is None:
            return False
        x, y = pairs
        if not logit:
            return bool(np.all(np.abs(x.astype("float64") - y) <= tolerance))
        if np.any((x < 0) | (x > 1) | (y < 0) | (y > 1)):
            return False
        x, y = x.astype("float64"), y.astype("float64")
        inside = (x > 0) & (x < 1) & (y > 0) & (y < 1)
        if not np.array_equal(x[~inside], y[~inside]):
            return False
        return bool(np.all(np.abs(codec.logit(x[inside]) - codec.logit(y[inside])) <= logit))
    if a.dtype.kind == "O" or b.dtype.kind == "O":
        def equal(x: Any, y: Any) -> bool:
            if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
                return True
            return bool(type(x) is type(y) and x == y)

        return all(equal(x, y) for x, y in zip(a.ravel().tolist(), b.ravel().tolist(), strict=True))
    return bool(np.array_equal(a, b))


def _agree(a: np.ndarray, b: np.ndarray, **tolerance: float) -> bool:
    found = digests.array_differences(
        {"s": {"q": {"eaf": a}}}, {"s": {"q": {"eaf": b}}}, **tolerance
    )
    assert found in ([], ["s/q/eaf"])
    return not found


def _frequencies(rng: np.random.Generator, dtype: str) -> np.ndarray:
    out = rng.uniform(0.001, 0.999, ROWS).astype(dtype)
    out[rng.integers(0, ROWS, 50)] = np.nan
    out[rng.integers(0, ROWS, 5)] = 0.0
    out[rng.integers(0, ROWS, 5)] = 1.0
    return out


#: Where a difference is planted: a block's first and last rows, its middle, the last row.
AT = [0, digests.COMPARED_ROWS - 1, digests.COMPARED_ROWS, 2 * digests.COMPARED_ROWS + 7, ROWS - 1]

PLANTS = {
    "nan_moved": lambda x, at: np.nan,
    "infinity": lambda x, at: np.inf,
    "negative_infinity": lambda x, at: -np.inf,
    "negative_zero": lambda x, at: -0.0 if x[at] == 0 else x[at],
    "just_over_one": lambda x, at: np.nextafter(np.float32(1), np.float32(2)),
    "below_zero": lambda x, at: -1e-30,
    "hair_outside": lambda x, at: codec.expit(codec.logit(np.float64(x[at])) + DELTA * 1.01),
    "hair_inside": lambda x, at: codec.expit(codec.logit(np.float64(x[at])) + DELTA * 0.99),
    "step": lambda x, at: x[at] + 1e-3,
    "zero_to_one": lambda x, at: 1.0 if x[at] == 0 else 0.0,
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("plant", sorted(PLANTS))
@pytest.mark.parametrize("at", AT)
def test_a_planted_float_difference_is_judged_as_the_rules_judge_it(
    dtype: str, plant: str, at: int
) -> None:
    rng = np.random.default_rng(at)
    a = _frequencies(rng, dtype)
    b = a.copy()
    if plant == "nan_moved":
        a[at] = 0.5
    b[at] = PLANTS[plant](b, at)
    for tolerance in ({}, {"eaf_tolerance": DELTA}, {"eaf_logit_tolerance": DELTA}):
        expected = _oracle(
            a, b, tolerance.get("eaf_tolerance", 0.0), tolerance.get("eaf_logit_tolerance", 0.0)
        )
        assert _agree(a, b, **tolerance) == expected, (plant, at, tolerance)
        assert _agree(b, a, **tolerance) == _oracle(
            b, a, tolerance.get("eaf_tolerance", 0.0), tolerance.get("eaf_logit_tolerance", 0.0)
        ), (plant, at, tolerance, "reversed")
    assert _agree(a, a.copy())


def test_float_arrays_of_different_widths_are_judged_as_the_rules_judge_them() -> None:
    rng = np.random.default_rng(7)
    a = _frequencies(rng, "float64")
    b = a.astype("float32")
    for tolerance in ({}, {"eaf_tolerance": DELTA}, {"eaf_logit_tolerance": DELTA}):
        assert _agree(a, b, **tolerance) == _oracle(
            a, b, tolerance.get("eaf_tolerance", 0.0), tolerance.get("eaf_logit_tolerance", 0.0)
        ), tolerance


LABELS = np.array(["observed", "imputed", "absent"], dtype=object)

TEXT_PLANTS = {
    "other_label": lambda: "imputed!",
    "none": lambda: None,
    "numpy_str": lambda: np.str_("observed"),
    "bytes": lambda: b"observed",
    "nan": lambda: float("nan"),
    "number": lambda: 1,
    "equal_copy": lambda: "".join(["obs", "erved"]),
}


@pytest.mark.parametrize("plant", sorted(TEXT_PLANTS))
@pytest.mark.parametrize("at", AT)
def test_a_planted_label_difference_is_judged_as_the_rules_judge_it(plant: str, at: int) -> None:
    rng = np.random.default_rng(at)
    a = LABELS[rng.integers(0, 3, ROWS)]
    a[at] = "observed"
    b = a.copy()
    b[at] = TEXT_PLANTS[plant]()
    assert _agree(a, b) == _oracle(a, b, 0.0, 0.0), plant
    assert _agree(b, a) == _oracle(b, a, 0.0, 0.0), plant
    # The same labels made again, as another release's walk makes them: equal, not identical.
    remade = np.array([str(v) for v in a.tolist()], dtype=object)
    assert _agree(a, remade)


def test_a_whole_answer_is_compared_within_a_few_blocks_of_memory() -> None:
    """A whole answer's arrays are compared a block of `COMPARED_ROWS` rows at a time: what
    the comparison allocates stays within a few blocks, however many rows it compares,
    never a copy of a whole array (a 24 M-row answer's float64 pairs, or its labels as a
    list, is 190 MB a column)."""
    rows = 4_000_000
    rng = np.random.default_rng(1)
    eaf = rng.uniform(0.001, 0.999, rows).astype("float32")
    eaf[::1000] = np.nan
    other = eaf.copy()
    other[1::7] = np.nextafter(other[1::7], np.float32(1))  # agree within DELTA, not bitwise
    z = rng.normal(size=rows).astype("float32")
    labels = LABELS[rng.integers(0, 3, rows)]
    remade = np.array([str(v) for v in labels.tolist()], dtype=object)
    ours = {"s": {"q": {"eaf": eaf, "z": z, "status": labels}}}
    theirs = {"s": {"q": {"eaf": other, "z": z.copy(), "status": remade}}}
    for tolerance in ({"eaf_tolerance": DELTA}, {"eaf_logit_tolerance": DELTA}):
        tracemalloc.start()
        try:
            found = digests.array_differences(ours, theirs, **tolerance)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert found == [], tolerance
        assert peak <= 64 * digests.COMPARED_ROWS, (tolerance, peak)
