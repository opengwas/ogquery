"""The statistics a stored z and SE imply, and the |z| a p-value threshold cuts at.

A Store Release stores z and SE; its beta is ``z * se`` and its two-sided p is
``erfc(|z| / sqrt(2))``. The rules that follow live here, without scipy (#464):

- `association_statistics`, the one derivation of `beta`, `pval` and `log10_p`
  from a result's z and SE arrays (ADR 0104). Every query record and every
  resolved row carries its output; nothing else in the package derives them;
- `p_value_from_z`, the scalar p, and `p_values_from_z`, it over an array: the
  validator's recomputation of a 0.2 Top-Hit tier's stored `p_value` (#471);
- `log10_p_two_sided`, its log10 over an array, which result resolution reports
  as `log10_p`. It stays finite and exact where p itself is lost in float64 --
  subnormal from |z| = 37.5, 0.0 from |z| = 38.5 -- as at the FADS1/FADS2
  window's |z| = 47.8 (issue #104);
- `p_text_from_log10`, the p a log10 p names, as text to six significant digits:
  exact where p itself is below float64's range (`3.2e-412`), as the command line
  prints it (ADR 0005, decision 20);
- `z_critical`, the |z| a threshold cuts at. The Top-Hit Index build, the
  Ragged scan fallback and the validator all cut there and nowhere else.

They replace scipy's ``norm.logsf`` and ``erfcinv``. Against a 50-digit
reference on 809 points across -40 <= z <= 40, `log10_p_two_sided`'s largest
relative error is 3.9e-16 (|z| = 36.35) on glibc and 4.8e-16 on macOS's libm; the
libm's `erf`/`erfc` and `log` set its last bits, and the test holds it to five ulps
(`LIBM_BOUND`). It agrees with the scipy form to 1e-12 wherever that form is
itself that accurate: for |z| below about 1e-3 scipy's p is ``0.5 - tiny``
rounded, and its log10 is off by up to 1.3e-4 relative at |z| = 1e-12, where
this one is not. `z_critical` agrees with scipy's to a
few ulps, with no float32 |z| between the two at any Top-Hit Index threshold
(`tests/unit/test_store_reader_stats.py`).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

_LN10 = math.log(10.0)
_SQRT_HALF = math.sqrt(0.5)
_LOG_SQRT_PI = 0.5 * math.log(math.pi)

#: Below this argument `math.erf` is the accurate route: p is close to 1, and
#: ``log1p(-erf(y))`` keeps the digits ``log(erfc(y))`` would round away.
_NEAR_ONE = 0.5

#: From here on ``erfc(y)`` nears float64's subnormal range (it goes subnormal at
#: y = 26.54, |z| = 37.5), so the asymptotic series takes over; erfc(26) is
#: 5.7e-296, still a normal float with its full precision.
_TAIL = 26.0

#: Terms of the asymptotic series kept. At y = 26 the eighth is 1.6e-17 of the
#: first and the first one left out 1.8e-19, below float64's precision.
_TAIL_TERMS = 8

#: The decimals of the mantissa `p_text_from_log10` writes: six significant digits.
_P_DECIMALS = 5


def p_value_from_z(z: float) -> float:
    """Return the two-sided normal p-value implied by a Z score."""

    return math.erfc(abs(z) / math.sqrt(2.0))


def p_values_from_z(z: np.ndarray) -> np.ndarray:
    """`p_value_from_z` of every element of `z`, as float64, once per distinct |z|.

    No SE is asked: unlike `association_statistics`' `pval`, an infinite SE does not
    blank it. What a 0.2 Top-Hit tier stored as `p_value` (ADR 0102, #471).
    """
    return _each_distinct_magnitude(z, p_value_from_z)


def _log_erfc_tail(y: float) -> float:
    """``log(erfc(y))`` for large y, by the asymptotic expansion

    ``erfc(y) = exp(-y²) / (y sqrt(pi)) * (1 - 1/(2y²) + 3/(2y²)² - 15/(2y²)³ + ...)``.
    """
    step = 1.0 / (2.0 * y * y)
    term = series = 1.0
    for k in range(1, _TAIL_TERMS):
        term *= -(2 * k - 1) * step
        series += term
    return -y * y - math.log(y) - _LOG_SQRT_PI + math.log(series)


def _log_erfc(y: float) -> float:
    """``log(erfc(y))`` for y >= 0 (or NaN), accurate across the whole range."""
    if y == 0.0:
        return 0.0  # p = 1, and +0.0 rather than log1p(-0.0)'s -0.0
    if y < _NEAR_ONE:
        return math.log1p(-math.erf(y))
    if y < _TAIL:
        return math.log(math.erfc(y))
    return _log_erfc_tail(y)


def log10_p_two_sided(z: np.ndarray) -> np.ndarray:
    """Vectorised log10 of `p_value_from_z`, stable where the plain erfc-based p
    itself is lost: it goes subnormal at |z| = 37.5 and is 0.0 from |z| = 38.5 in
    float64, and the FADS1/FADS2 window's |z| = 47.8 (issue #104) is past both.
    Computed in log space rather than as ``log(p_value_from_z(z))``, which would
    have lost the value to underflow before the log is taken. NaN stays NaN; an
    infinite |z| is ``-inf``.

    Evaluated once per distinct |z|: a stored z is quantised -- a fixed-point
    plane holds at most 65,536 codes, a `float16` one 65,536 values -- so a
    result of millions of associations has a few thousand distinct |z|, and this
    is as fast as scipy's vectorised form on them (2M quantised z: 0.11 s
    against 0.17 s). A result of millions of distinct unquantised z, which no
    Store holds, takes about four times scipy's.
    """
    return _each_distinct_magnitude(z, _log10_p_of)


def _log10_p_of(y: float) -> float:
    """log10 of `p_value_from_z` at ``|z| = y`` (`log10_p_two_sided`)."""
    return _log_erfc(y * _SQRT_HALF) / _LN10


def p_text_from_log10(log10_p: float) -> str:
    """The p whose log10 is `log10_p`, as text to six significant digits with trailing zeros
    trimmed, worked out from the log so a p below float64's range is still written: -411.49485 is
    ``3.2e-412``, log10(5.02e-8) is ``5.02e-08`` (never ``5e-08``, which would read as passing
    5e-8), with as many exponent digits as needed. An infinite log (an infinite |z|) is ``0e+00``;
    NaN names no p, and is a `ValueError`: a caller writes its own NA."""
    if math.isnan(log10_p):
        raise ValueError("log10 p is NaN: it names no p")
    if log10_p == -math.inf:
        return "0e+00"
    exponent = math.floor(log10_p)
    mantissa = round(10.0 ** (log10_p - exponent), _P_DECIMALS)
    if mantissa >= 10.0:  # 9.999995 and above round into the next decade
        mantissa, exponent = mantissa / 10.0, exponent + 1
    digits = f"{mantissa:.{_P_DECIMALS}f}".rstrip("0").rstrip(".")
    return f"{digits}e{exponent:+03d}"


def _each_distinct_magnitude(z: np.ndarray, rule: Callable[[float], float]) -> np.ndarray:
    """``rule(|z|)`` for every element of `z`, as float64, evaluated once per
    distinct |z| (see `log10_p_two_sided` for why that is fast on a stored z)."""
    (result,) = _each_distinct_magnitude_of(z, rule)
    return result


def _each_distinct_magnitude_of(
    z: np.ndarray, *rules: Callable[[float], float]
) -> tuple[np.ndarray, ...]:
    """`_each_distinct_magnitude` of each of `rules`, from one search for the distinct |z|.

    |z| is found in `z`'s own floating dtype, where `abs` is exact and each value casts to
    float64 exactly: the same distinct values, in the same order, as in float64, from a sort
    of half the bytes of a `float32` plane's z (opengwas/opengwasdb#599: 579 s of a walk)."""
    z = np.asarray(z)
    own = z if np.issubdtype(z.dtype, np.floating) else z.astype("float64")
    magnitude = np.abs(own)
    distinct, where = np.unique(magnitude.ravel(), return_inverse=True)
    at = distinct.astype("float64").tolist()
    out = []
    for rule in rules:
        values = np.fromiter(map(rule, at), dtype="float64", count=len(at))
        out.append(values[where].reshape(magnitude.shape))
    return tuple(out)


class AssociationStatistics(NamedTuple):
    """What a stored z and SE imply, one float64 value per association (ADR 0104)."""

    #: ``z * se``, on the Stored Effect Scale.
    beta: np.ndarray
    #: The two-sided p, ``erfc(|z| / sqrt(2))``: 0.0 where it is below float64's
    #: range (|z| above about 38.5) and subnormal just before; `log10_p` is exact there.
    pval: np.ndarray
    #: log10 of `pval`, finite and exact where `pval` underflows.
    log10_p: np.ndarray


def association_statistics(z: np.ndarray, se: np.ndarray) -> AssociationStatistics:
    """`beta`, `pval` and `log10_p` for each association, from its z and SE (ADR 0104).

    float64 whatever the planes' dtype. A missing association -- z or SE NaN --
    is NaN in all three. So is one whose SE is infinite: an SE above a `float16`
    plane's range is an error a release before format 0.2.3 may still hold
    (ADR 0068), and a beta of ``z * inf`` or a p from its z alone would read as
    a value. An infinite z with a finite SE keeps its infinities: beta ±inf, p
    0.0, log10_p -inf.

    `log10_p` is `log10_p_two_sided`'s, and `pval` is `p_value_from_z`'s, bit for
    bit; each is evaluated once per distinct |z|.
    """
    z64 = np.asarray(z, dtype="float64")
    se64 = np.asarray(se, dtype="float64")
    if z64.shape != se64.shape:
        raise ValueError(f"z and se differ in shape: {z64.shape} and {se64.shape}")
    with np.errstate(invalid="ignore"):  # 0 * inf; set to NaN below with the rest
        beta = z64 * se64
    pval, log10_p = _each_distinct_magnitude_of(z, p_value_from_z, _log10_p_of)
    unusable = ~np.isfinite(se64)
    for values in (beta, pval, log10_p):
        values[unusable] = np.nan
    return AssociationStatistics(beta, pval, log10_p)


def z_critical(threshold: float) -> float:
    """|z| cutoff equivalent to two-sided p <= threshold.

    The stored p-value is ``p = erfc(|z| / sqrt(2))`` (`p_value_from_z`), so
    ``p <= threshold`` is exactly ``|z| >= -Φ⁻¹(threshold / 2)``. Thresholding on
    ``|z|`` lets the hot path avoid computing a p-value for every cell. The index
    build, the Ragged scan fallback and the validator all cut here and nowhere
    else.
    """

    return -statistics.NormalDist().inv_cdf(threshold / 2.0)


def clears_cutoff(z: np.ndarray, threshold: float) -> np.ndarray:
    """Which of `z` have two-sided p <= `threshold`: ``|z| >= z_critical``.

    The one comparison the index build, the Ragged scan and a reader's tier
    agree on; a NaN clears nothing.
    """
    # float64: a float32 `z` against a Python float would be compared in float32, rounding the
    # cutoff and keeping a hit whose p is just above `threshold`.
    out: np.ndarray = np.abs(np.asarray(z, dtype=np.float64)) >= z_critical(threshold)
    return out
