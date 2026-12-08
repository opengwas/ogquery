"""The r2_pred score codec (ogquery#35): codes 0-254 are code/254, 255 is "no score"."""

from __future__ import annotations

import numpy as np
import pytest

import ogquery.encoding.plan as plan
from ogquery.encoding.plan import R2_NONE, R2_SCALE, decode_r2


def test_constants_are_the_contracts() -> None:
    assert (R2_NONE, R2_SCALE) == (255, 254)


def test_codes_0_to_254_decode_to_code_over_254_and_255_is_nan() -> None:
    out = decode_r2(np.arange(256, dtype=np.uint8))
    assert out.dtype == np.float64
    assert np.array_equal(out[:255], np.arange(255) / 254.0)
    assert np.isnan(out[255])
    assert out[254] == 1.0 and out[127] == 0.5 and out[0] == 0.0


def test_the_sentinel_is_never_divided(monkeypatch: pytest.MonkeyPatch) -> None:
    # With a zero divisor any score would raise; the sentinel is masked first, so it does not.
    monkeypatch.setattr(plan, "R2_SCALE", 0)
    with np.errstate(divide="raise", invalid="raise"):
        assert np.isnan(decode_r2(np.array([255, 255], dtype=np.uint8))).all()
        with pytest.raises(FloatingPointError):
            decode_r2(np.array([5], dtype=np.uint8))
