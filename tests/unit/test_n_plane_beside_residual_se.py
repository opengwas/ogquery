"""An `n` plane no longer decides how `se` is coded (opengwas/opengwasdb#586).

ADR 0067 §4 kept `se` in `float16` beside a per-association `n` plane, and a reader
refused a block declaring the two together. opengwasdb ADR 0117 lifts the rule: the SEs
are the same values whether or not a Store keeps their rows' N, and the residual codec's
own gates bound its error whatever N did to them. So a block declaring `n` beside an
`int8_residual` `se` reads, and the plan's decision picks `se` from its measurements alone.
"""

from __future__ import annotations

from typing import Any

from ogquery.encoding.plan import (
    EncodingMeasurements,
    NEncoding,
    SeEncoding,
    SeMeasurements,
    StoreEncoding,
)

_BLOCK: dict[str, Any] = {
    "version": 3,
    "z": {"kind": "int16_fixed", "scale": 1024},
    "se": {"kind": "int8_residual", "residual_range": 1.0},
    "eaf": {"kind": "float32"},
    "n": {"kind": "uint32"},
}


def test_a_block_declaring_n_beside_a_residual_se_reads_and_round_trips() -> None:
    plan = StoreEncoding.from_manifest(dict(_BLOCK))
    assert plan.n == NEncoding()
    assert plan.se == SeEncoding("int8_residual", 1.0)
    assert plan.to_manifest() == _BLOCK


def test_the_decision_codes_se_by_its_measurements_whether_or_not_n_is_kept() -> None:
    measured = SeMeasurements(
        eligible=True,
        exception_fraction={0.5: 0.0},
        worst_relative_error={0.5: 0.002},
        compressed_bytes={0.5: 100},
        float16_compressed_bytes=1000,
    )
    without = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, se=measured))
    with_n = StoreEncoding.decide(EncodingMeasurements(n_analyses=1, se=measured, n_plane=True))
    assert without.se == SeEncoding("int8_residual", 0.5), "the measurements choose a residual"
    assert with_n.se == without.se
    assert with_n.n == NEncoding() and without.n is None
