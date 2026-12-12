"""The Dense per-variant N grid's declaration and layout (opengwas/opengwasdb#585, ADR 0117).

A Dense Store Release that keeps its flagged Analyses' row N declares the grid in its
`encoding` block as `n_grid`: its kind and its column map to `analysis_index`. A block
without the key is every release without a grid, and reads as it always did; the plan
keeps the declaration through every round trip, so a manifest rewritten from it never
drops a grid it carries. The grid is not the Ragged `n` plane: declaring it leaves `se`'s
plan alone (ADR 0067 §4's float16 rule, now lifted, was only ever the plane's).
"""

from __future__ import annotations

from typing import Any

import pytest

from ogquery.encoding.plan import NGridEncoding, StoreEncoding, UnsupportedEncoding
from ogquery.layout import ArrayRole, chunk_layout, shard_layout

_BLOCK: dict[str, Any] = {
    "version": 3,
    "z": {"kind": "int16_fixed", "scale": 1024},
    "se": {"kind": "int8_residual", "residual_range": 1.0},
    "eaf": {"kind": "float32"},
}


def test_a_block_without_n_grid_declares_no_grid_and_writes_none() -> None:
    plan = StoreEncoding.from_manifest(dict(_BLOCK))
    assert plan.n_grid is None
    assert "n_grid" not in plan.to_manifest()


def test_the_declaration_round_trips_beside_a_residual_se() -> None:
    block = {**_BLOCK, "n_grid": {"kind": "uint32", "analysis_index": [1, 4, 9]}}
    plan = StoreEncoding.from_manifest(block)
    assert plan.n_grid == NGridEncoding(analysis_index=(1, 4, 9))
    assert plan.se.is_residual
    assert plan.to_manifest() == block
    # The one rebuild of the plan a completion makes keeps it.
    assert plan.with_eaf_reference(True).n_grid == plan.n_grid


@pytest.mark.parametrize(
    ("grid", "fault"),
    [
        ({"kind": "uint16", "analysis_index": [0]}, "not implemented"),
        ({"kind": "uint32", "analysis_index": []}, "names no Analysis"),
        ({"kind": "uint32", "analysis_index": [3, 1]}, "strictly ascending"),
        ({"kind": "uint32", "analysis_index": [1, 1]}, "strictly ascending"),
        ({"kind": "uint32", "analysis_index": [-1]}, "not an analysis_index"),
        ({"kind": "uint32", "analysis_index": [True]}, "not an analysis_index"),
        ({"kind": "uint32"}, "analysis_index"),
    ],
    ids=["kind", "empty", "descending", "repeated", "negative", "bool", "no-map"],
)
def test_a_declaration_a_reader_cannot_honour_is_refused(
    grid: dict[str, Any], fault: str
) -> None:
    with pytest.raises(UnsupportedEncoding, match=fault):
        StoreEncoding.from_manifest({**_BLOCK, "n_grid": grid})


def test_the_grid_is_chunked_and_sharded_as_a_dense_plane() -> None:
    """`[1000, 64]` inner chunks in `[100000, 1024]` shards, clipped to the array: every
    column is a flagged Analysis, so a 64-wide chunk is never an empty one (ADR 0117)."""
    role = ArrayRole.DENSE_SAMPLE_SIZE_GRID
    assert chunk_layout(role, (250_000, 900)) == (1000, 64)
    assert shard_layout(role, (250_000, 900)) == (100_000, 960)
    assert chunk_layout(role, (500, 3)) == (500, 3)
    assert shard_layout(role, (500, 3)) == (500, 3)
