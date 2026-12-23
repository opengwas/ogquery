"""`ogquery.handoff`: a value handed from a worker to its parent through a file
(opengwas/opengwasdb#599)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ogquery.handoff import HEAD_BYTES, hand, taken


def test_a_long_pickle_head_is_handed_through_the_file(tmp_path: Path) -> None:
    """An object array's values are pickled in the head, not as buffers: a head longer than
    `HEAD_BYTES` -- a slice of a variant table's names -- goes in the file with the
    buffers, so the pipe carries only where it lies, and the value taken is the one handed."""
    names = np.array([f"rs{i}" for i in range(HEAD_BYTES // 4)], dtype=object)
    value = {"rsid": names, "position": np.arange(len(names), dtype=np.int64)}
    handed = hand(value, str(tmp_path))
    assert handed.head == b"" and handed.head_span is not None
    back = taken(handed)
    assert back["rsid"].tolist() == names.tolist()
    assert np.array_equal(back["position"], value["position"])
    assert list(tmp_path.iterdir()) == []


def test_a_short_head_with_no_buffers_needs_no_file(tmp_path: Path) -> None:
    handed = hand({"count": 3, "names": np.array(["a", None], dtype=object)}, str(tmp_path))
    assert handed.path is None and handed.head
    assert taken(handed)["names"].tolist() == ["a", None]
