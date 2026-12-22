"""A banded read holds a bounded window of bands, however slowly it is consumed
(opengwas/opengwasdb#599 round 5).

`pooled` once handed every band to `Pool.imap`, whose workers read on and queue their results
while the caller is busy -- writing a spilled hold to disk, say. The splice's Increment then
queued up to 138 GB of decoded bands. A band is now submitted only as one is taken: at most
`banded.window(workers)` are read and not yet taken.
"""

from __future__ import annotations

import multiprocessing
import time
from typing import Any

import numpy as np
from forking import needs_fork

from ogquery import banded


@needs_fork
def test_a_paused_consumer_holds_at_most_the_window() -> None:
    read_so_far: Any = multiprocessing.get_context("fork").Value("i", 0)

    def read(band: tuple[int, int]) -> np.ndarray:
        with read_so_far.get_lock():
            read_so_far.value += 1
        return np.full(4, band[0])

    bands = [(i, i + 1) for i in range(30)]
    walk = banded.pooled(read, bands, 2)
    first = next(walk)
    settled, seen = time.monotonic(), -1
    while time.monotonic() - settled < 1.0:  # the workers read all they are given
        if read_so_far.value != seen:
            seen, settled = read_so_far.value, time.monotonic()
        time.sleep(0.05)
    assert read_so_far.value <= 1 + banded.window(2), read_so_far.value
    rest = list(walk)
    assert [band for band, _ in [first, *rest]] == bands
    assert all(np.array_equal(values, np.full(4, band[0])) for band, values in [first, *rest])
