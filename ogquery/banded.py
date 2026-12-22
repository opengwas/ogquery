"""Reads cut into bands of whole shards, the bands on forked workers (opengwas/ogquery#58).

A large read of a Store array -- a Dense grid's whole columns, a scatter of `n` cells over the
grid, a whole top-hit tier -- is CPU-bound: zarr decodes its chunks one at a time in one
process, as its pipeline keeps one worker (ADR 0056, `ogquery.arrays`). Cut into bands of
whole shards (whole chunks, unsharded), each band is independent, and `pooled` reads them on
`DEFAULT_WORKERS` forked processes. Each band's result is sent back and put in its place, so
what is read does not depend on the order the bands finish in, and is what one read gives.

The workers are forked, as a build's are (ADR 0056): each inherits the arrays opened in the
parent and reads through zarr's pipeline at its one worker, which holds no pool a fork could
break. A platform without `fork`, a daemonic process (a pool's own worker, which cannot have
children), one band, or `workers=1` reads the bands in order, in this process.
"""

from __future__ import annotations

import multiprocessing
import os
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

#: Processes a banded read runs on unless its caller says: parallel by default, and bounded,
#: as the host is shared (opengwas/opengwasdb#599 runs at most 16). 1 reads in this process.
DEFAULT_WORKERS = max(1, min(16, os.cpu_count() or 1))

#: Cells from which a scattered read is read by band (`dense_columns.read_n_cells`, a
#: Ragged sequence's `pair_positions`): below it, one read in this process. zarr's coordinate
#: read decodes and scatters each chunk's cells one chunk at a time, in one process (75 s for
#: a 110 M-row top-hit answer's `n` on OGS-00011, opengwas/opengwasdb#599).
BANDED_CELLS = 1 << 16

#: Elements from which `read_slice` reads a 1-D slice by band: a smaller one is one read.
BANDED_SLICE = 1 << 22

Band = tuple[int, int]

#: What a forked worker reads: set in the parent before the fork, inherited, never pickled.
_TASK: Callable[[Band], Any] | None = None


def row_unit(array: Any) -> int:
    """The rows one band holds: a shard's (a chunk's, unsharded), so a band reads each
    shard of an array once."""
    return int((getattr(array, "shards", None) or array.chunks)[0])


def bands_of(stop: int, step: int, start: int = 0) -> list[Band]:
    """`[start, stop)` cut at the multiples of `step`."""
    edges = [start, *range((start // step + 1) * step, stop, step), stop]
    return [(lo, hi) for lo, hi in zip(edges, edges[1:], strict=False) if hi > lo]


def forkable(workers: int, n_bands: int) -> bool:
    """Whether `pooled` reads `n_bands` bands on `workers` forked processes."""
    return (
        workers > 1
        and n_bands > 1
        and "fork" in multiprocessing.get_all_start_methods()
        and not multiprocessing.current_process().daemon
    )


def _run(band: Band) -> Any:
    assert _TASK is not None, "a band worker runs only under pooled"
    return _TASK(band)


def pooled(
    read: Callable[[Band], Any], bands: list[Band], workers: int
) -> Iterator[tuple[Band, Any]]:
    """Each band with what `read` returns for it, in band order: on `workers` forked
    processes where `forkable`, else in this process."""
    if not forkable(workers, len(bands)):
        for band in bands:
            yield band, read(band)
        return
    global _TASK
    _TASK = read
    try:
        with warnings.catch_warnings():
            # Python 3.12 warns of a fork from a threaded process; zarr resets its own event
            # loop in the child (`zarr.core.sync`), and the pipeline holds no pool at one
            # worker (ADR 0056), so the child reads nothing the parent's threads hold.
            warnings.simplefilter("ignore", DeprecationWarning)
            pool = multiprocessing.get_context("fork").Pool(min(workers, len(bands)))
        try:
            yield from zip(bands, pool.imap(_run, bands), strict=True)
        except BaseException:
            # A worker's error, or a caller that stopped early: the rest is not read.
            pool.terminate()
            raise
        else:
            # Every band read: the workers end on their own, where `terminate` waits on the
            # task queue's lock for each (seconds a pool, opengwas/opengwasdb#599).
            pool.close()
        finally:
            pool.join()
    finally:
        _TASK = None


def read_slice(array: Any, start: int, stop: int, *, workers: int | None = None) -> np.ndarray:
    """``array[start:stop]`` of a 1-D array: one read below `BANDED_SLICE` elements, else by
    band of whole shards on `workers` processes (`DEFAULT_WORKERS`), joined in order."""
    start, stop = int(start), int(stop)
    if stop - start < BANDED_SLICE:
        return np.asarray(array[start:stop])
    bands = bands_of(stop, row_unit(array), start)

    def read(band: Band) -> np.ndarray:
        return np.asarray(array[band[0] : band[1]])

    count = DEFAULT_WORKERS if workers is None else workers
    parts = [part for _, part in pooled(read, bands, count)]
    return np.concatenate(parts) if parts else np.asarray(array[start:stop])
