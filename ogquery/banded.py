"""Reads cut into bands of whole shards, the bands on forked workers (opengwas/ogquery#58).

A large read of a Store array -- a Dense grid's whole columns, a scatter of `n` cells over the
grid, a whole top-hit tier -- is CPU-bound: zarr decodes its chunks one at a time in one
process, as its pipeline keeps one worker (ADR 0056, `ogquery.arrays`). Cut into bands of
whole shards (whole chunks, unsharded), each band is independent, and `pooled` reads them on
`DEFAULT_WORKERS` forked processes. Each band's result is sent back and put in its place, so
what is read does not depend on the order the bands finish in, and is what one read gives.

The workers are forked, as a build's are (ADR 0056): each inherits the arrays opened in the
parent and reads through zarr's pipeline at its one worker, which holds no pool a fork could
break. Each pool's workers are handed their read as they start (the pool's initializer), so
two reads at once -- of two releases, on two threads -- never read with each other's. A
platform without `fork`, a daemonic process (a pool's own worker, which cannot have
children), one band, or one worker reads the bands in order, in this process.

**The worker budget.** A read's `workers` is its own where it names one; else the budget a
caller set for what it asks (`budget`: a walk's `workers`, opengwas/opengwasdb#599), which
bounds every banded read under it -- whole Analyses, a whole top-hit tier, a wide scatter of
`n` cells, the Overflow's pair placement; else `DEFAULT_WORKERS`. A budget is a positive int
(`checked_workers`), 1 reading in this process.
"""

from __future__ import annotations

import gc
import logging
import multiprocessing
import operator
import os
import signal
import sys
import threading
import warnings
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from typing import Any

import numpy as np

from ogquery.error_pickling import restored
from ogquery.opening import DAMAGE, UnreadableRelease, damaged, failed_path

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

log = logging.getLogger(__name__)

#: How long a band worker's exit may take, from its first exit hook on, before the kernel
#: ends it (`_bounded_exit`). A worker exits in well under a second; one past this waits on
#: something that will never come.
EXIT_GRACE_SECONDS = 60.0

#: What this forked worker reads: set in each worker as it starts (`_install`), by its own
#: pool, never in the parent, whose reads at once would otherwise take each other's.
_TASK: Callable[[Band], Any] | None = None

#: The workers a caller allows what it asks (`budget`), None where it set none.
_BUDGET: ContextVar[int | None] = ContextVar("ogquery_banded_budget", default=None)


def checked_workers(workers: Any) -> int:
    """`workers` as a count of processes: a positive int, 1 reading in this process. Anything
    else -- 0, a negative, a float, a bool -- is refused, never rounded or defaulted."""
    refused = ValueError(
        f"workers must be a positive int (1 reads in this process), not {workers!r}"
    )
    if isinstance(workers, bool):
        raise refused
    try:
        count = operator.index(workers)
    except TypeError:
        raise refused from None
    if count < 1:
        raise refused
    return count


def worker_count(workers: int | None = None) -> int:
    """The processes a banded read runs on: `workers` where given, else the budget its caller
    set (`budget`), else `DEFAULT_WORKERS`."""
    if workers is not None:
        return checked_workers(workers)
    budgeted = _BUDGET.get()
    return DEFAULT_WORKERS if budgeted is None else budgeted


@contextmanager
def budget(workers: int | None) -> Iterator[None]:
    """Every banded read in the block that names no `workers` of its own runs on at most
    `workers` processes (`worker_count`); None sets no budget. Scoped to this thread's
    context: a read on another thread is not bounded by it."""
    if workers is None:
        yield
        return
    token = _BUDGET.set(checked_workers(workers))
    try:
        yield
    finally:
        _BUDGET.reset(token)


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


def _install(read: Callable[[Band], Any]) -> None:
    """A forked worker's initializer: the read its pool was made for. The read is inherited
    through the fork with the worker's arguments, never pickled."""
    global _TASK
    _TASK = read
    _forget_the_parents_pools()
    _arm_bounded_exit()
    # Out of every collection: what the parent made before the fork. A collection that
    # walked it would write to each object's header, copying every page of the parent's
    # heap -- tens of gigabytes a worker under a splice proof -- into the worker.
    gc.freeze()


def _forget_the_parents_pools() -> None:
    """In a band worker: the parent's process pools, no longer woken as it exits.

    As any Python process ends, `concurrent.futures.process` wakes every ProcessPoolExecutor
    it registered, each wakeup under a lock of its own. A forked worker inherits that table,
    and a worker forked while another thread of its parent was inside one of those pools'
    ``submit`` or ``shutdown`` has a copy of that lock no thread will release: its exit
    waits on it for good (opengwas/opengwasdb, 28 Dec 2026: a splice stood still 1 h 56 min
    on one band worker), or, since `_bounded_exit`, for `EXIT_GRACE_SECONDS` each read. The
    standard library empties the thread pools' table in each child; the process pools' it
    leaves, in 3.12. The pools in it are the parent's, their manager threads in the parent,
    so the worker had nothing to wake. Emptied here, as the worker starts, rather than at
    every fork of the process: ogquery owns only its band workers. A Python without the
    table has none to empty."""
    process = sys.modules.get("concurrent.futures.process")
    table = getattr(process, "_threads_wakeups", None)
    if table is not None:
        table.clear()


def _arm_bounded_exit() -> None:
    """Register `_bounded_exit` as this worker's first exit hook, if it can be: after every
    hook the parent's imports made, so it runs first, as the threading module calls them
    newest first, before it joins the worker's threads. A worker forked after its parent's
    main thread finished -- a script that hands its read to a thread and ends -- inherits a
    threading module that refuses new hooks (RuntimeError), and a Python without the
    private hook has none to register: the worker then reads, and exits, without the timer,
    as it did before there was one."""
    register = getattr(threading, "_register_atexit", None)
    if register is None:
        return
    try:
        register(_bounded_exit)
    except RuntimeError:
        pass


def _bounded_exit() -> None:
    """A band worker's first exit hook: SIGALRM, at its default action, `EXIT_GRACE_SECONDS`
    from now, so an exit that hangs ends rather than holding `pooled`'s join for good
    (opengwas/opengwasdb, 28 Dec 2026: a splice stood still 1 h 56 min on one worker, whose
    exit waited on a copy of a lock another thread of its parent held as it forked; a stderr
    write begun between multiprocessing's flush and the fork holds the stream's lock the same
    way).

    It runs once the worker has left its loop: every band it was given returned, nothing
    left to run, no task and no queue lock held. What the timer ends is the interpreter's
    exit -- its exit hooks, the flush of stdio -- which no process reads, unless a read left
    a thread of its own at work, which `pooled` forbids. The worker ends
    itself: no process signals a pid that could have been reaped and reused, and no thread
    of the parent has to start or watch."""
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, EXIT_GRACE_SECONDS)


def _name_hung_exits(workers: list[Any]) -> None:
    """A warning for each of a joined pool's `workers` its exit timer ended."""
    for worker in workers:
        if worker.exitcode == -signal.SIGALRM:
            log.warning(
                "band worker %d returned all its bands but did not exit within %.0f s: its "
                "exit timer ended it, and any thread its read left running. A forked "
                "child's exit waiting on a lock its parent held as it forked is the known "
                "cause",
                worker.pid, EXIT_GRACE_SECONDS)


def _run(band: Band) -> Any:
    """`band` read by this worker's read. Damage to the release (`opening.damaged`) is
    classified here, where its traceback is: a pool sends its parent the error alone, which
    could no longer be told from a bug. It is sent as `UnreadableRelease`, naming the chunk
    and keeping the error it was as its cause, as a read in the parent raises it."""
    assert _TASK is not None, "a band worker runs only under pooled"
    try:
        return _TASK(band)
    except DAMAGE as error:
        if not damaged(error):
            raise
        path = failed_path(error) or f"rows {band[0]}-{band[1]} of the release"
        raise UnreadableRelease(path, error) from error


class WorkerLost(RuntimeError):
    """A pool's worker exited while a banded read was under way: killed by a signal, or by
    the kernel when memory ran out. The pool would start another and wait for ever for the
    band the lost one held; the read fails instead, naming the band it was waiting for."""


#: Seconds between checks, while a band is awaited, that every worker is still there.
WORKER_CHECK = 0.2


def _awaited(band: Band, result: Any, workers: list[Any]) -> Any:
    """`result`'s value, checking while it waits that none of `workers` (the pool's own,
    as it started them) has exited: one that has fails the read (`WorkerLost`)."""
    while not result.ready():
        result.wait(WORKER_CHECK)
        lost = [w for w in workers if not w.is_alive()]
        if lost and not result.ready():
            codes = ", ".join(str(w.exitcode) for w in lost)
            raise WorkerLost(
                f"a worker exited (exit code {codes}: a signal, or out of memory) while rows "
                f"{band[0]}-{band[1]} were awaited; the read is abandoned"
            )
    return result.get()


#: Seconds a killed worker is given to be reaped (`_abandon`).
REAP_WAIT = 5.0


def _abandon(pool: Any, workers: list[Any]) -> None:
    """End `pool` after one of `workers` was lost, taking none of its queues' locks: a
    worker killed while it sent a band holds the result queue's for ever, and
    `Pool.terminate` puts to that queue. The pool's threads are told to stop, so that none
    starts a worker in place of those killed; every worker is killed by its process id and
    reaped; and the pool's own cleanup, which would take that lock, is cancelled. Its
    threads, blocked on the queues, end with the process (they are daemons)."""
    from multiprocessing.pool import TERMINATE

    pool._state = TERMINATE
    pool._worker_handler._state = TERMINATE
    pool._task_handler._state = TERMINATE
    pool._result_handler._state = TERMINATE
    pool._terminate.cancel()
    for worker in workers:
        if worker.is_alive() and worker.pid is not None:
            try:
                os.kill(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for worker in workers:
        worker.join(REAP_WAIT)
    # The worker handler may have started one in place of a lost worker before it stopped.
    for worker in list(pool._pool):
        if worker not in workers:
            worker.kill()
            worker.join(REAP_WAIT)


def _stop(pool: Any, workers: list[Any]) -> None:
    """End `pool` before every band is read. `Pool.terminate` can kill a worker as it sends a
    band, and the dead worker then holds the result queue's lock for ever, on which the pool's
    own cleanup waits. The workers are killed here with that lock held, so none is sending; the
    pool's threads then find it free, and end. A lock not had within `REAP_WAIT` seconds is
    given up on, and the pool abandoned as one that lost a worker is (`_abandon`)."""
    sending = pool._outqueue._wlock
    held = sending.acquire(timeout=REAP_WAIT)
    try:
        _abandon(pool, workers)
    finally:
        if held:
            sending.release()
    if held:
        for thread in (pool._worker_handler, pool._task_handler, pool._result_handler):
            thread.join(REAP_WAIT)


#: Bands a pool's workers may hold read and not yet taken, per worker (`window`).
WINDOW_PER_WORKER = 2


def window(workers: int) -> int:
    """The bands `pooled` keeps submitted and not yet taken on `workers` processes: enough
    to keep each busy while the caller takes one, few enough that a caller slower than the
    workers -- writing a spilled hold to disk -- never queues more."""
    return WINDOW_PER_WORKER * workers


def pooled(
    read: Callable[[Band], Any],
    bands: list[Band],
    workers: int | None = None,
    *,
    waiting: int | None = None,
) -> Iterator[tuple[Band, Any]]:
    """Each band with what `read` returns for it, in band order: on `worker_count(workers)`
    forked processes where `forkable`, else in this process. Forked, at most `waiting`
    bands -- `window` of the workers unless given -- are submitted and not yet taken: a band
    is submitted as one is taken, so a slow caller holds a bounded number of bands, never
    every band read ahead.

    `read` must not return while a thread it started is still at work, writing above all:
    once a worker has read all its bands it exits, and an exit not done within
    `EXIT_GRACE_SECONDS` is ended, with whatever such a thread was doing."""
    count = worker_count(workers)
    if not forkable(count, len(bands)):
        for band in bands:
            yield band, read(band)
        return
    with warnings.catch_warnings():
        # Python 3.12 warns of a fork from a threaded process; zarr resets its own event
        # loop in the child (`zarr.core.sync`), and the pipeline holds no pool at one
        # worker (ADR 0056), so the child reads nothing the parent's threads hold.
        warnings.simplefilter("ignore", DeprecationWarning)
        processes = min(count, len(bands))
        pool = multiprocessing.get_context("fork").Pool(
            processes, initializer=_install, initargs=(read,)
        )
    # The workers as the pool started them: one that exits is lost, never replaced.
    started = list(pool._pool)  # type: ignore[attr-defined]
    try:
        queued = iter(bands)
        pending: deque[tuple[Band, Any]] = deque(
            (band, pool.apply_async(_run, (band,)))
            for band in islice(queued, window(processes) if waiting is None else max(1, waiting))
        )
        while pending:
            band, result = pending.popleft()
            try:
                found = _awaited(band, result, started)
            except BaseException as error:
                raise restored(error) from error.__cause__
            following = next(queued, None)
            if following is not None:
                pending.append((following, pool.apply_async(_run, (following,))))
            yield band, found
            found = None
    except WorkerLost:
        # A lost worker may have died holding the result queue's lock, on which
        # `terminate` would wait for ever: the pool is dismantled without it.
        _abandon(pool, started)
        raise
    except BaseException:
        # A worker's error, or a caller that stopped early: the rest is not read.
        _stop(pool, started)
        raise
    else:
        # Every band read: the workers end on their own, where `terminate` waits on the
        # task queue's lock for each (seconds a pool, opengwas/opengwasdb#599).
        pool.close()
        pool.join()
        _name_hung_exits(started)


def read_slice(array: Any, start: int, stop: int, *, workers: int | None = None) -> np.ndarray:
    """``array[start:stop]`` of a 1-D array: one read below `BANDED_SLICE` elements, else by
    band of whole shards on `worker_count(workers)` processes, joined in order."""
    start, stop = int(start), int(stop)
    if stop - start < BANDED_SLICE:
        return np.asarray(array[start:stop])
    bands = bands_of(stop, row_unit(array), start)

    def read(band: Band) -> np.ndarray:
        return np.asarray(array[band[0] : band[1]])

    parts = [part for _, part in pooled(read, bands, workers)]
    return np.concatenate(parts) if parts else np.asarray(array[start:stop])
