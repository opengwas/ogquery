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
import pytest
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


@needs_fork
def test_a_worker_lost_mid_read_fails_the_read() -> None:
    """A worker killed while it reads -- the kernel's OOM killer, a signal -- fails the read
    within a bound, naming a band, where the pool would otherwise replace the worker and the
    read wait forever for the band it lost. The pool is retired."""
    import os
    import signal
    import threading

    def read(band: tuple[int, int]) -> np.ndarray:
        if band[0] == 3:
            os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(0.05)
        return np.full(4, band[0])

    raised: list[BaseException] = []

    def walk() -> None:
        try:
            list(banded.pooled(read, [(i, i + 1) for i in range(12)], 2))
        except BaseException as error:  # the assertion below names it
            raised.append(error)

    thread = threading.Thread(target=walk, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the read waits for a band a lost worker held"
    assert time.monotonic() - started < 30
    assert len(raised) == 1 and isinstance(raised[0], banded.WorkerLost), raised
    assert "rows" in str(raised[0]) and "exited" in str(raised[0])
    assert not [p for p in multiprocessing.active_children() if p.is_alive()]


@needs_fork
def test_a_worker_killed_holding_the_result_lock_fails_the_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker killed as it sends its band -- the result queue's lock taken, never let go
    -- fails the read within a bound: the cleanup kills the other workers and never waits
    on that lock, as `Pool.terminate` would, for ever."""
    import multiprocessing.pool
    import os
    import signal
    import threading

    held: dict[str, Any] = {}
    real = multiprocessing.pool.worker

    def worker(inqueue: Any, outqueue: Any, *args: Any, **kwargs: Any) -> Any:
        held["outqueue"] = outqueue
        return real(inqueue, outqueue, *args, **kwargs)

    monkeypatch.setattr(multiprocessing.pool, "worker", worker)

    def read(band: tuple[int, int]) -> np.ndarray:
        if band[0] == 3:
            held["outqueue"]._wlock.acquire()
            os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(0.05)
        return np.full(4, band[0])

    raised: list[BaseException] = []

    def walk() -> None:
        try:
            list(banded.pooled(read, [(i, i + 1) for i in range(12)], 2))
        except BaseException as error:  # the assertion below names it
            raised.append(error)

    thread = threading.Thread(target=walk, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the cleanup waits on the lock the lost worker held"
    assert len(raised) == 1 and isinstance(raised[0], banded.WorkerLost), raised
    assert not [p for p in multiprocessing.active_children() if p.is_alive()]


@needs_fork
def test_a_read_stopped_as_a_worker_sends_its_band_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """A band's error ends the read though another worker is sending its own band, holding the
    result queue's lock. `Pool.terminate` killed a worker that began to send after the pool had
    put its sentinel, and the pool's task thread then waited for ever on a lock no process held
    (a CI job, opengwas/opengwasdb#599). That order is the one this read takes: the other
    worker sends once the sentinel is in, and the task thread comes to the lock last."""
    import multiprocessing.pool
    import os
    import threading

    parent = os.getpid()
    stopping = multiprocessing.get_context("fork").Event()
    set_up = multiprocessing.pool.Pool._setup_queues  # type: ignore[attr-defined]

    def ordered(pool: Any) -> None:
        set_up(pool)
        queue = pool._outqueue
        put, send = queue.put, queue._writer.send_bytes

        def putting(item: Any) -> None:
            on_task_thread = "_handle_tasks" in threading.current_thread().name
            if on_task_thread:
                time.sleep(1.0)
            put(item)
            if os.getpid() == parent and not on_task_thread:
                stopping.set()
                time.sleep(0.3)

        def sending(data: Any) -> None:  # called with the queue's lock held
            if stopping.is_set():
                time.sleep(2.0)
            send(data)

        queue.put, queue._writer.send_bytes = putting, sending

    monkeypatch.setattr(multiprocessing.pool.Pool, "_setup_queues", ordered)

    def read(band: tuple[int, int]) -> np.ndarray:
        if band[0] == 0:
            raise ValueError("this band fails")
        stopping.wait(20)
        return np.zeros(4)

    raised: list[BaseException] = []

    def walk() -> None:
        try:
            list(banded.pooled(read, [(i, i + 1) for i in range(12)], 2))
        except BaseException as error:  # the assertion below names it
            raised.append(error)

    before = set(threading.enumerate())  # another test's lost pool leaves its threads
    thread = threading.Thread(target=walk, daemon=True)
    thread.start()
    thread.join(15)
    assert not thread.is_alive(), "the cleanup waits on the lock a killed worker held"
    assert len(raised) == 1 and isinstance(raised[0], ValueError), raised
    assert not [p for p in multiprocessing.active_children() if p.is_alive()]
    assert not set(threading.enumerate()) - before, "the pool's threads end with it"


def _read_by_workers_that_never_exit(done: Any, warned: Any) -> None:
    """In a child: a banded read whose workers, done, never exit -- their exit joins a thread
    that never ends, as it would wait on a lock's copy held as they forked. ``done``: the
    workers that answered where every band came back; ``warned``: the workers named."""
    import logging
    import os
    import threading

    banded.EXIT_GRACE_SECONDS = 1.0

    class Counted(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if "did not exit" in record.getMessage():
                warned.value += 1

    logging.getLogger(banded.__name__).addHandler(Counted(logging.WARNING))

    def read(band: tuple[int, int]) -> tuple[int, int]:
        threading.Thread(target=threading.Event().wait).start()
        return band[0], os.getpid()

    got = list(banded.pooled(read, [(i, i + 1) for i in range(8)], 2))
    if [start for _, (start, _) in got] == list(range(8)):
        done.value = len({pid for _, (_, pid) in got})


@needs_fork
def test_a_worker_whose_exit_hangs_is_ended_and_named() -> None:
    """A band worker that returned every band but never exited held `pooled`'s join for good
    (opengwas/opengwasdb, 28 Dec 2026: a splice stood still 1 h 56 min). Each worker now ends
    its own exit `EXIT_GRACE_SECONDS` after it begins, and the read names it."""
    import contextlib
    import os
    import signal
    from pathlib import Path

    fork = multiprocessing.get_context("fork")
    done, warned = fork.Value("i", -1), fork.Value("i", 0)
    child = fork.Process(target=_read_by_workers_that_never_exit, args=(done, warned))
    child.start()
    child.join(30)
    if child.is_alive():  # the read's workers outlive it: each, then the child, ended
        for task in Path(f"/proc/{child.pid}/task").glob("*"):
            with contextlib.suppress(OSError):
                for pid in (task / "children").read_text(encoding="ascii").split():
                    os.kill(int(pid), signal.SIGKILL)
        child.kill()
        child.join()
    assert child.exitcode == 0, f"the read's join hung or failed ({child.exitcode})"
    assert done.value >= 1, "fixture: every band back, from at least one worker"
    assert warned.value == done.value, (done.value, warned.value)


#: A read begun on a thread that waits for the main thread to finish first: a script that
#: hands its read to a thread and ends. Its workers inherit a threading module that refuses
#: every new exit hook.
_READ_AFTER_THE_MAIN_THREAD = """
import threading
from ogquery.banded import bands_of, pooled

def read():
    threading.main_thread().join()
    print([value for _, value in pooled(lambda band: band[0], bands_of(4, 1), 2)], flush=True)

threading.Thread(target=read).start()
"""


@needs_fork
@pytest.mark.parametrize("why", ["main_thread_finished", "no_private_hook", "no_wakeup_table"])
def test_a_worker_that_cannot_bound_its_exit_reads_without_the_timer(
    why: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A band worker that cannot register its exit timer -- forked after its parent's main
    thread finished, which leaves `threading` refusing hooks, or on a Python without the
    private hook -- failed in its initializer, and the read raised `WorkerLost` "out of
    memory" where it had answered (review of 64bfd67). It reads, and exits, without the
    timer, as it did before there was one; and without the process pools' exit table,
    with nothing to empty."""
    import concurrent.futures.process
    import subprocess
    import sys
    import threading
    from pathlib import Path

    if why == "main_thread_finished":
        root = Path(banded.__file__).parents[1]
        run = subprocess.run(
            [sys.executable, "-c", _READ_AFTER_THE_MAIN_THREAD],
            cwd=root, capture_output=True, text=True, timeout=120, check=False,
        )
        assert (run.returncode, run.stdout) == (0, "[0, 1, 2, 3]\n"), run.stderr[-2000:]
        return
    if why == "no_private_hook":
        monkeypatch.delattr(threading, "_register_atexit")
    else:
        monkeypatch.delattr(concurrent.futures.process, "_threads_wakeups")
    got = [value for _, value in banded.pooled(lambda band: band[0], banded.bands_of(4, 1), 2)]
    assert got == [0, 1, 2, 3]


def _read_beside_a_held_wakeup_lock(done: Any, warned: Any) -> None:
    """In a child: a banded read forked while a lock of one of this process's process pools
    is held, as by another thread inside its ``submit``. ``done``: 1 where every band came
    back; ``warned``: the workers whose exit timer ended them."""
    import concurrent.futures.process as process
    import logging

    banded.EXIT_GRACE_SECONDS = 2.0

    class Counted(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if "did not exit" in record.getMessage():
                warned.value += 1

    logging.getLogger(banded.__name__).addHandler(Counted(logging.WARNING))
    fork = multiprocessing.get_context("fork")
    with process.ProcessPoolExecutor(1, mp_context=fork) as executor:
        assert executor.submit(int).result() == 0
        (wakeup,) = process._threads_wakeups.values()
        with wakeup._lock:
            got = [v for _, v in banded.pooled(lambda band: band[0], banded.bands_of(4, 1), 2)]
    done.value = int(got == [0, 1, 2, 3])


@needs_fork
def test_a_worker_forked_beside_a_held_pool_lock_exits_at_once() -> None:
    """A band worker inherits the table of process pools its parent wakes at exit, and a
    copy of a wakeup's lock another thread of the parent held as it forked: its exit waited
    on it for good, then, with its exit timer, `EXIT_GRACE_SECONDS` every read (review of
    64bfd67). The worker empties the table as it starts, and exits at once."""
    import concurrent.futures.process as process

    probe = process._ThreadWakeup()
    has_lock = hasattr(probe, "_lock")
    probe.close()
    if not has_lock:
        pytest.skip("this Python's process pools wake their manager under no lock")
    fork = multiprocessing.get_context("fork")
    done, warned = fork.Value("i", -1), fork.Value("i", 0)
    child = fork.Process(target=_read_beside_a_held_wakeup_lock, args=(done, warned))
    child.start()
    child.join(60)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 0, f"the read failed or hung ({child.exitcode})"
    assert done.value == 1, "fixture: every band back"
    assert warned.value == 0, f"{warned.value} workers waited out their exit timer"
