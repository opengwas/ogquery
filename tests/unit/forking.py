"""Whether this platform forks, for the tests that need it (opengwas/opengwasdb#599).

`banded.pooled` reads its bands on forked processes where `fork` is a start method, and in
this process elsewhere (Windows; macOS's default is `spawn`, but it still offers `fork`). A
test that asserts a fork, or asks for a forked pool itself, is skipped where there is none;
a test of what a read answers runs on every platform, as the in-process read answers alike.
"""

from __future__ import annotations

import multiprocessing

import pytest

#: Whether `fork` is a start method here.
FORK = "fork" in multiprocessing.get_all_start_methods()

#: Skips a test that needs a forked process where there is none.
needs_fork = pytest.mark.skipif(not FORK, reason="no `fork` start method on this platform")

#: The `workers` of a read in this process and of one on forked processes, as parameters.
WORKERS = [
    pytest.param(1, id="in-process"),
    pytest.param(2, id="forked", marks=needs_fork),
]
