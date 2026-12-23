"""A value handed from a forked worker to its parent through a file, not a pipe
(opengwas/opengwasdb#599).

A pool sends a worker's result back through a pipe, which the parent reads in pages of
64 KiB: a 12 M-row answer is 0.3 GB, and a parent taking a whole Analysis answered on each
of 16 workers spends its time copying pipe pages. Handed (`hand`), the value is pickled with
its arrays' buffers out of band (pickle protocol 5) and the buffers written to a file of
their own; the pipe carries the pickle's head and where each buffer lies. Taken (`taken`),
the file is mapped and removed, and each array is a view of its pages: nothing is copied,
and the value is what was pickled, byte for byte.

The mapping is private (copy on write): an array taken is writable, and a write changes
this process's copy alone. The file is removed as it is taken; a worker lost before its
value is taken leaves its file in the directory, which its caller removes."""

from __future__ import annotations

import mmap
import os
import pickle
import tempfile
from typing import Any, NamedTuple

#: Each buffer's offset in its file is a multiple of this: every dtype's alignment.
ALIGN = 64


class Handed(NamedTuple):
    """A value handed (`hand`): its pickle's head, the file holding its buffers (None where
    it has none), and each buffer's offset and length there, in the head's order."""

    head: bytes
    path: str | None
    spans: tuple[tuple[int, int], ...]


def hand(value: Any, directory: str) -> Handed:
    """`value`, its buffers written to a new file in `directory`."""
    buffers: list[pickle.PickleBuffer] = []
    head = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
    if not buffers:
        return Handed(head, None, ())
    fd, path = tempfile.mkstemp(dir=directory, prefix="handed-")
    spans: list[tuple[int, int]] = []
    at = 0
    try:
        for buffer in buffers:
            raw = buffer.raw()
            at = -(-at // ALIGN) * ALIGN
            _write_at(fd, raw, at)
            spans.append((at, raw.nbytes))
            at += raw.nbytes
    finally:
        os.close(fd)
    return Handed(head, path, tuple(spans))


def taken(handed: Handed) -> Any:
    """The value `hand` was given, its arrays views of the file's pages, and the file
    removed."""
    if handed.path is None:
        return pickle.loads(handed.head)
    try:
        with open(handed.path, "rb") as file:
            size = os.fstat(file.fileno()).st_size
            pages: Any = (
                mmap.mmap(file.fileno(), size, access=mmap.ACCESS_COPY) if size else bytearray()
            )
    finally:
        os.unlink(handed.path)
    view = memoryview(pages)
    return pickle.loads(handed.head, buffers=[view[a : a + n] for a, n in handed.spans])


def _write_at(fd: int, data: memoryview, offset: int) -> None:
    view = data.cast("B") if data.format != "B" or data.ndim != 1 else data
    while view:
        done = os.pwrite(fd, view, offset)
        view, offset = view[done:], offset + done
