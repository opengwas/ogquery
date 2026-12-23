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
value is taken leaves its file in the directory, which its caller removes.

Its callers hand only from forked workers, so where nothing forks (Windows) nothing is
handed; the module still works there. Windows has no `os.pwrite`, so a buffer is written by
seek and write on the file's own descriptor; and it refuses to remove a file that is mapped,
so there a value is taken by reading its file into memory, a copy, and the file removed at
once."""

from __future__ import annotations

import mmap
import os
import pickle
import tempfile
from typing import Any, NamedTuple

#: Each buffer's offset in its file is a multiple of this: every dtype's alignment.
ALIGN = 64

#: Whether a file can be removed while it is mapped: Windows refuses.
_REMOVED_MAPPED = os.name != "nt"


#: A pickle head longer than this goes in the file with the buffers, not through the pipe:
#: an object array's values are in the head (a variant table's names, opengwas/opengwasdb#599).
HEAD_BYTES = 1 << 20


class Handed(NamedTuple):
    """A value handed (`hand`): its pickle's head, the file holding its buffers (None where
    it has none), and each buffer's offset and length there, in the head's order; where
    the head is longer than `HEAD_BYTES`, its offset and length in the file (`head_span`),
    and `head` empty."""

    head: bytes
    path: str | None
    spans: tuple[tuple[int, int], ...]
    head_span: tuple[int, int] | None = None


def hand(value: Any, directory: str) -> Handed:
    """`value`, its buffers -- and its head, where long -- written to a new file in
    `directory`."""
    buffers: list[pickle.PickleBuffer] = []
    head = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
    long = len(head) > HEAD_BYTES
    if not buffers and not long:
        return Handed(head, None, ())
    fd, path = tempfile.mkstemp(dir=directory, prefix="handed-")
    spans: list[tuple[int, int]] = []
    at = 0
    head_span = None
    try:
        for buffer in buffers:
            raw = buffer.raw()
            at = -(-at // ALIGN) * ALIGN
            _write_at(fd, raw, at)
            spans.append((at, raw.nbytes))
            at += raw.nbytes
        if long:
            _write_at(fd, memoryview(head), at)
            head_span = (at, len(head))
    finally:
        os.close(fd)
    return Handed(b"" if long else head, path, tuple(spans), head_span)


def taken(handed: Handed) -> Any:
    """The value `hand` was given, its arrays views of the file's pages, and the file
    removed."""
    if handed.path is None:
        return pickle.loads(handed.head)
    try:
        with open(handed.path, "rb") as file:
            size = os.fstat(file.fileno()).st_size
            pages: Any
            if _REMOVED_MAPPED and size:
                pages = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_COPY)
            else:
                pages = bytearray(size)
                file.readinto(pages)
    finally:
        os.unlink(handed.path)
    view = memoryview(pages)
    head: Any = handed.head
    if handed.head_span is not None:
        at, n = handed.head_span
        head = view[at : at + n]
    return pickle.loads(head, buffers=[view[a : a + n] for a, n in handed.spans])


def _write_at(fd: int, data: memoryview, offset: int) -> None:
    view = data.cast("B") if data.format != "B" or data.ndim != 1 else data
    pwrite = getattr(os, "pwrite", None)
    if pwrite is None:
        # Windows: the descriptor is this writer's own (`hand`), so its position is too.
        os.lseek(fd, offset, os.SEEK_SET)
    while view:
        done = os.write(fd, view) if pwrite is None else pwrite(fd, view, offset)
        view, offset = view[done:], offset + done
