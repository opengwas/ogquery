"""Domain errors that cross a process pool intact (opengwas/opengwasdb#599).

An exception pickles as its class and its `args`, and unpickles by calling the class with
them. An error whose `__init__` takes the facts it is about -- an Analysis id, the cells
it refuses -- and builds its message from them cannot be rebuilt from its message: a pool's
worker raising one leaves its parent unable to read it (the pool's result thread dies, and
the parent waits) or reading an error whose message was made from its message.

`reduce_error` is such an error's `__reduce__`: it is rebuilt without calling its
`__init__`, with the `args` and the attributes it had.
"""

from __future__ import annotations

from typing import Any


def rebuilt(cls: type[BaseException], args: tuple[Any, ...], state: dict[str, Any]) -> Any:
    """An error of `cls` with `args` and the attributes `state`, its `__init__` not called."""
    error = cls.__new__(cls)
    BaseException.__init__(error, *args)
    error.__dict__.update(state)
    return error


def reduce_error(error: BaseException) -> tuple[Any, ...]:
    """`error`'s `__reduce__`: its class, `args` and attributes (`rebuilt`)."""
    return rebuilt, (type(error), error.args, dict(vars(error)))
