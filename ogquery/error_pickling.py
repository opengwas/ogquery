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

import pickle
from typing import Any


def rebuilt(
    cls: type[BaseException],
    args: tuple[Any, ...],
    state: dict[str, Any],
    cause: BaseException | None = None,
) -> Any:
    """An error of `cls` with `args`, the attributes `state` and the `cause` it was raised
    from, its `__init__` not called."""
    error = cls.__new__(cls)
    BaseException.__init__(error, *args)
    error.__dict__.update(state)
    if cause is not None:
        error.__cause__ = cause
        # A pool sets the `__cause__` of an error it sends to its own traceback: kept here
        # too, for the reader of the pool's result to put back (`restored`).
        error.__dict__[_CAUSE] = cause
    return error


_CAUSE = "_pickled_cause"


def restored(error: BaseException) -> BaseException:
    """`error`, as a pool's result raises it, with the cause it was pickled with put back
    as its `__cause__` (`rebuilt`)."""
    cause = error.__dict__.pop(_CAUSE, None) if hasattr(error, "__dict__") else None
    if cause is not None:
        error.__cause__ = cause
    return error


def reduce_error(error: BaseException) -> tuple[Any, ...]:
    """`error`'s `__reduce__`: its class, `args`, attributes and cause (`rebuilt`). A cause
    that cannot be pickled is left behind; the error itself still crosses."""
    cause = error.__cause__
    state = {key: value for key, value in vars(error).items() if key != _CAUSE}
    if cause is not None:
        try:
            pickle.dumps(cause)
        except Exception:  # an unpicklable cause: the error crosses without it
            cause = None
    return rebuilt, (type(error), error.args, state, cause)
