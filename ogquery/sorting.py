"""Orders of rows by two integer keys, as `np.lexsort` gives them, faster (opengwasdb#599).

`np.lexsort` sorts once per key, with a merge sort that does not use the runs a joined
answer is made of: a whole top-hit tier's 110 M rows took 23 s to put in genomic order. One
stable sort of the two keys packed into one int64 gives the same permutation -- the packing
keeps their order, and stability keeps ties in theirs -- and its timsort merges the sorted
runs a Dense part and an Overflow part bring, in 3 s.
"""

from __future__ import annotations

import numpy as np

_INT64_MAX = (1 << 63) - 1


def lexical_order(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """The stable order of rows by `primary`, then `secondary`: what
    ``np.lexsort((secondary, primary))`` returns, the same array. Keys too wide to pack in
    one int64 are ordered by `np.lexsort` itself."""
    first = np.asarray(primary)
    second = np.asarray(secondary)
    if len(first) == 0:
        return np.lexsort((second, first))
    low1, high1 = int(first.min()), int(first.max())
    low2, high2 = int(second.min()), int(second.max())
    span = high2 - low2 + 1
    if (high1 - low1 + 1) * span - 1 > _INT64_MAX:
        return np.lexsort((second, first))
    key = (first.astype(np.int64) - low1) * span + (second.astype(np.int64) - low2)
    if bool(np.all(key[1:] >= key[:-1])):
        return np.arange(len(key), dtype=np.intp)
    return np.argsort(key, kind="stable")
