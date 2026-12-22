"""A Reference's ALID -> `variant_index` map, held in arrays (opengwas/opengwasdb#599).

A projected walk's `Reference` maps every reference variant's ALID to its row. On
OGS-00011 that is 47 M keys: as a dict of str, 10 GB, a quarter of the walk's memory.
`VariantKeys` holds the keys' UTF-8 end to end, their offsets and their indices, about 2 GB,
and answers as the dict built from the same pairs: its order (each key where it first
came), its value (the last given for the key), and its absences.

A key is found by its `hash`, among the keys sorted by theirs, and then compared byte for
byte with the key stored: two keys that share a hash are never confused, and a key is never
found that is not held. A process salts `hash` (PYTHONHASHSEED), so the hash index is not
pickled: a copy rebuilds it in the process that reads it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

#: Keys looked up together (`lookup`): bounds its temporaries, about 100 bytes a key.
_WINDOW = 1 << 20


class VariantKeys(Mapping[str, int]):
    """The dict ``dict(zip(keys, values))``, held in arrays."""

    def __init__(self, keys: Any, values: Any) -> None:
        keys = np.asarray(keys, dtype=object)
        values = np.asarray(values, dtype=np.int64)
        if len(keys) != len(values):
            raise ValueError(f"{len(keys)} keys for {len(values)} values")
        hashes = np.fromiter((hash(k) for k in keys), dtype=np.int64, count=len(keys))
        # A repeated key keeps its first place and its last value, as a dict keeps them.
        first, last = _first_and_last(keys, hashes)
        kept = keys[first]
        self._data, self._offsets = _utf8(kept)
        self._values = values[last]
        self._hashes: np.ndarray | None = hashes[first]
        self._order: np.ndarray | None = None
        self._sorted: np.ndarray | None = None

    @classmethod
    def of_mapping(cls, mapping: Mapping[str, int]) -> VariantKeys:
        """A dict's pairs, in its order."""
        if isinstance(mapping, VariantKeys):
            return mapping
        keys = np.empty(len(mapping), dtype=object)
        keys[:] = list(mapping.keys())
        return cls(keys, np.fromiter(mapping.values(), dtype=np.int64, count=len(mapping)))

    # ── the index ────────────────────────────────────────────────────────────

    def _index(self) -> tuple[np.ndarray, np.ndarray]:
        """The keys' order by hash, and their hashes in it: built once, in this process."""
        if self._order is None or self._sorted is None:
            hashes = self._hashes
            if hashes is None:
                hashes = np.fromiter(
                    (hash(k) for k in self.keys_list()), dtype=np.int64, count=len(self)
                )
            order = np.argsort(hashes, kind="stable")
            self._order, self._sorted, self._hashes = order, hashes[order], None
        return self._order, self._sorted

    def __getstate__(self) -> dict[str, Any]:
        # The hashes are this process's: a reader in another rebuilds them (`_index`).
        return {"_data": self._data, "_offsets": self._offsets, "_values": self._values}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._hashes = self._order = self._sorted = None

    # ── reads ────────────────────────────────────────────────────────────────

    def lookup(self, keys: Any) -> np.ndarray:
        """Each of `keys`' value, -1 where it is not held: ``[d.get(k, -1) for k in keys]``."""
        keys = np.asarray(keys, dtype=object)
        out = np.full(len(keys), -1, dtype=np.int64)
        for lo in range(0, len(keys), _WINDOW):
            out[lo : lo + _WINDOW] = self._lookup(keys[lo : lo + _WINDOW])
        return out

    def _lookup(self, keys: np.ndarray) -> np.ndarray:
        order, sorted_hashes = self._index()
        out = np.full(len(keys), -1, dtype=np.int64)
        if len(keys) == 0 or len(order) == 0:
            return out
        hashes = np.fromiter((hash(k) for k in keys), dtype=np.int64, count=len(keys))
        # The needles searched in their own order: a search of sorted needles walks the
        # index once, where random ones miss the cache at each (ten times slower on 47 M).
        by_hash = np.argsort(hashes)
        lo = np.empty(len(keys), dtype=np.intp)
        lo[by_hash] = np.searchsorted(sorted_hashes, hashes[by_hash], side="left")
        last = len(sorted_hashes) - 1
        found = sorted_hashes[np.minimum(lo, last)] == hashes
        found &= lo <= last
        shared = found & (lo < last) & (sorted_hashes[np.minimum(lo + 1, last)] == hashes)
        one = np.flatnonzero(found & ~shared)
        if len(one):
            at = order[lo[one]]
            same = _same_bytes(self._data, self._offsets, at, keys[one])
            out[one[same]] = self._values[at[same]]
        for i in np.flatnonzero(shared).tolist():
            # Keys sharing a hash: compared one by one.
            hi = int(np.searchsorted(sorted_hashes, hashes[i], side="right"))
            for at in order[lo[i] : hi].tolist():
                if self._key(at) == keys[i]:
                    out[i] = self._values[at]
                    break
        return out

    def _key(self, at: int) -> str:
        return bytes(self._data[self._offsets[at] : self._offsets[at + 1]]).decode("utf-8")

    def byte_lengths(self) -> np.ndarray:
        """Each key's length in UTF-8 bytes, in order: its offsets' steps."""
        return np.diff(self._offsets)

    def keys_list(self) -> list[str]:
        """Every key, in order."""
        text = bytes(self._data)
        bounds = self._offsets.tolist()
        return [text[a:b].decode("utf-8") for a, b in zip(bounds[:-1], bounds[1:], strict=True)]

    def as_dict(self) -> dict[str, int]:
        """The dict itself: what `Reference.to_json` writes."""
        return dict(zip(self.keys_list(), self._values.tolist(), strict=True))

    def get(self, key: object, default: Any = None) -> Any:
        if not isinstance(key, str):
            return default
        found = int(self._lookup(np.array([key], dtype=object))[0])
        return default if found < 0 else found

    def __getitem__(self, key: str) -> int:
        found = self.get(key, -1)
        if found < 0:
            raise KeyError(key)
        return int(found)

    def __contains__(self, key: object) -> bool:
        return bool(self.get(key, -1) >= 0)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys_list())

    def __len__(self) -> int:
        return len(self._values)

    def items(self) -> Any:
        return self.as_dict().items()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, VariantKeys):
            return (
                np.array_equal(self._offsets, other._offsets)
                and np.array_equal(self._data, other._data)
                and np.array_equal(self._values, other._values)
            )
        if isinstance(other, Mapping):
            return self.as_dict() == dict(other)
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"VariantKeys({len(self):,} keys)"


def _first_and_last(keys: np.ndarray, hashes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each distinct key's first and last position, by first position: a dict's order and
    values for these pairs. Keys sharing a hash are told apart by comparing them."""
    n = len(keys)
    if n == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    order = np.argsort(hashes, kind="stable")
    sorted_hashes = hashes[order]
    starts = np.flatnonzero(np.r_[True, sorted_hashes[1:] != sorted_hashes[:-1]])
    if len(starts) == n:  # every hash distinct: every key distinct, none repeated
        every = np.arange(n, dtype=np.int64)
        return every, every
    firsts: list[int] = []
    lasts: list[int] = []
    ends = np.r_[starts[1:], n]
    single = starts[ends - starts == 1]
    firsts.extend(order[single].tolist())
    lasts.extend(order[single].tolist())
    for lo, hi in zip(
        starts[ends - starts > 1].tolist(), ends[ends - starts > 1].tolist(), strict=True
    ):
        seen: dict[str, list[int]] = {}
        for at in order[lo:hi].tolist():  # ascending: the sort is stable
            seen.setdefault(keys[at], []).append(at)
        for places in seen.values():
            firsts.append(places[0])
            lasts.append(places[-1])
    first = np.asarray(firsts, dtype=np.int64)
    last = np.asarray(lasts, dtype=np.int64)
    by_place = np.argsort(first, kind="stable")
    return first[by_place], last[by_place]


def utf8_lengths(keys: Any) -> np.ndarray:
    """Each key's length in UTF-8 bytes, the keys encoded together (`_utf8`)."""
    return np.diff(_utf8(np.asarray(keys, dtype=object))[1])


def _utf8(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The keys' UTF-8 end to end, and each key's offsets in it."""
    joined = "".join(keys.tolist())
    if joined.isascii():
        lengths = np.fromiter((len(k) for k in keys), dtype=np.int64, count=len(keys))
        data = np.frombuffer(joined.encode("ascii"), dtype=np.uint8).copy()
        offsets = np.zeros(len(keys) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        return data, offsets
    # Every key encoded together: each character's UTF-8 width from its code point, and
    # each key's byte offset the widths' sum up to its first character.
    data = np.frombuffer(joined.encode("utf-8"), dtype=np.uint8).copy()
    points = np.frombuffer(joined.encode("utf-32-le"), dtype=np.uint32)
    widths = 1 + (points >= 0x80).astype(np.int64) + (points >= 0x800) + (points >= 0x10000)
    byte_at = np.zeros(len(points) + 1, dtype=np.int64)
    np.cumsum(widths, out=byte_at[1:])
    chars = np.fromiter((len(k) for k in keys), dtype=np.int64, count=len(keys))
    char_at = np.zeros(len(keys) + 1, dtype=np.int64)
    np.cumsum(chars, out=char_at[1:])
    return data, byte_at[char_at]


def _same_bytes(
    data: np.ndarray, offsets: np.ndarray, at: np.ndarray, keys: np.ndarray
) -> np.ndarray:
    """Whether stored key `at[i]` is `keys[i]`, byte for byte."""
    asked, asked_offsets = _utf8(keys)
    asked_lengths = np.diff(asked_offsets)
    held_lengths = offsets[at + 1] - offsets[at]
    same: np.ndarray = asked_lengths == held_lengths
    rows = np.flatnonzero(same & (asked_lengths > 0))
    if len(rows) == 0:
        return same
    lengths = asked_lengths[rows]
    total = int(lengths.sum())
    within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    held = data[np.repeat(offsets[at[rows]], lengths) + within]
    wanted = asked[np.repeat(asked_offsets[rows], lengths) + within]
    starts = np.cumsum(lengths) - lengths
    equal = np.logical_and.reduceat(held == wanted, starts)
    same[rows] = equal
    return same
