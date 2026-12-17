"""The one spy on what a test's reads take from a local Zarr store (opengwasdb#244, #584;
opengwas/ogquery#66).

`store_reads(monkeypatch, keep)` records each key `keep` accepts that zarr's `LocalStore`
reads from then on, as its path (the store's root and the key, `/`-separated), under every
read path zarr has: single and ranged, synchronous and asynchronous, and partial reads. With
`probes`, each `exists` probe is recorded too. A test passes its own filter: chunk keys of an
array, or metadata keys.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import pytest
import zarr

#: Store keys that hold Zarr metadata rather than chunk bytes, v2 and v3.
METADATA_KEYS = (".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json")


def store_reads(
    monkeypatch: pytest.MonkeyPatch, keep: Callable[[str], object], *, probes: bool = False
) -> list[str]:
    """Every key `keep` accepts that a `LocalStore` reads (or, with `probes`, probes) from
    now on, as `root/key`."""
    reads: list[str] = []
    store = zarr.storage.LocalStore

    def record(self: Any, keys: Iterable[str]) -> None:
        root = str(self.root).replace("\\", "/")
        reads.extend(f"{root}/{key}" for key in keys if keep(key))

    # A plain wrapper hands back what the read returns, a coroutine or a value alike.
    def spying(read: Any) -> Any:
        def spy(self: Any, key: str, *args: Any, **kw: Any) -> Any:
            record(self, [key])
            return read(self, key, *args, **kw)

        return spy

    names = ("get", "get_sync", "get_ranges", "get_ranges_sync") + (("exists",) if probes else ())
    for name in names:
        monkeypatch.setattr(store, name, spying(getattr(store, name)))
    partial = store.get_partial_values

    def spy_partial(self: Any, prototype: Any, key_ranges: Any) -> Any:
        key_ranges = list(key_ranges)
        record(self, [key for key, _ in key_ranges])
        return partial(self, prototype, key_ranges)

    monkeypatch.setattr(store, "get_partial_values", spy_partial)
    return reads
