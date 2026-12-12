"""A repeated top-hit query reads no tier metadata (opengwasdb#244, #584).

zarr-python 3 reads a group's or an array's metadata from the store on every `group[name]`,
`name in group` and attribute read. `TopHitTiers.at_or_above` picks a tier from the thresholds
the release stores, so it must read them once per opened release, as the tiers it opens are.
"""

from __future__ import annotations

import shutil

import pytest
from contract_reader import RELEASES, open_query
from zarr.storage import LocalStore

from ogquery.top_hits import UnstoredThresholdError

#: Store keys that hold Zarr metadata rather than chunk bytes, v2 and v3.
METADATA_KEYS = (".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json")


def _counting(monkeypatch) -> list[str]:
    """Record every metadata key read or probed through a LocalStore from now on."""
    seen: list[str] = []

    def counting(method: str) -> None:
        original = getattr(LocalStore, method)

        async def wrapper(self, key, *args, **kwargs):
            if key.endswith(METADATA_KEYS):
                seen.append(f"{method}:{key}")
            return await original(self, key, *args, **kwargs)

        monkeypatch.setattr(LocalStore, method, wrapper)

    for method in ("get", "exists"):
        counting(method)
    return seen


def test_a_release_without_a_top_hit_index_is_not_probed_for_one_again(tmp_path, monkeypatch):
    path = shutil.copytree(RELEASES / "dense_observed", tmp_path / "release")
    shutil.rmtree(path / "data.zarr" / "top_hits")
    with open_query(path) as q:
        with pytest.raises(UnstoredThresholdError):
            q.top_hits(threshold=5e-8)
        seen = _counting(monkeypatch)
        with pytest.raises(UnstoredThresholdError):
            q.top_hits(threshold=5e-8)
    assert seen == []


@pytest.mark.parametrize("name", ["dense_observed", "hybrid_observed"])
def test_a_repeated_top_hit_query_reads_no_tier_metadata(name, monkeypatch):
    with open_query(RELEASES / name) as q:
        asked = (5e-4, 1e-7, 5e-8)  # a stored tier, one between two, the tightest
        warm = [q.top_hits(threshold=threshold) for threshold in asked]
        assert all(len(found["z"]) for found in warm), "each must return rows to mean anything"
        seen = _counting(monkeypatch)
        again = [q.top_hits(threshold=threshold) for threshold in asked]
    assert seen == []
    assert [list(a["z"]) for a in again] == [list(w["z"]) for w in warm]
