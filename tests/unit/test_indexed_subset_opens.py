"""A query opens each Indexed Variant Subset once, however many Analyses it is asked for."""

from __future__ import annotations

from typing import Any

import pytest
from contract_reader import BUNDLES, open_query

from ogquery import indexed


@pytest.mark.parametrize("name", ["dense_completed", "hybrid_completed"])
def test_a_query_opens_a_subset_once(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    opened: list[str] = []
    real = indexed.open_indexed_subset

    def counted(store_path: Any, subset: str) -> Any:
        opened.append(subset)
        return real(store_path, subset)

    monkeypatch.setattr(indexed, "open_indexed_subset", counted)
    with open_query(BUNDLES["0.4.0"] / "releases" / name) as q:
        # A name the release does not hold is refused each time it is asked.
        for _ in range(2):
            with pytest.raises(indexed.IndexedSubsetError):
                q.analysis("a", indexed_subset="absent")
        assert opened == ["absent", "absent"]
        opened.clear()
        for analysis_id in ("a", "b", "a"):
            assert q.analysis(analysis_id, indexed_subset="contract").count
        assert opened == ["contract"]
