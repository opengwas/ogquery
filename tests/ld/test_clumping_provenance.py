"""Names for the opened stores used by a Clumped Top-Hit Query (#419)."""

from __future__ import annotations

from pathlib import Path

from store_copies import TEST_STORE

import ogquery.ld
from ogquery.ld.store import StoreReader


def test_opened_ld_store_reports_the_root_kind() -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        assert store.kind == "ld_store"


def test_opened_genotype_store_reports_the_root_kind(genotype_store: Path) -> None:
    with ogquery.ld.open(genotype_store) as store:
        assert store.kind == "genotype_store"


def test_directly_constructed_ld_facade_does_not_invent_a_kind() -> None:
    with ogquery.ld.LDStore(StoreReader.open(TEST_STORE)) as store:
        assert store.kind is None
