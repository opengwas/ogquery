"""GWAS Store ALIDs looked up in a legacy LD Store (ADR 0106 §6)."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
from format_0_2 import GzipVariantTable, write_fixed_width_alid_index

from ogquery.alid import RSID_DTYPE
from ogquery.alid_index import UNINDEXED
from ogquery.alid_sidecar import write_alid_sidecar
from ogquery.clump_identity import legacy_clump_keys
from ogquery.guard import ReleaseIdentity
from ogquery.panel_axis import PanelVariantAxis
from ogquery.position_sidecar import write_position_sidecar
from ogquery.source_alid_sidecar import write_source_alid_sidecar
from ogquery.variant_axis import NoVariantTable, VariantAxis

SNV = "1:100:A:G"
INSERTION = "1:200:T:TA"
DELETION = "1:200:TA:T"
UNIQUE_DELETION = "1:300:GC:G"
ALIDS = [SNV, INSERTION, DELETION, UNIQUE_DELETION]


@pytest.fixture
def axis(tmp_path: Path) -> VariantAxis:
    write_alid_sidecar(tmp_path, ALIDS)
    write_position_sidecar(tmp_path, ["1"] * 4, [100, 200, 200, 300], chromosome_key=None)
    write_source_alid_sidecar(tmp_path, ALIDS, ALIDS)
    np.save(tmp_path / "variant_rsid_bytes.npy", np.empty(0, dtype=RSID_DTYPE))
    np.save(tmp_path / "variant_rsid_rows.npy", np.empty(0, dtype=np.int32))
    return VariantAxis(
        tmp_path, NoVariantTable(tmp_path), format_version="0.3.0",
        identity=ReleaseIdentity("test", "r1"),
    )


def test_legacy_keys_keep_order_and_mark_a_reverse_indel_outside_the_request(axis: VariantAxis):
    try:
        # DELETION is in the Store but absent from the requested Top-Hit rows.
        assert axis.index_of(DELETION) == 2
        keys, swapped, ambiguous = legacy_clump_keys(
            axis, [UNIQUE_DELETION, INSERTION, SNV, INSERTION]
        )
    finally:
        axis.close()
    assert keys == ["1:300:G:GC", "1:200:T:TA", SNV, "1:200:T:TA"]
    assert swapped.dtype == np.bool_ and swapped.tolist() == [True, False, False, False]
    assert ambiguous.dtype == np.bool_ and ambiguous.tolist() == [False, True, False, True]


def test_a_panel_axis_checks_the_shared_axis_for_a_reverse_indel(axis: VariantAxis):
    panel = PanelVariantAxis(axis, np.array([0, 2, 3]))
    try:
        assert panel.index_of(DELETION) == 1
        assert panel.index_of(INSERTION) is None
        keys, swapped, ambiguous = legacy_clump_keys(panel, [DELETION])
    finally:
        panel.close()
    assert keys == [INSERTION]
    assert swapped.tolist() == [True]
    assert ambiguous.tolist() == [True]


def test_empty_and_unparseable_requests_remain_empty_or_unresolved(axis: VariantAxis):
    try:
        keys, swapped, ambiguous = legacy_clump_keys(axis, [])
        assert keys == [] and swapped.size == ambiguous.size == 0
        keys, swapped, ambiguous = legacy_clump_keys(axis, ["rs100"])
    finally:
        axis.close()
    assert keys == ["rs100"]
    assert swapped.tolist() == ambiguous.tolist() == [False]


def test_an_unindexed_reverse_indel_is_checked_in_the_legacy_variant_table(tmp_path: Path):
    long_allele = "T" * 80
    insertion = f"1:200:T:{long_allele}"
    deletion = f"1:200:{long_allele}:T"
    write_fixed_width_alid_index(tmp_path, [insertion, deletion])
    np.save(tmp_path / "variant_offsets.npy", np.arange(2, dtype=np.uint64))
    with gzip.open(tmp_path / "variants.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.write(f"1\t200\t0\tT\t{long_allele}\t{insertion}\t.\n")
        handle.write(f"1\t200\t1\t{long_allele}\tT\t{deletion}\t.\n")
    legacy = GzipVariantTable(tmp_path, aliases=False)
    axis = VariantAxis(
        tmp_path, legacy, format_version="0.2.3", identity=ReleaseIdentity("test", "r1")
    )
    try:
        assert axis.alid_index.search([deletion]).tolist() == [UNINDEXED]
        keys, swapped, ambiguous = legacy_clump_keys(axis, [insertion])
    finally:
        axis.close()
    assert keys == [insertion] and swapped.tolist() == [False]
    assert ambiguous.tolist() == [True] and legacy.reads == ["fetch"]
