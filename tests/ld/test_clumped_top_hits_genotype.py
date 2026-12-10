"""Clumps of Y rows against the one 0.3.0 Genotype Store that holds them (#38).

opengwasdb ADR 0113, decision 7: given as an ancestry's LD Store, a 0.3.0 Genotype Store holding
Y (or MT), read from its own sample mask, is also that ancestry's Y (or MT) Store. Its Y rows go to
it at r2 = Y's own t_far, and `ld_stores_y` records it with Y's n, `samples_sha256`, t_far and r2.
An on-the-fly clump against that same store must route them the same way.

The store is `test_genotype_masks`'s: X's three variants (every pair r = ∓1/3, code ∓170, kept
at the store's t_far 0.0274) and Y's four, read from the four males (Y's t_far 0.2): r(a, b) =
0.5774 (295), r(a, c) = -1. The release is the bundle's Dense one as 0.4.0, with its first
Analysis's six 5e-8 Top Hits planted on X's three variants and Y's a, b and c.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from contract_reader import RELEASES
from format_0_4 import copy_as_0_4, cpras
from test_clumped_top_hit_query import remove_stored_clumps
from test_clumped_top_hits_040 import _assign_ancestry, _fixture_entry, _write_clumps
from test_genotype_masks import X_POSITIONS, Y_POSITIONS, Y_T_FAR, write_store

from ogquery import ld
from ogquery.alid_sidecar import write_alid_sidecar
from ogquery.clumped_top_hits import TopHitClumpOptions
from ogquery.cpra_sidecar import CPRA_SIDECAR_FILENAMES
from ogquery.ld.genotypes.layout import chromosome_samples
from ogquery.position_sidecar import write_position_sidecar
from ogquery.release import open_release
from ogquery.top_hits import ANCESTRY_STORE_ENTRY_KEYS

pytestmark = [
    pytest.mark.genotype,
    pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms"),
]

ANALYSIS = "a"
#: The Analysis's Top Hits, rows 0-500 by 100: X's three variants, then Y's a, b and c.
Z = [9.0, 8.0, 7.0, 12.0, 6.0, 5.0]
LEAD = [0, 0, 0, 3, 3, 3]
CODES = [511, -170, -170, 511, 295, -511]


def _plant(path: Path) -> None:
    """Rows below 300 on X, from 300 on Y, with the store's variants at rows 0-500 by 100."""
    count = len(cpras(path))
    chromosomes = ["X" if row < 300 else "Y" for row in range(count)]
    positions = [
        X_POSITIONS[0] + row * 1_000 if row < 200
        else X_POSITIONS[2] + (row - 200) * 1_000 if row < 300
        else Y_POSITIONS[0] + (row - 300) * 1_000
        for row in range(count)
    ]
    assert [positions[row] for row in range(0, 600, 100)] == [*X_POSITIONS, *Y_POSITIONS[:3]]
    keys = [f"{chrom}:{pos}:A:C" for chrom, pos in zip(chromosomes, positions, strict=True)]
    write_alid_sidecar(path, keys, filenames=CPRA_SIDECAR_FILENAMES)
    write_position_sidecar(path, chromosomes, positions, chromosome_key=None)
    tier = zarr.open_group(path / "data.zarr", mode="r+")["top_hits/p_5e_08"]
    tier["z"][:6] = np.array(Z, dtype=np.float32)


def _entries(store: Path, panel: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The store's `ld_stores` entry, and its `ld_stores_y` entry as Y's own (ADR 0113, D7)."""
    record = panel.provenance
    canonical = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    entry = {
        **_fixture_entry(),
        "name": record["panel"]["id"],
        "kind": "genotype_store",
        "format_version": record["format_version"],
        "samples_sha256": record["panel"]["samples_sha256"],
        "provenance_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "location": str(store),
        "n": record["panel"]["n"],
        "k": record["adjustment"]["k"],
        "t_partner": record["t_partner"],
        "near_bp": panel.near_bp,
        "far_bp": panel.far_bp,
        "t_far": panel.t_far,
        "r2": panel.t_far,
    }
    masked = chromosome_samples(dict(record))
    assert masked is not None
    y_mask = masked["Y"]
    y_entry = {
        **{key: entry[key] for key in ANCESTRY_STORE_ENTRY_KEYS},
        "samples_sha256": y_mask.samples_sha256,
        "n": y_mask.n,
        "t_far": Y_T_FAR,
        "r2": Y_T_FAR,
    }
    return entry, y_entry


def test_y_rows_clump_against_the_one_genotype_store_stored_or_computed(tmp_path: Path) -> None:
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    _assign_ancestry(path, ANALYSIS)
    _plant(path)
    store = write_store(tmp_path / "genotypes")
    with ld.open(store) as panel:
        assert panel.t_far_of("Y") == Y_T_FAR
        entry, y_entry = _entries(store, panel)
        _write_clumps(path, LEAD + [-1] * 6, CODES + [-32768] * 6, entry, kb=8_000)
        default = zarr.open_group(path / "data.zarr", mode="r+")["top_hits/p_5e_08/clumps/default"]
        default.attrs["clumps"] = {**default.attrs["clumps"], "ld_stores_y": {"EUR": y_entry}}
        with open_release(path).query() as query:
            stored = query.top_hits(analysis_id=ANALYSIS, clump=True)
            # The same store named: the same configuration, so the stored Clumps answer.
            same = query.top_hits(
                analysis_id=ANALYSIS, clump=True, clump_options=TopHitClumpOptions(ld_store=panel),
            )
        remove_stored_clumps(path, hybrid=False)
        with open_release(path).query() as query:
            computed = query.top_hits(
                analysis_id=ANALYSIS, clump=True,
                clump_options=TopHitClumpOptions(ld_stores={"EUR": panel}),
            )

    assert stored.clump_status.tolist() == ["lead", "member", "member"] * 2
    assert stored.source.tolist() == ["stored"] * 6
    assert same.source.tolist() == ["stored"] * 6
    assert computed.source.tolist() == ["computed"] * 6
    np.testing.assert_array_equal(computed.lead_variant_index, stored.lead_variant_index)
    np.testing.assert_array_equal(computed.clump_status, stored.clump_status)
    np.testing.assert_array_equal(computed.r, stored.r)
    assert computed.ld_store == stored.ld_store
    y = stored.ld_store[3]
    assert y is not None and (y.r2, y.samples_sha256) == (Y_T_FAR, y_entry["samples_sha256"])


def _edit_record(store: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    edit(document["attributes"]["genotype_store"])
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")


def _y_females(females: int | None) -> Callable[[dict[str, Any]], None]:
    def edit(record: dict[str, Any]) -> None:
        record["chromosomes"]["Y"]["females"] = females

    return edit


@pytest.mark.parametrize("females", [1, None], ids=["a-female", "unknown-sexes"])
def test_a_y_mask_that_is_not_males_only_is_refused(tmp_path: Path, females: int | None) -> None:
    """Refused where the store serves Y: as the ancestry's LD Store, with no Y Store named."""
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    _assign_ancestry(path, ANALYSIS)
    _plant(path)
    store = write_store(tmp_path / "genotypes")
    _edit_record(store, _y_females(females))
    with open_release(path).query() as query, ld.open(store) as panel:
        with pytest.raises(ld.InputError, match=f"mask recording females {females!r}"):
            query.top_hits(
                analysis_id=ANALYSIS, clump=True,
                clump_options=TopHitClumpOptions(ld_stores={"EUR": panel}),
            )


@pytest.mark.parametrize("females", [1, None], ids=["a-female", "unknown-sexes"])
def test_a_named_y_store_wins_before_the_primary_s_y_mask_is_judged(
    tmp_path: Path, females: int | None,
) -> None:
    """A Y Store named for the ancestry serves its Y rows, so the primary's unused Y mask, which
    could not serve them, is never judged."""
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    _assign_ancestry(path, ANALYSIS)
    _plant(path)
    primary = write_store(tmp_path / "primary")
    _edit_record(primary, _y_females(females))
    y_store = write_store(tmp_path / "y-store")

    def y_alone(record: dict[str, Any]) -> None:
        record["variant_filters"]["ploidy"] = {"chromosomes": ["Y"], "males": 4, "females": 0}

    _edit_record(y_store, y_alone)
    with (
        open_release(path).query() as query,
        ld.open(primary) as genome,
        ld.open(y_store) as y_panel,
    ):
        # At r2 = Y's t_far, which the named store's own t_far does not answer on Y.
        computed = query.top_hits(
            analysis_id=ANALYSIS, clump=True,
            clump_options=TopHitClumpOptions(
                ld_stores={"EUR": genome}, ld_stores_y={"EUR": y_panel}, r2=Y_T_FAR,
            ),
        )
        y_identity = y_panel.provenance["panel"]["samples_sha256"]
    assert computed.clump_status[3:].tolist() == ["lead", "member", "member"]
    assert {item.samples_sha256 for item in computed.ld_store[3:] if item is not None} == {
        y_identity
    }
