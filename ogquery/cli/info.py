"""`ogquery info -s STORE`: what a store holds and the limits a request must respect, for a GWAS
Store, an LD Store or a Genotype Store, its kind detected (ADR 0005, decisions 1-3; opengwas/
ogquery#48). It was #46's `ogquery ld info` (opengwas/ogquery#42).

A GWAS Store's record is read from its manifest and what the library opens from it
(`gwas_info`): its identity, layout, coverage and completion, its CPRA normal form, the Top-Hit
tiers it stores, the tier whose Clumps it declares, its Indexed Variant Subsets and whether it
holds a Rho Matrix. An LD Store's or a Genotype Store's is `ld_info`'s: every limit, read from
`LDStore`'s own properties, and its provenance. Either is printed by `ogquery.render`.

A store the catalogue names adds `catalog`, the catalogue's row for it (decision 3;
opengwas/ogquery#52): a GWAS Store's `stores` row with its `selection` decision and reason, or an
LD resource's `ld_resources` row. A store named by its ID is the catalogue's; one named by its
path is where a root is given (`--root` or `OGQUERY_ROOT`) and the path is, as a real path,
exactly `ROOT/<OGS-ID>/store.opengwasdb` for a GWAS Store the catalogue holds. A manifest's
`store_id` alone never joins a row: another release can carry the same one.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

import ogquery.ld
from ogquery.cli.common import (
    add_format,
    add_store,
    example,
    open_catalog,
    open_gwas,
    open_ld,
    root_of,
    store_kind,
)  # fmt: skip
from ogquery.enums import PrimaryStorageLayout
from ogquery.facade import HybridStoreQuery, StoreQuery
from ogquery.indexed import list_indexed_subsets
from ogquery.ld.store.reader import PartnerRowsMissing
from ogquery.release import StoreRelease
from ogquery.render import ANSWERED, is_terminal, render_record
from ogquery.top_hits import tier_threshold

#: Why a store has no `t_partner`: it holds no Partner Rows (every 0.1.0 LD Store).
NO_PARTNER_ROWS = "the store has no Partner Rows"


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "info",
        help="what a store holds, and every limit a request against it must respect",
        description="What a GWAS Store holds (its tiers, Indexed Variant Subsets, Rho and "
        "Clumps), or an LD Store's or a Genotype Store's limits and provenance.",
        epilog=example("ogquery info -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_store(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    location: str = arguments.store
    if store_kind(location) == "gwas":
        record = gwas_info(open_gwas(location))
    else:
        with open_ld(location) as store:
            record = {"kind": store.kind, **ld_info(store)}
    if arguments.store_id is not None:
        with open_catalog(arguments, f"{arguments.store_id} is a catalogue ID") as catalog:
            record["catalog"] = catalog.row(arguments.store_id)
    elif record["kind"] == "gwas" and root_of(arguments) is not None:
        with open_catalog(arguments, "a root") as catalog:
            store_id = catalog.store_at(location)
            if store_id is not None:
                record["catalog"] = catalog.row(store_id)
    render_record(sys.stdout, record, format=arguments.format, terminal=is_terminal(sys.stdout))
    return ANSWERED


def gwas_info(release: StoreRelease) -> dict[str, object]:
    """What `ogquery info` prints of a GWAS Store Release (module docstring). A Hybrid's tiers
    are its Overflow's and its Dense Component's together, and its Rho Matrix its Dense
    Component's, each as its query opens it; a Ragged release holds none. `clumps` is the
    threshold of the tier whose Clumps the manifest declares, None where it declares none."""
    manifest = release.manifest
    layout = manifest.primary_layout
    tiers = release.top_hit_tiers()
    thresholds = set(tiers.stored_thresholds())
    if layout is PrimaryStorageLayout.HYBRID:
        thresholds |= set(release.dense_component().top_hit_tiers().stored_thresholds())
    clumps = None
    if manifest.clumps is not None:
        tier = tiers.clumps_tier()  # checks the declaration, refusing a malformed one
        assert tier is not None
        clumps = tier_threshold(str(manifest.clumps["tier"]), tier.group)
    rho = False
    if layout is not PrimaryStorageLayout.RAGGED:
        with release.query() as query:
            assert isinstance(query, StoreQuery | HybridStoreQuery)
            rho = query.rho_reader() is not None
    return {
        "kind": "gwas",
        "store_id": manifest.store_id,
        "release_id": manifest.release_id,
        "format_version": manifest.format_version,
        "primary_layout": layout.value,
        "association_coverage": manifest.association_coverage.value,
        "completion_state": manifest.completion_state.value,
        "reference_assembly": manifest.reference_assembly,
        "created_at": manifest.created_at,
        "cpra_normal_form": dataclasses.asdict(release.cpra_normal_form),
        "top_hit_tiers": sorted(thresholds),
        "clumps": clumps,
        "indexed_variant_subsets": list(list_indexed_subsets(release.path)),
        "rho": rho,
    }


def ld_info(store: ogquery.ld.LDStore) -> dict[str, object]:
    """What `ogquery info` prints of an LD Store or a Genotype Store: its limits, its
    chromosomes, its CPRA normal form and its provenance. `t_far_of` holds only the chromosomes
    whose t_far differs from the store's (a masked Genotype Store's, opengwasdb#538).

    A store with no Partner Rows, as every 0.1.0 LD Store, has no `t_partner`: `LDStore.t_partner`
    refuses it with `PartnerRowsMissing`, and its `t_partner` is None with `t_partner_absent`,
    present only then, saying why, so its other limits are still shown. Every other refusal
    propagates."""
    absent: dict[str, object] = {}
    try:
        t_partner: float | None = store.t_partner
    except PartnerRowsMissing:
        t_partner, absent = None, {"t_partner_absent": NO_PARTNER_ROWS}
    t_far = store.t_far
    by_chromosome = {chrom: store.t_far_of(chrom) for chrom in store.chromosomes}
    return {
        "t_partner": t_partner,
        **absent,
        "t_far": t_far,
        "t_far_of": {chrom: own for chrom, own in by_chromosome.items() if own != t_far},
        "near_bp": store.near_bp,
        "far_bp": store.far_bp,
        "chromosomes": list(store.chromosomes),
        "cpra_normal_form": dataclasses.asdict(store.cpra_normal_form),
        "provenance": dict(store.provenance),
    }
