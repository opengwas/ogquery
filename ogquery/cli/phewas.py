"""`ogquery phewas -s STORE VARIANT...`: variants × all Analyses (ADR 0005, decision 3;
opengwas/ogquery#51). Rows are `StoreQuery.phewas`'s, under the association schema."""

from __future__ import annotations

import argparse

from ogquery.cli.answers import (
    add_inputs,
    add_observed_only,
    asked,
    open_query,
    write_associations,
)  # fmt: skip
from ogquery.cli.common import add_format, add_store, example
from ogquery.cli.inputs import VARIANT_HEADERS


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "phewas", help="variants × all Analyses",
        epilog=example(
            "ogquery phewas -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "rs1234 7:1000:A:G"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser)
    add_inputs(parser, "variants", VARIANT_HEADERS, "variants (rsIDs or CPRAs)")
    add_observed_only(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    variants = asked(arguments, "variants", VARIANT_HEADERS)
    with open_query("phewas", arguments.store) as (release, query):
        found = query.phewas(variants, observed_only=arguments.observed_only)
        return write_associations(arguments, release, query, found, variants)
