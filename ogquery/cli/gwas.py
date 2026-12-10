"""`ogquery gwas -s STORE ANALYSIS...`: Analyses × all variants (ADR 0005, decision 3;
opengwas/ogquery#51). Rows are `analysis`'s; `--subset NAME` reads an Indexed Variant Subset,
which a Ragged Store cannot carry (refused by name, by the library)."""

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
from ogquery.cli.inputs import ANALYSIS_HEADERS


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "gwas", help="Analyses × all variants",
        epilog=example(
            "ogquery gwas -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "ukb-b-19953 --observed-only"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser)
    add_inputs(parser, "analyses", ANALYSIS_HEADERS, "analysis_ids")
    parser.add_argument(
        "--subset", metavar="NAME", help="read the Indexed Variant Subset NAME (Dense or Hybrid)"
    )
    add_observed_only(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    analyses = asked(arguments, "analyses", ANALYSIS_HEADERS)
    with open_query("gwas", arguments.store) as (release, query):
        found = query.analysis(
            analyses, observed_only=arguments.observed_only, indexed_subset=arguments.subset
        )
        return write_associations(arguments, release, query, found)
