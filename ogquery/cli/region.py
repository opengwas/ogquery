"""`ogquery region -s STORE CHR:START-END`: a region's variants × all Analyses (ADR 0005,
decisions 3 and 15; opengwas/ogquery#51). Rows are `range_phewas`'s."""

from __future__ import annotations

import argparse

from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.answers import add_observed_only, query_of, write_associations
from ogquery.cli.common import add_format, add_store, example
from ogquery.cli.inputs import parse_region


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "region", help="a region's variants × all Analyses",
        epilog=example(
            "ogquery region -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "7:1,000,000-1,250,000"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser, several=True)
    parser.add_argument("region", help="CHR:START-END, 1-based and inclusive")
    add_observed_only(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    chromosome, start, end = parse_region(arguments.region)

    def ask(target: Target, emit: Emit) -> list[str]:
        with query_of(target) as query:
            found = query.range_phewas(
                chromosome, start, end, observed_only=arguments.observed_only
            )
            return write_associations(arguments, target, query, found, emit)

    return ask_each(arguments, "region", ask)
