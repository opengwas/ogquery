"""`ogquery cis -s STORE CHR:START-END`: the Analyses whose probe or TSS lies in a region, on a
Ragged Store (ADR 0005, decision 3; opengwas/ogquery#51). Rows are
`RaggedStoreQuery.range_by_analysis`'s; a Dense or Hybrid Store is refused by name."""

from __future__ import annotations

import argparse

from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.answers import add_observed_only, query_of, write_associations
from ogquery.cli.common import add_format, add_store, example
from ogquery.cli.inputs import parse_region
from ogquery.enums import PrimaryStorageLayout
from ogquery.facade import RaggedStoreQuery


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "cis", help="Analyses whose probe or TSS lies in a region (a Ragged Store)",
        epilog=example(
            "ogquery cis -s /data/opengwasdb/stores-0.4.0/OGS-00006/store.opengwasdb "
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
            assert isinstance(query, RaggedStoreQuery)
            found = query.range_by_analysis(
                chromosome, start, end, observed_only=arguments.observed_only
            )
            return write_associations(arguments, target, query, found, emit)

    return ask_each(arguments, "cis", ask, layouts={PrimaryStorageLayout.RAGGED})
