"""`ogquery lookup -s STORE VARIANT... -a ANALYSIS...`: variants × Analyses (ADR 0005,
decisions 3 and 13; opengwas/ogquery#51). Rows are `lookup`'s, Analysis-major."""

from __future__ import annotations

import argparse

from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.answers import (
    add_from,
    add_inputs,
    add_observed_only,
    asked,
    query_of,
    write_associations,
)  # fmt: skip
from ogquery.cli.common import add_format, add_store, example
from ogquery.cli.inputs import ANALYSIS_HEADERS, VARIANT_HEADERS


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "lookup", help="variants × Analyses",
        epilog=example(
            "ogquery lookup -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "rs1234 7:1000:A:G -a ukb-b-19953 -a ukb-b-4650"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser, several=True)
    add_inputs(parser, "variants", VARIANT_HEADERS, "variants (rsIDs or CPRAs)")
    parser.add_argument(
        "-a", "--analysis", action="append", metavar="ID", help="an analysis_id; repeat for several"
    )
    add_from(parser, "analyses", ANALYSIS_HEADERS, "analysis_ids")
    add_observed_only(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    variants = asked(arguments, "variants", VARIANT_HEADERS)
    analyses = asked(
        arguments, "analyses", ANALYSIS_HEADERS, given=arguments.analysis or [], column=False
    )

    def ask(target: Target, emit: Emit) -> list[str]:
        with query_of(target) as query:
            found = query.lookup(
                variants, list(target.analyses), observed_only=arguments.observed_only
            )
            return write_associations(arguments, target, query, found, emit, variants)

    return ask_each(arguments, "lookup", ask, identifiers=variants, analyses=analyses)
