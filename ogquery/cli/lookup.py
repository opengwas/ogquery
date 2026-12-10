"""`ogquery lookup -s STORE VARIANT... -a ANALYSIS...`: variants × Analyses (ADR 0005,
decisions 3 and 13; opengwas/ogquery#51). Rows are `lookup`'s, Analysis-major."""

from __future__ import annotations

import argparse

from ogquery.cli.answers import (
    add_from,
    add_inputs,
    add_observed_only,
    asked,
    open_query,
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
    add_store(parser)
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
    with open_query("lookup", arguments.store) as (release, query):
        found = query.lookup(variants, analyses, observed_only=arguments.observed_only)
        return write_associations(arguments, release, query, found, variants)
