"""`ogquery top-hits RELEASE --analysis ID`: #46's command, as it was built (opengwas/ogquery#44),
until opengwas/ogquery#50 reshapes it. Its rows are `ogquery.top_hits_cli.top_hit_rows`'.

It refuses an LD Store by name. A release it cannot open, and every refusal of the request (an
unknown Analysis, an unstored threshold, no Clumps: `ogquery.cli.REFUSALS`), exits 3
(`ogquery.cli.main`); an `OSError` after opening is not a refusal.
"""

from __future__ import annotations

import argparse
import csv
import sys
from contextlib import ExitStack, closing

from ogquery import top_hits_cli
from ogquery.cli.common import Refused, UsageError, example, open_gwas, open_ld, require_kind
from ogquery.ld_clump_cli import KEY_COLUMNS
from ogquery.release import VariantTableReaderRequired
from ogquery.render import ANSWERED


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "top-hits", help="an Analysis's Top Hits, optionally clumped",
        epilog=example(
            "ogquery top-hits /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "--analysis ukb-b-19953"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    parser.add_argument("release", help="the Store Release's directory")
    parser.add_argument("--analysis", required=True, metavar="ID", help="the analysis_id")
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="the p-value tier; the library's default, the stored tier, if not given. A Dense or "
        "Hybrid release refuses a tier it does not store; a Ragged release scans for it",
    )  # fmt: skip
    parser.add_argument("--clump", action="store_true", help="clump the Top Hits")
    parser.add_argument("--ld-store", metavar="STORE", help="clump against this LD Store")
    parser.add_argument("--r2", type=float, help="the clumping r² (needs --clump)")
    parser.add_argument("--kb", type=float, help="the clumping window in kb (needs --clump)")
    return parser


def run(arguments: argparse.Namespace) -> int:
    """Write the TSV."""
    if not arguments.clump and (
        arguments.ld_store is not None or arguments.r2 is not None or arguments.kb is not None
    ):
        raise UsageError("--ld-store, --r2 and --kb need --clump")
    require_kind("top-hits", arguments.release, "gwas")
    with ExitStack() as stack:
        release = open_gwas(arguments.release)
        try:  # a 0.2 release with no Variant Table reader refuses its query and its axis
            query = stack.enter_context(release.query())
            axis = stack.enter_context(closing(release.variant_axis(aliases=False)))
        except VariantTableReaderRequired as error:
            raise Refused(f"cannot open {arguments.release}: {error}") from error
        key = next(c for c in axis.identity_columns if c in KEY_COLUMNS)
        ld_store = None
        if arguments.ld_store is not None:
            ld_store = stack.enter_context(open_ld(arguments.ld_store))
        columns, rows = top_hits_cli.top_hit_rows(query, key, arguments, ld_store)
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return ANSWERED
