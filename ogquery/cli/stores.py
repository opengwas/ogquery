"""`ogquery stores`: every GWAS Store and LD resource the catalogue lists, in one table (ADR 0005,
decisions 3, 10 and 12; opengwas/ogquery#52).

Its columns are `ogquery.catalog.reader.STORE_COLUMNS`. It lists what is servable; `--all` adds
the excluded GWAS Stores and the retired LD resources, with the reason. `--kind`, `--ancestry`
and `--status` filter exactly. Against a catalogue without the registry's tables, the registry's
columns are NA and nothing is hidden.
"""

from __future__ import annotations

import argparse
import sys

from ogquery.catalog import GWAS, LD_KINDS, STORE_COLUMNS
from ogquery.cli.common import add_format, add_root, example, open_catalog
from ogquery.render import ANSWERED, is_terminal, render_rows


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "stores",
        help="every GWAS Store and LD resource the catalogue lists",
        description="Every GWAS Store and LD resource in the root's catalogue, servable ones "
        "unless --all.",
        epilog=example("ogquery stores --root /data/opengwasdb/stores-0.4.0 --kind gwas"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="every",
        help="add excluded GWAS Stores and retired LD resources, with the reason",
    )
    parser.add_argument("--kind", choices=(GWAS, *LD_KINDS), help="only this kind")
    parser.add_argument("--ancestry", metavar="CODE", help="only this ancestry, e.g. EUR")
    parser.add_argument("--status", help="only this status, e.g. listed or served")
    add_root(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    with open_catalog(arguments, "stores reads a catalogue") as catalog:
        rows = catalog.resources(
            every=arguments.every, kind=arguments.kind, ancestry=arguments.ancestry,
            status=arguments.status,
        )  # fmt: skip
    render_rows(
        sys.stdout, STORE_COLUMNS, rows, format=arguments.format, terminal=is_terminal(sys.stdout)
    )
    return ANSWERED
