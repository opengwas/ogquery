"""`ogquery catalog`: the catalogue's version, build time, registry commit, counts and path
(ADR 0005, decisions 3 and 12; opengwas/ogquery#52). `--path` prints its path alone.

The record is `ogquery.catalog.reader.Catalog.summary`'s.
"""

from __future__ import annotations

import argparse
import sys

from ogquery.cli.common import add_format, add_root, example, open_catalog
from ogquery.render import ANSWERED, is_terminal, render_record


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "catalog",
        help="the catalogue's version, build time, registry commit, counts and path",
        description="The root's catalogue: its version, build time, registry commit, counts "
        "and the file's path.",
        epilog=example("ogquery catalog --root /data/opengwasdb/stores-0.4.0"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--path", action="store_true", help="print the file's path alone")
    add_root(parser)
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    with open_catalog(arguments, "catalog reads a catalogue") as catalog:
        record = {"path": catalog.path} if arguments.path else catalog.summary()
    render_record(sys.stdout, record, format=arguments.format, terminal=is_terminal(sys.stdout))
    return ANSWERED
