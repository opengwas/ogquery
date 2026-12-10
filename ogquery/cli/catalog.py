"""`ogquery catalog`: the catalogue's version, build time, registry commit, counts and path
(ADR 0005, decisions 3 and 12; opengwas/ogquery#52). `--path` prints its path alone.

`ogquery catalog build DIR` builds the catalogue of the Stores under `DIR`, without the
registry's values, into `DIR/catalog/current/catalog.sqlite`, which `--root DIR` reads (decision 8
and the amendment; opengwas/ogquery#55), and prints the record `ogquery catalog --root DIR` would.

The record is `ogquery.catalog.reader.Catalog.summary`'s; the builder is
`ogquery.catalog.build_catalog`.
"""

from __future__ import annotations

import argparse
import sys

from ogquery.catalog import build_catalog
from ogquery.cli.common import UsageError, add_format, add_root, example, open_catalog
from ogquery.render import ANSWERED, is_terminal, render_record


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "catalog",
        help="the catalogue's version, build time, registry commit, counts and path; "
        "`catalog build DIR` builds one",
        description="The root's catalogue: its version, build time, registry commit, counts "
        "and the file's path. `ogquery catalog build DIR` builds the catalogue of the Stores "
        "under DIR.",
        epilog=example("ogquery catalog --root /data/opengwasdb/stores-0.4.0"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--path", action="store_true", help="print the file's path alone")
    add_root(parser)
    add_format(parser)
    actions = parser.add_subparsers(dest="action", metavar="build")
    build = actions.add_parser(
        "build",
        help="build the catalogue of the Stores under DIR",
        description="Build the catalogue of the GWAS Stores (DIR/<OGS-ID>/store.opengwasdb) "
        "and the LD Stores under DIR, from their manifests, analyses.tsv and LD provenance, "
        "into DIR/catalog/current/catalog.sqlite, which --root DIR then reads. What only the "
        "registry knows is NA. A DIR whose catalog/current is a symbolic link is refused: "
        "opengwasdb-stores' build_catalog builds that root's.",
        epilog=example("ogquery catalog build ~/my-stores", "ogquery stores --root ~/my-stores"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    build.add_argument("directory", metavar="DIR", help="the directory that holds the Stores")
    add_format(build)
    return parser


def run(arguments: argparse.Namespace) -> int:
    if arguments.action == "build":
        if arguments.root is not None or arguments.path:
            raise UsageError("catalog build takes DIR alone: not --root or --path")
        build_catalog(arguments.directory)
        arguments.root = arguments.directory
    with open_catalog(arguments, "catalog reads a catalogue") as catalog:
        record = {"path": catalog.path} if arguments.path else catalog.summary()
    render_record(sys.stdout, record, format=arguments.format, terminal=is_terminal(sys.stdout))
    return ANSWERED
