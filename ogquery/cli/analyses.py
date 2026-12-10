"""`ogquery analyses [TEXT]`: list Analyses, or search them across Stores (ADR 0005, decisions 3
and 12; opengwas/ogquery#52).

With a catalogue, it searches its full-text index for every word of TEXT, filtered by `-s` (a
GWAS Store's ID), `--ancestry` and `--trait` (`ogquery.catalog.reader.Catalog.analyses`). With
`-s PATH`, it lists that Store's own `analyses.tsv` under the same columns, `ancestry` being its
`assigned_ancestry`; a search of it is a usage error.
"""

from __future__ import annotations

import argparse
import sys

from ogquery.analyses import read_analyses
from ogquery.catalog import ANALYSIS_COLUMNS
from ogquery.cli.common import (
    UsageError,
    add_format,
    add_store,
    example,
    open_catalog,
    open_gwas,
    require_kind,
)  # fmt: skip
from ogquery.render import ANSWERED, is_terminal, render_rows


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "analyses",
        help="list Analyses, or search them across Stores",
        description="Search the catalogue's Analyses, or list one Store's.",
        epilog=example("ogquery analyses BMI --ancestry EUR --root /data/opengwasdb/stores-0.4.0"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "text",
        nargs="?",
        metavar="TEXT",
        help="words to search the labels, traits, authors and IDs for",
    )
    add_store(parser, required=False)
    parser.add_argument("--ancestry", metavar="CODE", help="only this ancestry, e.g. EUR")
    parser.add_argument("--trait", help="only this trait: an ontology ID, or part of its label")
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    if arguments.store is not None and arguments.store_id is None:
        rows: list[dict[str, object]] = _of_path(arguments)
    else:
        with open_catalog(arguments, "analyses without -s PATH reads a catalogue") as catalog:
            rows = catalog.analyses(
                arguments.text, store=arguments.store_id, ancestry=arguments.ancestry,
                trait=arguments.trait,
            )  # fmt: skip
    render_rows(
        sys.stdout,
        ANALYSIS_COLUMNS,
        rows,
        format=arguments.format,
        terminal=is_terminal(sys.stdout),
    )
    return ANSWERED


def _of_path(arguments: argparse.Namespace) -> list[dict[str, object]]:
    """The Analyses of the GWAS Store at `-s PATH`, read from the `analyses.tsv` it reads, all
    of them before anything is printed: a refusal comes before the header."""
    if arguments.text is not None or arguments.ancestry is not None or arguments.trait is not None:
        raise UsageError(
            "TEXT, --ancestry and --trait search a catalogue: name the Store by its ID, or "
            "list it alone"
        )
    require_kind("analyses", arguments.store, "gwas")
    release = open_gwas(arguments.store)
    store_id = release.manifest.store_id
    rows = []
    for row in read_analyses(release.analyses_path).rows:
        cells: dict[str, object] = {column: row.get(column) or None for column in ANALYSIS_COLUMNS}
        cells.update({
            "id": f"{store_id}:{row['analysis_id']}", "store_id": store_id,
            "ancestry": row.get("assigned_ancestry") or None,
        })  # fmt: skip
        rows.append(cells)
    return rows
