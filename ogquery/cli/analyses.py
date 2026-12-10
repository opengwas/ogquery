"""`ogquery analyses [TEXT]`: list Analyses, or search them across Stores (ADR 0005, decisions 3
and 12; opengwas/ogquery#52).

With a catalogue, it searches its full-text index for every word of TEXT, filtered by
`--ancestry` and `--trait` (`ogquery.catalog.reader.Catalog.analyses`), and by `-s`, a GWAS
Store's ID, each Store named in turn (`ogquery.cli.across`). Without `-s` it is one search of
the catalogue, which opens no Store, its rows in catalogue Store order and the best match first
within each Store. With `-s PATH`, it lists that
Store's own `analyses.tsv` under the same columns, `ancestry` being its `assigned_ancestry`; a
search of it is a usage error.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING

from ogquery.analyses import read_analyses
from ogquery.catalog import ANALYSIS_COLUMNS
from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.common import (
    NamedStore,
    UsageError,
    add_format,
    add_store,
    example,
    open_catalog,
    open_gwas,
    require_kind,
)  # fmt: skip
from ogquery.render import ANSWERED, is_terminal, render_rows

if TYPE_CHECKING:
    from ogquery.catalog.reader import Catalog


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
    add_store(parser, required=False, several=True)
    parser.add_argument("--ancestry", metavar="CODE", help="only this ancestry, e.g. EUR")
    parser.add_argument("--trait", help="only this trait: an ontology ID, or part of its label")
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    stores: list[NamedStore] = arguments.stores
    if not stores:
        with open_catalog(arguments, "analyses without -s PATH reads a catalogue") as every:
            rows = every.analyses(
                arguments.text, ancestry=arguments.ancestry, trait=arguments.trait
            )
        # catalogue Store order, as `ask_each` asks Stores; the best match first within each
        rows.sort(key=lambda row: str(row["store_id"]))
        render_rows(
            sys.stdout, ANALYSIS_COLUMNS, rows,
            format=arguments.format, terminal=is_terminal(sys.stdout),
        )  # fmt: skip
        return ANSWERED
    searched = (arguments.text, arguments.ancestry, arguments.trait) != (None, None, None)
    if searched and any(store.catalog_id is None for store in stores):
        raise UsageError(
            "TEXT, --ancestry and --trait search a catalogue: name the Store by its ID, or "
            "list it alone"
        )
    with ExitStack() as opened:
        catalog: Catalog | None = None
        if any(store.catalog_id is not None for store in stores):
            catalog = opened.enter_context(open_catalog(arguments, "an ID names a Store"))

        def ask(target: Target, emit: Emit) -> list[str]:
            if catalog is None or target.store.catalog_id is None:
                emit(ANALYSIS_COLUMNS, _of_path(target.store.location))
            else:
                emit(ANALYSIS_COLUMNS, catalog.analyses(
                    arguments.text, store=target.store.catalog_id,
                    ancestry=arguments.ancestry, trait=arguments.trait,
                ))  # fmt: skip
            return []

        return ask_each(arguments, "analyses", ask, read=False)


def _of_path(location: str) -> list[dict[str, object]]:
    """The Analyses of the GWAS Store at `location`, read from the `analyses.tsv` it reads, all
    of them before anything is printed: a refusal comes before the header."""
    require_kind("analyses", location, "gwas")
    release = open_gwas(location)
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
