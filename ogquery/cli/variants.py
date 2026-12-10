"""`ogquery variants -s STORE [VARIANT...] [--region CHR:START-END]`: the variants a Store
holds, by identifier or region (ADR 0005, decisions 3 and 15; opengwas/ogquery#51).

On a GWAS Store the rows are `variants` or `variants_in_range`'s, as `chromosome, position,
cpra, ref, alt, rsid`; a miss goes to stderr. On an LD Store or a Genotype Store, which tells
whether it holds a variant but names no row for an identifier, a region is `variants_in`'s rows
as that Store keys them, and identifiers are `variant, held` (`LDStore.has`).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Iterator
from typing import Any

from ogquery.cli.answers import library_diagnostics_silenced, open_query
from ogquery.cli.common import (
    UsageError,
    add_format,
    add_store,
    example,
    open_ld,
    store_kind,
)  # fmt: skip
from ogquery.cli.inputs import VARIANT_HEADERS, parse_region, read_identifiers
from ogquery.cpra_query import RsidAliasWarning, VariantMissWarning
from ogquery.render import (
    ANSWERED,
    NOTHING_FOUND,
    is_terminal,
    render_rows,
    write_diagnostics,
)  # fmt: skip

#: A GWAS Store's variant columns; one a Store lacks is NA.
VARIANT_COLUMNS = ("chromosome", "position", "cpra", "ref", "alt", "rsid")


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "variants", help="the variants a Store holds, by identifier or region",
        epilog=example(
            "ogquery variants -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "--region 7:1,000,000-1,250,000"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser)
    parser.add_argument("variants", nargs="*", help="variants (rsIDs or CPRAs), space-separated")
    parser.add_argument(
        "--variants-from", metavar="FILE", dest="from_file",
        help="read the variants from FILE, or `-` for stdin (a column of a TSV or CSV is found "
        f"from its header: {', '.join(VARIANT_HEADERS)})",
    )  # fmt: skip
    parser.add_argument("--column", help="--variants-from's column, if its header names none")
    parser.add_argument("--region", metavar="CHR:START-END", help="the variants in a region")
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    identifiers: list[str] = list(arguments.variants)
    if arguments.from_file is not None:
        identifiers += read_identifiers(
            arguments.from_file, VARIANT_HEADERS, column=arguments.column
        )
    if bool(identifiers) == (arguments.region is not None):
        raise UsageError("give variants (as arguments or --variants-from) or --region, not both")
    region = None if arguments.region is None else parse_region(arguments.region)
    if store_kind(arguments.store) == "ld":
        return _ld(arguments, identifiers, region)
    with open_query("variants", arguments.store) as (release, query):
        misses, aliases = [], []
        if region is not None:
            table = query.variants_in_range(*region)
        else:
            with warnings.catch_warnings(record=True) as caught, library_diagnostics_silenced():
                warnings.simplefilter("always")
                table = query.variants(identifiers)
            misses = [w.message.miss for w in caught if isinstance(w.message, VariantMissWarning)]
            aliases = [w.message.alias for w in caught if isinstance(w.message, RsidAliasWarning)]
        count = render_rows(
            sys.stdout, VARIANT_COLUMNS, table.values(),
            format=arguments.format, terminal=is_terminal(sys.stdout),
        )  # fmt: skip
        write_diagnostics(sys.stderr, misses, aliases, format=arguments.format)
    return NOTHING_FOUND if identifiers and count == 0 else ANSWERED


def _ld(
    arguments: argparse.Namespace, identifiers: list[str], region: tuple[str, int, int] | None
) -> int:
    with open_ld(arguments.store) as store:
        rows: Iterator[dict[str, Any]]
        if region is not None:
            columns = store.variants_in(*region).columns()
            names = list(columns)
            rows = ({k: columns[k][i] for k in names} for i in range(len(columns[names[0]])))
        else:
            held = store.has(identifiers)
            names = ["variant", "held"]
            rows = ({"variant": v, "held": bool(h)} for v, h in zip(identifiers, held, strict=True))
        count = render_rows(
            sys.stdout, names, rows, format=arguments.format, terminal=is_terminal(sys.stdout)
        )
        none_held = identifiers and not held.any()
    return NOTHING_FOUND if none_held or (region is None and count == 0) else ANSWERED
