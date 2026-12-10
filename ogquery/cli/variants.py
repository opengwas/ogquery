"""`ogquery variants -s STORE [VARIANT...] [--region CHR:START-END]`: the variants a Store
holds, by identifier or region (ADR 0005, decisions 3 and 15; opengwas/ogquery#51).

On GWAS Stores, each asked in turn (`ogquery.cli.across`), the rows are `variants` or
`variants_in_range`'s, as `store_id, chromosome, position, cpra, ref, alt, rsid`; a miss goes to
stderr. On an LD Store (one `-s`) or a Genotype Store, which tells
whether it holds a variant but names no row for an identifier, a region is `variants_in`'s rows
as that Store keys them, and identifiers are `variant, held` (`LDStore.has`), a CPRA with its REF
and ALT swapped a miss naming the CPRA held.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Iterator
from typing import Any

from ogquery.alid import ReversedSnv
from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.answers import (
    add_inputs,
    asked,
    library_diagnostics_silenced,
    plain_absences,
    query_of,
    unheld,
)  # fmt: skip
from ogquery.cli.common import UsageError, add_format, add_store, example, open_ld, store_kind
from ogquery.cli.inputs import VARIANT_HEADERS, parse_region
from ogquery.cpra_query import RsidAliasWarning, VariantMiss, VariantMissWarning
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
    add_store(parser, several=True)
    add_inputs(parser, "variants", VARIANT_HEADERS, "variants (rsIDs or CPRAs)")
    parser.add_argument("--region", metavar="CHR:START-END", help="the variants in a region")
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    identifiers = asked(arguments, "variants", VARIANT_HEADERS, required=False)
    if bool(identifiers) == (arguments.region is not None):
        raise UsageError("give variants (as arguments or --variants-from) or --region, not both")
    region = None if arguments.region is None else parse_region(arguments.region)
    stores = arguments.stores
    if len(stores) == 1 and store_kind(stores[0].location) == "ld":
        return _ld(arguments, stores[0].location, identifiers, region)

    def ask(target: Target, emit: Emit) -> list[str]:
        assert target.release is not None
        with query_of(target) as query:
            misses: list[VariantMiss] = []
            aliases = []
            if region is not None:
                table = query.variants_in_range(*region)
            else:
                with warnings.catch_warnings(record=True) as caught, \
                        library_diagnostics_silenced():  # fmt: skip
                    warnings.simplefilter("always")
                    table = query.variants(identifiers)
                misses = [w.message.miss for w in caught
                          if isinstance(w.message, VariantMissWarning)]  # fmt: skip
                aliases = [w.message.alias for w in caught
                           if isinstance(w.message, RsidAliasWarning)]  # fmt: skip
            emit(VARIANT_COLUMNS, table.values())
            missing = unheld(query, identifiers)
            write_diagnostics(
                sys.stderr, misses, aliases, format=arguments.format,
                absent=plain_absences(missing, misses), store_id=target.release.manifest.store_id,
            )  # fmt: skip
            return missing

    return ask_each(arguments, "variants", ask, identifiers=identifiers)


def _swapped(identifier: str) -> str:
    """`identifier`, a CPRA or an ALID, with its two alleles exchanged: the one a Store that
    refuses it as `ReversedSnv` holds."""
    *locus, first, second = identifier.split(":")
    return ":".join([*locus, second, first])


def _ld(
    arguments: argparse.Namespace,
    location: str,
    identifiers: list[str],
    region: tuple[str, int, int] | None,
) -> int:
    with open_ld(location) as store:
        rows: Iterator[dict[str, Any]]
        misses: list[VariantMiss] = []
        absent: list[str] = []
        held_all = []
        if region is not None:
            columns = store.variants_in(*region).columns()
            names = list(columns)
            rows = ({k: columns[k][i] for k in names} for i in range(len(columns[names[0]])))
        else:
            for identifier in identifiers:
                try:
                    held = bool(store.has([identifier])[0])
                except ReversedSnv:  # a miss naming the variant held, nothing flipped
                    held = False
                    misses.append(VariantMiss(
                        identifier, store.release_id, "swapped_alleles", _swapped(identifier),
                        None, store.cpra_normal_form,
                    ))  # fmt: skip
                else:
                    if not held:
                        absent.append(identifier)
                held_all.append(held)
            names = ["variant", "held"]
            rows = (
                {"variant": v, "held": h} for v, h in zip(identifiers, held_all, strict=True)
            )
        render_rows(
            sys.stdout, names, rows, format=arguments.format, terminal=is_terminal(sys.stdout)
        )
        write_diagnostics(sys.stderr, misses, [], format=arguments.format, absent=absent)
    return NOTHING_FOUND if identifiers and not any(held_all) else ANSWERED
