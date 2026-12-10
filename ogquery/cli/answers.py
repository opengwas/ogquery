"""What the GWAS verbs `variants`, `phewas`, `region`, `gwas`, `lookup`, `cis` and `rho` share:
the variants and Analyses they are asked about, opening the Store they ask, refusing a layout
that cannot answer, and printing an association answer under the one schema (ADR 0005,
decisions 1, 13, 18, 19 and 28; opengwas/ogquery#51).
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from collections.abc import Collection, Iterator, Sequence
from contextlib import closing, contextmanager
from typing import Any

from ogquery.associations.record import Associations
from ogquery.cli.common import Refused, UsageError, open_gwas, require_kind
from ogquery.cli.inputs import read_identifiers
from ogquery.enums import PrimaryStorageLayout
from ogquery.facade import HybridStoreQuery, RaggedStoreQuery, StoreQuery
from ogquery.release import StoreRelease, VariantTableReaderRequired
from ogquery.render import (
    ANSWERED,
    ASSOCIATION_COLUMNS,
    NOTHING_FOUND,
    is_terminal,
    render_rows,
    write_diagnostics,
)  # fmt: skip

#: What `StoreRelease.query` returns, by layout.
Query = StoreQuery | RaggedStoreQuery | HybridStoreQuery


def add_inputs(
    parser: argparse.ArgumentParser, name: str, headers: Sequence[str], noun: str
) -> None:
    """The positional `name` list and its `--NAME-from FILE` (`-` is stdin) and `--column`."""
    parser.add_argument(name, nargs="*", help=f"the {noun}, space-separated")
    parser.add_argument(
        f"--{name}-from", metavar="FILE", dest="from_file",
        help=f"read the {noun} from FILE, or `-` for stdin: one per line, or a TSV or CSV whose "
        f"column is found from its header ({', '.join(headers)})",
    )  # fmt: skip
    parser.add_argument("--column", help=f"--{name}-from's column, if its header names none")


def add_observed_only(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--observed-only", action="store_true", help="drop imputed associations (ADR 0005, 19)"
    )


def asked(arguments: argparse.Namespace, name: str, headers: Sequence[str]) -> list[str]:
    """The identifiers given as arguments and in `--NAME-from`, in that order; none at all is a
    `UsageError`."""
    found: list[str] = list(getattr(arguments, name))
    if arguments.from_file is not None:
        found += read_identifiers(arguments.from_file, headers, column=arguments.column)
    elif arguments.column is not None:
        raise UsageError(f"--column names a column of --{name}-from")
    if not found:
        raise UsageError(f"give {name} as arguments or with --{name}-from")
    return found


@contextmanager
def open_query(
    verb: str, location: str, layouts: Collection[PrimaryStorageLayout] | None = None,
) -> Iterator[tuple[StoreRelease, Query]]:
    """The GWAS Store Release at `location` and its query. A store of another kind, and a
    layout not in `layouts` (any if None), are `Refused` by name."""
    require_kind(verb, location, "gwas")
    release = open_gwas(location)
    layout = release.manifest.primary_layout
    if layouts is not None and layout not in layouts:
        answers = " or ".join(sorted(item.value.capitalize() for item in layouts))
        raise Refused(
            f"{verb} answers a {answers} Store, and {location} is {layout.value.capitalize()}"
        )
    try:  # a 0.2 release with no Variant Table reader refuses its query
        query = release.query()
    except VariantTableReaderRequired as error:
        raise Refused(f"cannot open {location}: {error}") from error
    with closing(query):
        yield release, query


def association_rows(
    query: Query, found: Associations, store_id: str
) -> Iterator[dict[str, Any]]:
    """`found`'s rows under `ASSOCIATION_COLUMNS`: what the library resolves, its `.` for a
    value the Store lacks as None, and `p` from `log10_p` (`ogquery.render`)."""
    if not found.count:
        return
    for row in query.resolve(found, include_variant_info=True):
        cells = {key: (None if value == "." else value) for key, value in row.items()}
        cells["p"] = cells.pop("pval")
        cells["store_id"] = store_id
        yield cells


@contextmanager
def library_diagnostics_silenced() -> Iterator[None]:
    """`variants()` also writes each miss and alias to its logger, which would print them a
    second time: the verb prints them itself (`write_diagnostics`)."""
    logger = logging.getLogger("ogquery.facade")
    was = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = was


def holds_any(query: Query, identifiers: Sequence[str]) -> bool:
    """Whether the Store holds any of `identifiers`: what tells an empty answer that is nothing
    found (every one missed) from one that is an empty answer."""
    with warnings.catch_warnings(), library_diagnostics_silenced():
        warnings.simplefilter("ignore")
        return bool(query.variants(list(identifiers)))


def write_associations(
    arguments: argparse.Namespace,
    release: StoreRelease,
    query: Query,
    found: Associations,
    identifiers: Sequence[str] = (),
) -> int:
    """Print `found` as the association table, its misses and aliases on stderr, and return the
    exit code: `NOTHING_FOUND` only where it holds no row and no identifier asked for is held."""
    count = render_rows(
        sys.stdout, ASSOCIATION_COLUMNS,
        association_rows(query, found, release.manifest.store_id),
        format=arguments.format, terminal=is_terminal(sys.stdout),
    )  # fmt: skip
    write_diagnostics(sys.stderr, found.misses, found.aliases, format=arguments.format)
    if count == 0 and identifiers and not holds_any(query, identifiers):
        return NOTHING_FOUND
    return ANSWERED
