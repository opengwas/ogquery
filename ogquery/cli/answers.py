"""What the GWAS verbs `variants`, `phewas`, `region`, `gwas`, `lookup`, `cis` and `rho` share:
the variants and Analyses they are asked about, the query of each Store `ogquery.cli.across`
asks, and printing an association answer under the one schema (ADR 0005, decisions 1, 13, 18,
19 and 28; opengwas/ogquery#51).
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from typing import Any

from ogquery.associations.record import Associations
from ogquery.cli.across import Emit, Target
from ogquery.cli.common import Refused, UsageError
from ogquery.cli.inputs import read_identifiers
from ogquery.facade import HybridStoreQuery, RaggedStoreQuery, StoreQuery
from ogquery.render import ASSOCIATION_COLUMNS, write_diagnostics

#: The columns the resolver writes `.` in when a Store lacks the value.
DOT_MISSING = frozenset({"eaf", "n", "r2_pred", "effective_n", "rsid"})
#: What `StoreRelease.query` returns, by layout.
Query = StoreQuery | RaggedStoreQuery | HybridStoreQuery


def add_inputs(
    parser: argparse.ArgumentParser, name: str, headers: Sequence[str], noun: str,
    *, column: bool = True,
) -> None:
    """The positional `name` list and its `--NAME-from FILE` (`-` is stdin) and `--column`."""
    parser.add_argument(name, nargs="*", help=f"the {noun}, space-separated")
    add_from(parser, name, headers, noun)
    if column:
        parser.add_argument("--column", help=f"--{name}-from's column, if its header names none")


def add_from(
    parser: argparse.ArgumentParser, name: str, headers: Sequence[str], noun: str
) -> None:
    """`--NAME-from FILE`: `-` is stdin."""
    parser.add_argument(
        f"--{name}-from", metavar="FILE", dest=f"{name}_file",
        help=f"read the {noun} from FILE, or `-` for stdin: one per line, or a TSV or CSV whose "
        f"column is found from its header ({', '.join(headers)})",
    )  # fmt: skip


def add_observed_only(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--observed-only", action="store_true", help="drop imputed associations (ADR 0005, 19)"
    )


def asked(
    arguments: argparse.Namespace, name: str, headers: Sequence[str],
    *, given: Sequence[str] | None = None, required: bool = True, column: bool = True,
) -> list[str]:
    """The identifiers `given` (the positional `name` list if None) and in `--NAME-from`, in that
    order; none at all is a `UsageError` if `required`."""
    found: list[str] = list(getattr(arguments, name) if given is None else given)
    named = getattr(arguments, "column", None) if column else None
    source = getattr(arguments, f"{name}_file")
    if source is not None:
        found += read_identifiers(source, headers, column=named)
    elif named is not None:
        raise UsageError(f"--column names a column of --{name}-from")
    if required and not found:
        raise UsageError(f"give {name} as arguments or with --{name}-from")
    return found


#: What refuses opening a release's query, once `open_release` has read it: a `ValueError`
#: naming a declaration the layout's facade refuses -- a 0.2 release with no Variant Table
#: reader (`VariantTableReaderRequired`), a `sample_size_scope` that is neither scope, or an `n`
#: grid or plane the layout does not keep or its scopes disagree with (spec §6a, §8). A
#: `KeyError` or `OSError` there is no refusal and is not translated.
QUERY_REFUSALS = (ValueError,)


@contextmanager
def query_of(target: Target) -> Iterator[Query]:
    """The query of `target`'s release, which `ask_each` opened; closed after. A release whose
    query refuses its declarations is `Refused`, naming it (`QUERY_REFUSALS`)."""
    release = target.release
    assert release is not None
    try:
        query = release.query()
    except QUERY_REFUSALS as error:
        raise Refused(f"cannot open {target.store.location}: {error}") from error
    with closing(query):
        yield query


def association_rows(
    query: Query, found: Associations, store_id: str
) -> Iterator[dict[str, Any]]:
    """`found`'s rows under `ASSOCIATION_COLUMNS`: what the library resolves, its `.` for a
    value the Store lacks as None, and `p` from `log10_p` (`ogquery.render`)."""
    if not found.count:
        return
    for row in query.resolve(found, include_variant_info=True):
        # `.` is the resolver's marker for a value a Store lacks, in these columns alone
        cells = {key: (None if key in DOT_MISSING and value == "." else value)
                 for key, value in row.items()}  # fmt: skip
        if cells["analysis_label"] == "":  # the Analyses table's own marker: no label
            cells["analysis_label"] = None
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


def unheld(query: Query, identifiers: Sequence[str]) -> list[str]:
    """The `identifiers` the Store holds no row for, each asked alone."""
    with warnings.catch_warnings(), library_diagnostics_silenced():
        warnings.simplefilter("ignore")
        return [i for i in identifiers if not query.variants([i])]


def plain_absences(missing: Sequence[str], misses: Sequence[Any]) -> list[str]:
    """The `missing` identifiers that carry no `VariantMiss`: the ones `write_diagnostics` is
    given as `absent`."""
    with_reason = {miss.identifier for miss in misses}
    return [i for i in missing if i not in with_reason]


def write_associations(
    arguments: argparse.Namespace,
    target: Target,
    query: Query,
    found: Associations,
    emit: Emit,
    identifiers: Sequence[str] = (),
) -> list[str]:
    """Print `found`, `target`'s answer, as the association table through `emit`, its misses
    and aliases on stderr, and return the `identifiers` the Store missed."""
    assert target.release is not None
    store_id = target.release.manifest.store_id
    emit(ASSOCIATION_COLUMNS, association_rows(query, found, store_id))
    missing = unheld(query, identifiers)
    write_diagnostics(
        sys.stderr, found.misses, found.aliases, format=arguments.format,
        absent=plain_absences(missing, found.misses), store_id=store_id,
    )  # fmt: skip
    return missing
