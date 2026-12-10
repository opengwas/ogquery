"""`ogquery rho -s STORE [ANALYSIS...] [--row ANALYSIS] [--square]`: Rho for pairs, one
Analysis's row, or the matrix (ADR 0005, decisions 3 and 26; opengwas/ogquery#51).

Rho is within one Store: the one `-s` names, or the one that holds the Analyses asked
(`ogquery.cli.across`). Pairs, and a row, print `store_id, a, b, rho, support` (`rho`,
`rho_row`'s `n_null`); `--square` the labelled matrix of `rho_matrix` over the Analyses named,
or all of them. A Ragged Store, and a Dense or Hybrid Store with no Rho Matrix, are refused by
name where `-s` named them, and skipped where the catalogue lists them, before any Store is
asked: an empty answer would read as no Rho.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from typing import Any

from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.answers import add_inputs, asked, query_of
from ogquery.cli.common import UsageError, add_format, add_store, example
from ogquery.cli.inputs import ANALYSIS_HEADERS
from ogquery.enums import PrimaryStorageLayout
from ogquery.facade import HybridStoreQuery, StoreQuery

PAIR_COLUMNS = ("a", "b", "rho", "support")


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "rho", help="Rho for pairs, one Analysis's row, or the matrix (Dense or Hybrid)",
        epilog=example(
            "ogquery rho -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb "
            "ukb-b-19953 ukb-b-4650"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser, several=True)
    add_inputs(parser, "analyses", ANALYSIS_HEADERS, "analysis_ids: every pair among them")
    parser.add_argument("--row", metavar="ID", help="one Analysis's Rho with every other")
    parser.add_argument(
        "--matrix", action="store_true",
        help="every pair among the analyses named, or all of them, one row each, from the matrix",
    )
    parser.add_argument(
        "--square", action="store_true",
        help="the labelled matrix over the analyses named, or all of them",
    )  # fmt: skip
    add_format(parser)
    return parser


def run(arguments: argparse.Namespace) -> int:
    ids = asked(arguments, "analyses", ANALYSIS_HEADERS, required=False)
    modes = [arguments.row is not None, arguments.matrix, arguments.square]
    if sum(modes) > 1:
        raise UsageError("--row, --matrix and --square are one mode each: give one")
    if arguments.row is not None and ids:
        raise UsageError("--row takes no other analyses")
    if not (ids or any(modes)):
        raise UsageError("give analyses (two or more), --row ID, --matrix or --square")
    if len(ids) == 1 and not (arguments.square or arguments.matrix):
        raise UsageError("a pair needs two analyses: give another, or use --row ID")
    layouts = {PrimaryStorageLayout.DENSE, PrimaryStorageLayout.HYBRID}
    named = [arguments.row] if arguments.row is not None else ids
    return ask_each(
        arguments, "rho", lambda target, emit: _ask(arguments, target, emit), layouts=layouts,
        cannot=_no_rho, analyses=named or None, one_store=True,
    )  # fmt: skip


def _no_rho(target: Target) -> str | None:
    """What a Dense or Hybrid Store lacks to answer Rho: a Rho Matrix (an empty answer would
    read as no Rho)."""
    with query_of(target) as query:
        assert isinstance(query, StoreQuery | HybridStoreQuery)
        return None if query.rho_reader() is not None else "no Rho Matrix"


def _ask(arguments: argparse.Namespace, target: Target, emit: Emit) -> list[str]:
    """Print the Rho `arguments` ask of the one Store `target` through `emit`."""
    ids = list(target.analyses)
    with query_of(target) as query:
        assert isinstance(query, StoreQuery | HybridStoreQuery)
        columns: tuple[str, ...] = PAIR_COLUMNS
        rows: Iterator[dict[str, Any]]
        if arguments.square or arguments.matrix:
            answer = query.rho_matrix(ids or None)
            labels = [str(x) for x in answer["analysis_id"]]
            if arguments.square:
                columns = ("analysis_id", *labels)
                rows = (
                    {"analysis_id": label, **dict(zip(labels, answer["rho"][i], strict=True))}
                    for i, label in enumerate(labels)
                )
            else:  # one row per pair, as `rho` gives them, read from the matrix
                rows = (
                    {"a": a, "b": b, "rho": answer["rho"][i][j], "support": answer["n_null"][i][j]}
                    for i, a in enumerate(labels)
                    for j, b in enumerate(labels)
                    if i < j
                )
        elif arguments.row is not None:
            answer = query.rho_row(ids[0])
            rows = (
                {"a": ids[0], "b": b, "rho": r, "support": n}
                for b, r, n in zip(
                    answer["analysis_id"], answer["rho"], answer["n_null"], strict=True
                )
            )
        else:
            answer = query.rho(*ids)
            rows = (
                {"a": a, "b": b, "rho": r, "support": n}
                for a, b, r, n in zip(
                    answer["analysis_id_a"], answer["analysis_id_b"], answer["rho"],
                    answer["n_null"], strict=True,
                )
            )
        emit(columns, rows)
    return []
