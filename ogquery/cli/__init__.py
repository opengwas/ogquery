"""The `ogquery` command line: a thin layer over the library (ADR 0005; opengwas/ogquery#48).

Each verb is a module exposing `add_parser(commands)`, which adds and returns its parser, and
`run(arguments) -> int`, listed once in `VERBS`; a new verb is a module and a line there. Every
answer is printed by `ogquery.render`.

`main` is the one place a failure becomes an exit code (ADR 0005, decisions 27 and 28, as
amended): `ogquery.render`'s `ANSWERED` (0), `NOTHING_FOUND` (1), `USAGE_ERROR` (2, argparse's
own, and a verb's `UsageError`) and `REFUSED` (3: a refusal of the library's, `REFUSALS`, or the
command line's own, `Refused`), each refusal one stderr line naming the problem and the fix, with
no traceback. Anything else is a bug: one stderr line saying so (JSON under `--format json`) and
`INTERNAL_ERROR` (70), with its traceback under `--debug`. A stdout closed early, as by `| head`,
ends quietly with `ANSWERED`.

It uses `argparse`, so a Clean Install still needs only numpy, zarr and numcodecs (ADR 0005,
decision 31).
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from collections.abc import Sequence

from ogquery.analyses import UnknownAnalysisError
from ogquery.associations import MissingSampleSize
from ogquery.catalog import CatalogRefusal
from ogquery.cli import (
    analyses,
    catalog,
    cis,
    clump,
    gwas,
    info,
    ld,
    lookup,
    phewas,
    proxies,
    region,
    rho,
    stores,
    top_hits,
    variants,
)
from ogquery.cli.common import Refused, UsageError, example, resolve_store
from ogquery.clumped_top_hits import ClumpUnavailable
from ogquery.csr import UnheldSequencePair
from ogquery.encoding.codec import InvalidSampleSizeCode
from ogquery.format import CpraNormalFormMismatch
from ogquery.identity import VariantNormalisationError
from ogquery.indexed import IndexedSubsetError
from ogquery.ld.format import InputError, Refusal
from ogquery.opening import GenotypeExtraMissing, HttpExtraMissing
from ogquery.render import ANSWERED, INTERNAL_ERROR, REFUSED, USAGE_ERROR, write_error
from ogquery.rho import OverflowOnlyAnalysisError
from ogquery.top_hits import MalformedClumps, UnstoredThresholdError

#: Every verb, in the order `--help` lists them.
VERBS = (
    stores, catalog, info, analyses, variants, phewas, region, gwas, lookup, top_hits, cis, rho,
    clump, proxies, ld,
)

#: What the library refuses a request with: each exits `REFUSED`. They share no base class.
#: `MissingSampleSize` is a returned imputed row whose Analysis records no usable reference N,
#: `InvalidSampleSizeCode` a returned row whose stored N code is 0 (spec §6a), and
#: `UnheldSequencePair` a Hybrid's by-variant row its Overflow sequence lacks (spec §11): each
#: is raised before any row of its Store is printed.
REFUSALS: tuple[type[Exception], ...] = (
    Refused,
    Refusal,
    InputError,
    VariantNormalisationError,
    GenotypeExtraMissing,
    HttpExtraMissing,
    UnknownAnalysisError,
    UnstoredThresholdError,
    ClumpUnavailable,
    MalformedClumps,
    CpraNormalFormMismatch,
    CatalogRefusal,
    IndexedSubsetError,
    OverflowOnlyAnalysisError,
    MissingSampleSize,
    InvalidSampleSizeCode,
    UnheldSequencePair,
)

#: The fix a library refusal's own message cannot name, because it is the command line's
#: (ADR 0005, decision 27).
FIXES: dict[type[Exception], str] = {
    UnknownAnalysisError: "list them with `ogquery analyses -s STORE`",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ogquery", description="Query OpenGWAS Stores.",
        epilog=example("ogquery info -s /data/opengwasdb/stores-0.4.0/OGS-00009/store.opengwasdb"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    parser.add_argument(
        "--debug", action="store_true", help="show a bug's traceback (before the verb)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for verb in VERBS:
        verb.add_parser(commands).set_defaults(run=verb.run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run `ogquery` with `argv` (the process's arguments if None), and return its exit code.
    argparse's own usage errors exit 2 through `SystemExit`, as `--help` exits 0."""
    arguments = _parser().parse_args(argv)
    format_ = getattr(arguments, "format", None)
    try:
        resolve_store(arguments)
        status: int = arguments.run(arguments)
    except UsageError as error:
        print(f"ogquery {arguments.command}: error: {error}", file=sys.stderr)
        return USAGE_ERROR
    except REFUSALS as error:
        fix = FIXES.get(type(error))
        write_error(sys.stderr, str(error) + (f"; {fix}" if fix else ""), format=format_)
        return REFUSED
    except BrokenPipeError:  # stdout closed early, as by `| head`: the reader has what it wanted
        _quiet_stdout()
        return ANSWERED
    except Exception as error:  # a bug: no refusal the library or the command line names
        if arguments.debug:
            traceback.print_exc()
        write_error(
            sys.stderr,
            f"a bug, not a refusal: {type(error).__name__}: {error}. Rerun with "
            "`ogquery --debug ...` for its traceback, and report it at "
            "https://github.com/opengwas/ogquery/issues",
            format=format_,
            error="bug",
        )
        return INTERNAL_ERROR
    return status


def _quiet_stdout() -> None:
    """Point stdout at the null device, so the interpreter's own flush at exit does not raise
    `BrokenPipeError` again (the recipe in Python's `signal` documentation)."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError):  # a stream with no file descriptor (`io.UnsupportedOperation`)
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 -- open until exit
