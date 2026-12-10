"""The `ogquery` command line: a thin layer over the library (ADR 0005; opengwas/ogquery#48).

Each verb is a module exposing `add_parser(commands)`, which adds and returns its parser, and
`run(arguments) -> int`, listed once in `VERBS`; a new verb is a module and a line there. Every
answer is printed by `ogquery.render`.

`main` is the one place a failure becomes an exit code (ADR 0005, decisions 27 and 28, as
amended): `ogquery.render`'s `ANSWERED` (0), `NOTHING_FOUND` (1), `USAGE_ERROR` (2, argparse's
own, and a verb's `UsageError`) and `REFUSED` (3: a refusal of the library's, `REFUSALS`, or the
command line's own, `Refused`), each refusal one stderr line naming the problem and the fix, with
no traceback. Anything else is a bug: one stderr line saying so and `INTERNAL_ERROR`, with its
traceback under `--debug`.

It uses `argparse`, so a Clean Install still needs only numpy, zarr and numcodecs (ADR 0005,
decision 31).
"""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Sequence

from ogquery.analyses import UnknownAnalysisError
from ogquery.cli import info, ld, top_hits
from ogquery.cli.common import Refused, UsageError, example
from ogquery.clumped_top_hits import ClumpUnavailable
from ogquery.format import CpraNormalFormMismatch
from ogquery.identity import VariantNormalisationError
from ogquery.ld.format import InputError, Refusal
from ogquery.opening import GenotypeExtraMissing, HttpExtraMissing
from ogquery.render import REFUSED, USAGE_ERROR, write_error
from ogquery.top_hits import MalformedClumps, UnstoredThresholdError

#: Every verb, in the order `--help` lists them.
VERBS = (info, top_hits, ld)

#: What the library refuses a request with: each exits `REFUSED`. They share no base class.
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
)
#: The exit code of a bug, which is none of ADR 0005's: sysexits' EX_SOFTWARE.
INTERNAL_ERROR = 70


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
        status: int = arguments.run(arguments)
    except UsageError as error:
        print(f"ogquery {arguments.command}: error: {error}", file=sys.stderr)
        return USAGE_ERROR
    except REFUSALS as error:
        write_error(sys.stderr, str(error), format=format_)
        return REFUSED
    except Exception as error:  # a bug: no refusal the library or the command line names
        if arguments.debug:
            traceback.print_exc()
        print(
            f"ogquery: a bug, not a refusal: {type(error).__name__}: {error}. Rerun with "
            "`ogquery --debug ...` for its traceback, and report it at "
            "https://github.com/opengwas/ogquery/issues",
            file=sys.stderr,
        )
        return INTERNAL_ERROR
    return status
