"""What `ogquery clump`, `proxies` and `ld` take alike: a `--window` in kb or mb, and variants
given as arguments or by `--variants-from` (ADR 0005, decisions 13, 14 and 25;
opengwas/ogquery#49)."""

from __future__ import annotations

import argparse
import re

from ogquery.cli.common import UsageError
from ogquery.cli.inputs import VARIANT_HEADERS, read_identifiers
from ogquery.ld_clump_cli import Hit, Hits, hits_from_keys

_WINDOW = re.compile(r"(\d+(?:\.\d+)?|\.\d+)(kb|mb)", re.IGNORECASE)


def parse_window(text: str) -> float:
    """A `--window`, `500kb` or `8mb`, in kb. A bare number has no unit to be read in, and is a
    `UsageError`, as is anything else that is not a number and `kb` or `mb`."""
    match = _WINDOW.fullmatch(text.strip())
    if match is None:
        raise UsageError(f"--window {text!r} is a number and a unit, kb or mb: 500kb, 8mb")
    return float(match[1]) * (1000 if match[2].lower() == "mb" else 1)


def add_variants(parser: argparse.ArgumentParser) -> None:
    """The variants: `VARIANT...` and `--variants-from FILE` (`-` is stdin), `--column NAME`."""
    parser.add_argument("variants", nargs="*", metavar="VARIANT", help="chrom:pos:allele:allele")
    parser.add_argument(
        "--variants-from", metavar="FILE",
        help="variants from FILE, one per line or a TSV with a cpra column; - is stdin",
    )  # fmt: skip
    parser.add_argument("--column", metavar="NAME", help="the column of FILE that holds them")


def given_hits(arguments: argparse.Namespace) -> Hits[Hit]:
    """The variants given, as arguments then from the file, read as `clump`'s hits are; a
    `UsageError` where none were given."""
    keys = list(arguments.variants)
    where = "the variants given"
    if arguments.variants_from is not None:
        keys += read_identifiers(arguments.variants_from, VARIANT_HEADERS, column=arguments.column)
        where = "stdin" if arguments.variants_from == "-" else arguments.variants_from
    if not keys:
        raise UsageError("name variants: as arguments, or with --variants-from FILE")
    return hits_from_keys(keys, where)
