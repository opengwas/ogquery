"""What every verb of the command line shares: its refusals, naming and opening a store, and the
options every answer is printed with (ADR 0005; opengwas/ogquery#48).

A verb raises `Refused` for what it refuses itself, and `UsageError` for arguments that do not go
together; `ogquery.cli.main` turns each into its exit code and one stderr line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import ogquery.ld
from ogquery.encoding.plan import UnsupportedEncoding
from ogquery.format import UnsupportedFormatVersion
from ogquery.guard import ReleaseIdUnknown
from ogquery.ld.format import InputError
from ogquery.opening import is_http
from ogquery.release import StoreRelease, open_release
from ogquery.render import FORMATS
from ogquery.rsid_index import MalformedRsidIndex

#: The two kinds a store named on the command line is: a GWAS Store, or an LD Store (which
#: includes a Genotype Store, read through the same `LDStore`).
StoreKind = Literal["gwas", "ld"]
#: How each kind is named in a refusal.
KIND_NAMES: dict[StoreKind, str] = {"gwas": "a GWAS Store", "ld": "an LD Store or a Genotype Store"}

#: What refuses `open_release`: a path the system cannot open (`OSError`, `MissingRsidIndex`
#: among them), a manifest that is not JSON, a format this build cannot read
#: (`UnsupportedFormatVersion`, and its `UnsupportedCpraNormalForm` and
#: `MalformedDbsnpProvenance`), a manifest with no `encoding` block (`UnsupportedEncoding`), a
#: release whose identity cannot be read (`ReleaseIdUnknown`) and a malformed rsid index
#: (`MalformedRsidIndex`). Caught around `open_release` alone; anything else is a bug.
OPENING_REFUSALS = (
    OSError,
    json.JSONDecodeError,
    UnsupportedFormatVersion,
    UnsupportedEncoding,
    ReleaseIdUnknown,
    MalformedRsidIndex,
)


class Refused(Exception):
    """A request the command line refuses itself, with the one line that names the problem and
    the fix: exit 3, as the library's refusals."""


class UsageError(Exception):
    """Arguments that do not go together, which argparse cannot say: exit 2."""


def store_kind(location: str) -> StoreKind | None:
    """Which kind of store `location` is: a local directory holding a `manifest.json` is a GWAS
    Store, and an http(s) URL or one holding a `zarr.json` an LD Store (or a Genotype Store).
    None where it is neither, or the system cannot look, which the store's opener then refuses,
    naming why."""
    if is_http(location):
        return "ld"
    try:
        if (Path(location) / "manifest.json").is_file():
            return "gwas"
        if (Path(location) / "zarr.json").is_file():
            return "ld"
    except OSError:  # a path the system cannot open (a name too long)
        pass
    return None


def require_kind(verb: str, location: str, kind: StoreKind) -> None:
    """Refuse `verb` by name when the store at `location` is of another kind than the one it
    answers. A location that is no store is left to the opener to refuse."""
    found = store_kind(location)
    if found is not None and found != kind:
        raise Refused(
            f"{verb} answers {KIND_NAMES[kind]}, and {location} is {KIND_NAMES[found]}: "
            f"name {KIND_NAMES[kind]}"
        )


def open_ld(location: str) -> ogquery.ld.LDStore:
    """The LD Store or Genotype Store at `location`, or an `InputError` naming it when the system
    cannot open it."""
    try:
        return ogquery.ld.open(location)
    except OSError as error:  # the file system's, or an http(s) connection's (aiohttp's)
        raise InputError(f"cannot open {location}: {error}") from error


def open_gwas(location: str) -> StoreRelease:
    """The GWAS Store Release at `location`, or `Refused` naming it when it cannot be opened."""
    try:
        return open_release(location)
    except OPENING_REFUSALS as error:
        raise Refused(f"cannot open {location}: {error}") from error


def add_store(parser: argparse.ArgumentParser) -> None:
    """`-s/--store PATH` (ADR 0005, decision 5)."""
    parser.add_argument(
        "-s", "--store", required=True, metavar="PATH",
        help="the store: a GWAS Store's directory, an LD Store's path or http(s) URL, or a "
        "Genotype Store's path",
    )  # fmt: skip


def add_format(parser: argparse.ArgumentParser) -> None:
    """`--format table|tsv|json` (ADR 0005, decision 16)."""
    parser.add_argument(
        "--format", choices=FORMATS, default=None,
        help="table on a terminal and tsv through a pipe unless given; json is JSON Lines",
    )  # fmt: skip


def example(*lines: str) -> str:
    """A `--help` epilog: the worked example every `--help` ends with (ADR 0005, decision 29)."""
    return "Example:\n" + "\n".join(f"  {line}" for line in lines)
