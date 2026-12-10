"""What every verb of the command line shares: its refusals, naming and opening a store, and the
options every answer is printed with (ADR 0005; opengwas/ogquery#48).

A verb raises `Refused` for what it refuses itself, and `UsageError` for arguments that do not go
together; `ogquery.cli.main` turns each into its exit code and one stderr line.

A store is named by its path, or by a catalogue ID (`OGS-…`, `OGL-…`) looked up in the catalogue
of the root `--root` or `OGQUERY_ROOT` gives, or, for an LD verb, by `--ancestry` (ADR 0005,
decisions 4 and 5 and the amendment; opengwas/ogquery#52). `add_store` adds the options, and
`resolve_store`, which `main` calls before every verb, replaces an ID by the location it names:
a verb reads `arguments.store` as a location either way, and `arguments.store_id` is the ID, or
None for a path. A verb that asks several GWAS Stores (`add_store(..., several=True)`) reads
`arguments.stores` instead: each `-s` in turn, or with none every served GWAS Store in the
catalogue (decisions 5 and 6; opengwas/ogquery#54). The catalogue is read through
`ogquery.catalog.reader`, imported only when one is, so a store named by its path loads no
`sqlite3` (decision 32).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import ogquery.ld
from ogquery.catalog import GWAS, IEU_ROOT, ROOT_VARIABLE, CatalogRefusal, is_catalog_id
from ogquery.encoding.plan import UnsupportedEncoding
from ogquery.format import UnsupportedFormatVersion
from ogquery.guard import ReleaseIdUnknown
from ogquery.ld.format import InputError
from ogquery.opening import is_http
from ogquery.release import StoreRelease, open_release
from ogquery.render import FORMATS
from ogquery.rsid_index import MalformedRsidIndex

if TYPE_CHECKING:
    from ogquery.catalog.reader import Catalog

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


@dataclass(frozen=True)
class NamedStore:
    """A Store a call asks: its location, and the catalogue ID it was named by or listed under
    (None for a path)."""

    location: str
    catalog_id: str | None = None

    @property
    def name(self) -> str:
        """How a refusal, the skip line and progress name it: its ID, or else its path."""
        return self.catalog_id or self.location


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


def add_root(parser: argparse.ArgumentParser) -> None:
    """`--root ROOT`: the Artifact Root whose catalogue is read (ADR 0005, decision 4)."""
    parser.add_argument(
        "--root", metavar="ROOT",
        help=f"the Artifact Root whose catalogue names stores by ID; ${ROOT_VARIABLE} if not "
        f"given (on IEU hosts {IEU_ROOT})",
    )  # fmt: skip


def add_store(
    parser: argparse.ArgumentParser,
    *,
    ancestry: bool = False,
    required: bool = True,
    several: bool = False,
) -> None:
    """`-s/--store STORE`, a path or a catalogue ID, and `--root` (ADR 0005, decisions 4 and 5).
    An LD verb passes `ancestry`, adding `--ancestry CODE`, which names the catalogue's LD Store
    for that ancestry where `-s` is not given (the amendment); a verb `-s` filters passes
    `required=False`. A verb that asks several Stores passes `several`: `-s` may be repeated,
    and without it the verb asks every served GWAS Store in the catalogue, or, with
    `required=False`, none (decisions 5 and 6)."""
    if several:
        parser.add_argument(
            "-s", "--store", action="append", metavar="STORE",
            help="a store: a GWAS Store's directory or a catalogue ID (OGS-…); repeat for "
            "several" + ("; without it, every served GWAS Store in the catalogue" * required),
        )  # fmt: skip
        parser.set_defaults(every_store=required)
        add_root(parser)
        return
    parser.add_argument(
        "-s", "--store", required=required and not ancestry, metavar="STORE",
        help="the store: a GWAS Store's directory, an LD Store's path or http(s) URL, a "
        "Genotype Store's path, or a catalogue ID (OGS-…, OGL-…)",
    )  # fmt: skip
    add_root(parser)
    if ancestry:
        parser.add_argument(
            "--ancestry", dest="ld_ancestry", metavar="CODE",
            help="without -s, the catalogue's LD Store for this ancestry (e.g. EUR)",
        )  # fmt: skip


def root_of(arguments: argparse.Namespace) -> str | None:
    """The root `--root` gives, or else `OGQUERY_ROOT`; None with neither."""
    root: str | None = getattr(arguments, "root", None) or os.environ.get(ROOT_VARIABLE)
    return root or None


def open_catalog(arguments: argparse.Namespace, needs: str) -> Catalog:
    """The catalogue of `arguments`' root, or `Refused` saying how to give one, after `needs`,
    which says what needs it."""
    root = root_of(arguments)
    if root is None:
        raise Refused(
            f"{needs}, and no root is given: pass --root ROOT or set "
            f"{ROOT_VARIABLE} (on IEU hosts {IEU_ROOT})"
        )
    from ogquery.catalog.reader import Catalog  # loads sqlite3: only when a catalogue is read

    return Catalog(root)


def resolve_store(arguments: argparse.Namespace) -> None:
    """Replace a store named by a catalogue ID, or by `--ancestry`, with the location it names,
    keeping the ID in `arguments.store_id` (None for a path). A verb without `-s` is left alone.
    An ID with no root, or one the catalogue does not hold, is refused; so is an LD verb with
    neither `-s` nor `--ancestry`, and `--ancestry` that names no one LD Store."""
    if not hasattr(arguments, "store"):
        return
    if hasattr(arguments, "every_store"):
        _resolve_several(arguments)
        return
    arguments.store_id = None
    named: str | None = arguments.store
    ancestry: str | None = getattr(arguments, "ld_ancestry", None)
    if named is not None and ancestry is not None:
        raise UsageError("give -s or --ancestry, not both")
    if named is None:
        if not hasattr(arguments, "ld_ancestry"):
            return
        if ancestry is None:
            raise Refused(
                "name the LD Store: -s PATH, -s OGL-…, or --ancestry CODE for the catalogue's "
                "LD Store for that ancestry"
            )
        with open_catalog(
            arguments, f"--ancestry {ancestry} picks an LD Store from a catalogue"
        ) as catalog:
            ld_id = catalog.ld_store_for(ancestry)
            arguments.store = catalog.location(ld_id)
        arguments.store_id = ld_id
        return
    if not is_catalog_id(named):
        if (location := _labelled(arguments, named)) is not None:
            arguments.store, arguments.store_id = location, named
        return
    with open_catalog(arguments, f"{named} is a catalogue ID") as catalog:
        arguments.store = catalog.location(named)
    arguments.store_id = named


def _labelled(arguments: argparse.Namespace, named: str) -> str | None:
    """Where the LD Store labelled `named` is, in a catalogue built without the registry; None
    where `named` is a path that exists, or names no such store (#55)."""
    root = root_of(arguments)
    if root is None or is_http(named) or Path(named).exists():
        return None
    from ogquery.catalog.reader import label_location  # an LD Store's label (#55)

    return label_location(root, named)


def _resolve_several(arguments: argparse.Namespace) -> None:
    """`arguments.stores`: each `-s` in turn, an ID replaced by its location; with none, every
    served GWAS Store in the catalogue, in its order (`every_store`), or none. `arguments.named`
    is whether `-s` named them. No `-s` and no root to read a catalogue from is refused."""
    names: list[str] = arguments.store or []
    arguments.named = bool(names)
    arguments.stores = []
    if not names:
        if not arguments.every_store:
            return
        if root_of(arguments) is None:
            raise Refused(
                "no Store is named and no catalogue is given: name a Store with -s PATH or "
                "-s OGS-… (repeat -s for several), or ask every served GWAS Store of a "
                f"catalogue with --root ROOT or {ROOT_VARIABLE} (on IEU hosts {IEU_ROOT})"
            )
        try:
            catalog = open_catalog(arguments, "every served GWAS Store is asked")
        except CatalogRefusal as error:
            raise Refused(
                f"{error}; or name a Store with -s PATH (repeat -s for several)"
            ) from error
        with catalog:
            arguments.stores = [
                NamedStore(catalog.location(row["id"]), row["id"])
                for row in catalog.resources(kind=GWAS)
            ]
        return
    ids = [name for name in names if is_catalog_id(name)]
    located: dict[str, str] = {}
    if ids:
        with open_catalog(arguments, f"{ids[0]} is a catalogue ID") as catalog:
            located = {name: catalog.location(name) for name in ids}
    arguments.stores = [
        NamedStore(located[name], name) if name in located
        else NamedStore(_labelled(arguments, name) or name)
        for name in names
    ]  # fmt: skip


def add_format(parser: argparse.ArgumentParser) -> None:
    """`--format table|tsv|json` (ADR 0005, decision 16)."""
    parser.add_argument(
        "--format", choices=FORMATS, default=None,
        help="table on a terminal and tsv through a pipe unless given; json is JSON Lines",
    )  # fmt: skip


def example(*lines: str) -> str:
    """A `--help` epilog: the worked example every `--help` ends with (ADR 0005, decision 29)."""
    return "Example:\n" + "\n".join(f"  {line}" for line in lines)
