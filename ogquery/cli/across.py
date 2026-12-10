"""Asking several GWAS Stores in one call: the one driver every verb that takes several Stores
runs through (ADR 0005, decisions 5-7 and the amendment; opengwas/ogquery#54).

`ask_each` asks the Stores `arguments.stores` names (`ogquery.cli.common.resolve_store`), one at
a time, in order, and prints each Store's rows as it answers it, under one header. It owns what
asking several Stores adds to a verb:

- a `store_id` column, first unless the verb's columns hold one, from each Store's manifest;
- skipping or refusing a Store that cannot answer, by its layout or for what it lacks (a Rho
  Matrix, stored Clumps): named with `-s`, it is refused by name; listed by the catalogue, it
  is skipped, one stderr line naming the Stores skipped and why, before any Store is asked.
  Where no Store can answer, the call is refused;
- finding the Store that holds each Analysis asked for (`gwas`, `lookup`, `rho`, and
  `top-hits` with Analyses named): one held by several Stores is refused, naming them, and
  `OGS-…:analysis_id` picks one, by its catalogue ID or its manifest's (decision 7);
- progress, `OGS-00012 (3/15)`, on stderr when it is a terminal;
- the exit code: `NOTHING_FOUND` only when every identifier missed in every Store.

A verb gives `ask` what it asks one Store: it is called with a `Target` and an `Emit`, prints
the Store's rows through `emit` and its misses on stderr, and returns the identifiers that Store
missed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ogquery.analyses import AnalysesIndex, UnknownAnalysisError
from ogquery.catalog import is_gwas_id
from ogquery.cli.common import NamedStore, Refused, open_gwas, require_kind
from ogquery.enums import PrimaryStorageLayout
from ogquery.release import StoreRelease
from ogquery.render import ANSWERED, NOTHING_FOUND, RowStream, is_terminal, write_error

#: Prints rows under columns: the columns a verb gives first fix the call's header.
Emit = Callable[[Sequence[str], Iterable[Mapping[str, Any]]], None]


@dataclass(frozen=True)
class Target:
    """One Store a call asks: how it was named, its release (None where the verb reads it
    itself), and the Analyses asked of it where they were found in it."""

    store: NamedStore
    release: StoreRelease | None
    analyses: tuple[str, ...] = ()


def ask_each(
    arguments: argparse.Namespace,
    verb: str,
    ask: Callable[[Target, Emit], Collection[str]],
    *,
    layouts: Collection[PrimaryStorageLayout] | None = None,
    cannot: Callable[[Target], str | None] | None = None,
    fix: str = "",
    identifiers: Sequence[str] = (),
    analyses: Sequence[str] | None = None,
    one_store: bool = False,
    read: bool = True,
) -> int:
    """Ask each Store of `arguments.stores` with `ask` (module docstring), and return the exit
    code. `verb` names the verb in a refusal and the skip line; `layouts` are the layouts that
    answer it (any if None); `cannot` says what else a Store lacks to answer it ("no Rho
    Matrix"), None where it lacks nothing, and `fix` what to do instead, for the refusal of a
    Store `-s` named. `identifiers` are what is asked of every Store, for the exit code.
    `analyses` asks each Analysis of the one Store that holds it, and the Stores that hold none
    are not asked; `one_store` refuses a call that would ask more than one Store. `read=False`
    leaves opening each Store to `ask` (`Target.release` is None), and checks nothing of it."""
    skipped: list[str] = []
    targets = _by_layout(arguments, verb, layouts, skipped) if read else [
        Target(store, None) for store in arguments.stores
    ]  # fmt: skip
    if targets and analyses is not None:
        targets = _holders(targets, analyses)
    if cannot is not None:
        targets = _able(arguments, targets, cannot, fix, skipped)
    answers = " or ".join(sorted(_layout(layout) for layout in layouts or ()))
    which = f", which answers a {answers} Store" if layouts is not None else ""
    if skipped:
        stores = "1 Store" if len(skipped) == 1 else f"{len(skipped)} Stores"
        write_error(
            sys.stderr, f"skipped {stores} that cannot answer {verb}{which}: " + ", ".join(skipped),
            format=arguments.format, error="skipped",
        )  # fmt: skip
    if not targets:
        why = f"; it answers a {answers} Store" if skipped and layouts is not None else ""
        raise Refused(f"no Store asked can answer {verb}{why}: name one with -s")
    if one_store and len(targets) > 1:
        raise Refused(
            f"{verb} answers within one Store, and this call asks "
            f"{', '.join(target.store.name for target in targets)}: name one with -s, or the "
            "Analyses as OGS-…:analysis_id of one Store"
        )
    stream: RowStream | None = None
    progress = len(targets) > 1 and is_terminal(sys.stderr)
    missed_everywhere = set(identifiers)
    for i, target in enumerate(targets, 1):
        if progress:
            sys.stderr.write(f"ogquery: {target.store.name} ({i}/{len(targets)})\n")
            sys.stderr.flush()
        store_id = None if target.release is None else target.release.manifest.store_id

        def emit(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
            nonlocal stream
            if stream is None:
                header = columns if "store_id" in columns else ("store_id", *columns)
                stream = RowStream(
                    sys.stdout, header, format=arguments.format, terminal=is_terminal(sys.stdout)
                )
            stream.write(
                row if "store_id" in row else {"store_id": store_id, **row}  # noqa: B023
                for row in rows
            )

        missed_everywhere &= set(ask(target, emit))
        sys.stdout.flush()
    if stream is not None:
        stream.close()
    return NOTHING_FOUND if identifiers and missed_everywhere == set(identifiers) else ANSWERED


def _layout(layout: PrimaryStorageLayout) -> str:
    return layout.value.capitalize()


def _by_layout(
    arguments: argparse.Namespace,
    verb: str,
    layouts: Collection[PrimaryStorageLayout] | None,
    skipped: list[str],
) -> list[Target]:
    """Each Store asked, opened, less those whose layout is not in `layouts`: refused by name
    where `-s` named it, and added to `skipped` where the catalogue listed it."""
    answers = " or ".join(sorted(_layout(layout) for layout in layouts or ()))
    targets: list[Target] = []
    for store in arguments.stores:
        require_kind(verb.split()[0], store.location, "gwas")
        release = open_gwas(store.location)
        layout = release.manifest.primary_layout
        if layouts is None or layout in layouts:
            targets.append(Target(store, release))
        elif arguments.named:
            raise Refused(f"{verb} answers a {answers} Store, and {store.location} is "
                          f"{_layout(layout)}")  # fmt: skip
        else:
            skipped.append(f"{store.name} ({_layout(layout)})")
    return targets


def _able(
    arguments: argparse.Namespace,
    targets: list[Target],
    cannot: Callable[[Target], str | None],
    fix: str,
    skipped: list[str],
) -> list[Target]:
    """`targets` less those `cannot` names a lack of: refused by name where `-s` named them,
    and added to `skipped` where the catalogue listed them."""
    able = []
    for target in targets:
        lack = cannot(target)
        if lack is None:
            able.append(target)
        elif arguments.named:
            from ogquery.cli.answers import query_of  # it imports this module

            with query_of(target):  # a Store that cannot be opened is refused for that first
                pass
            raise Refused(f"{target.store.location} holds {lack}" + (f": {fix}" if fix else ""))
        else:
            skipped.append(f"{target.store.name} ({lack})")
    return able


def _holders(targets: list[Target], analyses: Sequence[str]) -> list[Target]:
    """The Stores of `targets` that hold the `analyses`, in order, each with the Analyses it
    holds. One held by several is refused, naming them; `OGS-…:analysis_id` looks in that Store
    alone. One held by none is refused, as the library refuses it where one Store is asked."""
    held = {
        id(target): AnalysesIndex(
            target.release.path, table=target.release.analyses_path
        )  # fmt: skip
        for target in targets
        if target.release is not None
    }
    asked: dict[int, list[str]] = {id(target): [] for target in targets}
    for name in analyses:
        prefix, colon, analysis = name.partition(":")
        candidates = targets
        if colon and is_gwas_id(prefix):  # the Store's catalogue ID, or its manifest's
            candidates = [target for target in targets if prefix in _ids(target)]
            if not candidates:
                raise Refused(
                    f"{name}: {prefix} is not among the Stores asked "
                    f"({', '.join(target.store.name for target in targets)})"
                )
        else:
            analysis = name
        holders = [
            target for target in candidates if held[id(target)].by_id(analysis) is not None
        ]
        if len(holders) > 1:
            qualified = next((i for i in _ids(holders[0]) if is_gwas_id(i)), "OGS-…")
            raise Refused(
                f"{analysis} is held by several Stores, "
                f"{', '.join(target.store.name for target in holders)}: name one as "
                f"{qualified}:{analysis}, or the Store with -s"
            )
        if not holders and len(candidates) == 1:  # the library's own refusal, as one Store's
            raise UnknownAnalysisError(analysis)
        if not holders:
            raise Refused(
                f"no Store asked holds the Analysis {analysis}: find it with "
                f"`ogquery analyses {analysis}`"
            )
        asked[id(holders[0])].append(analysis)
    return [
        Target(target.store, target.release, tuple(asked[id(target)]))
        for target in targets
        if asked[id(target)]
    ]


def _ids(target: Target) -> tuple[str, ...]:
    """The IDs `target` goes by: its catalogue ID, and its manifest's `store_id`."""
    assert target.release is not None
    return tuple(i for i in (target.store.catalog_id, target.release.manifest.store_id) if i)
