"""The `ogquery` command line: a thin layer over the library (opengwas/ogquery#42; ADR 0004).

`ogquery ld info STORE` prints every limit a request against an LD Store or a Genotype Store must
respect, and the store's provenance, each read from `LDStore`'s own properties: nothing here
derives a limit. `ld_info` builds the answer; the plain text and `--json` outputs render it.

`ogquery ld clump STORE IN.tsv OUT_PREFIX --r2 R2 --kb KB [--p1 P1 --p2 P2]` clumps a list of hits
with `LDStore.clump` (opengwas/ogquery#43); reading the hits and writing the answer are
`ogquery.ld_clump_cli`'s. A key or a value it refuses exits 2 as a Refusal does.

`ogquery ld proxies STORE IN.tsv OUT_PREFIX --r2 R2 --kb KB` and `ogquery ld matrix STORE IN.tsv
OUT_PREFIX` answer with `LDStore.proxies` and `LDStore.matrix` (opengwas/ogquery#45), through
`ogquery.ld_query_cli` and `ld clump`'s input handling.

It uses `argparse`, so a Clean Install still needs only numpy, zarr and numcodecs. A store that
cannot be opened, a Refusal or an `InputError` exits 2, as opengwasdb's command line does, with the
library's message on stderr; so does a missing `http` or `genotype` extra, whose message names it,
and an `OSError` while opening the store (a path the system cannot open, an unreachable URL).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections.abc import Sequence

import ogquery.ld
from ogquery import top_hits_cli
from ogquery.identity import VariantNormalisationError
from ogquery.ld.format import InputError, Refusal
from ogquery.ld.store.reader import PartnerRowsMissing
from ogquery.ld_clump_cli import clump_hits, read_hits
from ogquery.ld_query_cli import matrix_hits, proxy_hits
from ogquery.opening import GenotypeExtraMissing, HttpExtraMissing

#: The exit status of a request the library refuses, as opengwasdb's command line and argparse's
#: own usage errors use it.
REFUSED = 2
#: Why a store has no `t_partner`: it holds no Partner Rows (every 0.1.0 LD Store).
NO_PARTNER_ROWS = "the store has no Partner Rows"


def ld_info(store: ogquery.ld.LDStore) -> dict[str, object]:
    """What `ogquery ld info` prints of `store`: its limits, its chromosomes, its CPRA normal form
    and its provenance. `t_far_of` holds only the chromosomes whose t_far differs from the
    store's (a masked Genotype Store's, opengwasdb#538).

    A store with no Partner Rows, as every 0.1.0 LD Store, has no `t_partner`: `LDStore.t_partner`
    refuses it with `PartnerRowsMissing`, and its `t_partner` is None with `t_partner_absent`,
    present only then, saying why, so its other limits are still shown. Every other refusal
    propagates."""
    absent: dict[str, object] = {}
    try:
        t_partner: float | None = store.t_partner
    except PartnerRowsMissing:
        t_partner, absent = None, {"t_partner_absent": NO_PARTNER_ROWS}
    t_far = store.t_far
    by_chromosome = {chrom: store.t_far_of(chrom) for chrom in store.chromosomes}
    return {
        "t_partner": t_partner,
        **absent,
        "t_far": t_far,
        "t_far_of": {chrom: own for chrom, own in by_chromosome.items() if own != t_far},
        "near_bp": store.near_bp,
        "far_bp": store.far_bp,
        "chromosomes": list(store.chromosomes),
        "cpra_normal_form": dataclasses.asdict(store.cpra_normal_form),
        "provenance": dict(store.provenance),
    }


def _null_nan(value: object) -> object:
    """`value` with every NaN null, for JSON, which has no NaN."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _null_nan(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_null_nan(item) for item in value]
    return value


def _text(info: dict[str, object]) -> str:
    """`info` as `key: value` lines: an absent `t_partner` as `none (<why>)`, a `t_far_of <chrom>`
    line for each chromosome whose t_far differs, the chromosomes space-separated, the CPRA normal
    form as JSON, and the provenance as indented JSON after its own line."""
    lines = []
    for key, value in info.items():
        if key == "t_partner_absent":
            continue
        if key == "t_partner" and value is None:
            lines.append(f"t_partner: none ({info['t_partner_absent']})")
        elif key == "t_far_of":
            assert isinstance(value, dict)
            lines += [f"t_far_of {chrom}: {own!r}" for chrom, own in value.items()]
        elif key == "chromosomes":
            assert isinstance(value, list)
            lines.append(f"chromosomes: {' '.join(value)}")
        elif key == "cpra_normal_form":
            lines.append(f"cpra_normal_form: {json.dumps(value)}")
        elif key == "provenance":
            lines.append(f"provenance:\n{json.dumps(value, indent=2)}")
        else:
            lines.append(f"{key}: {value!r}" if isinstance(value, float) else f"{key}: {value}")
    return "\n".join(lines)


def _opened(location: str) -> ogquery.ld.LDStore:
    """The store at `location`, or an `InputError` naming it when the system cannot open it, which
    `main` exits 2 with."""
    try:
        return ogquery.ld.open(location)
    except OSError as error:  # the file system's, or an http(s) connection's (aiohttp's)
        raise InputError(f"cannot open {location}: {error}") from error


def _ld_info(arguments: argparse.Namespace) -> int:
    with _opened(arguments.store) as store:
        info = ld_info(store)
    if arguments.json:
        print(json.dumps(_null_nan(info), indent=2, allow_nan=False))
    else:
        print(_text(info))
    return 0


def _ld_clump(arguments: argparse.Namespace) -> int:
    hits = read_hits(arguments.hits)
    with _opened(arguments.store) as store:
        written = clump_hits(
            store, hits, arguments.out_prefix,
            r2=arguments.r2, kb=arguments.kb, p1=arguments.p1, p2=arguments.p2,
        )  # fmt: skip
    print(written.summary(), file=sys.stderr)
    return 0


def _ld_proxies(arguments: argparse.Namespace) -> int:
    hits = read_hits(arguments.hits, ranked=False)
    with _opened(arguments.store) as store:
        written = proxy_hits(store, hits, arguments.out_prefix, r2=arguments.r2, kb=arguments.kb)
    print(written.summary(), file=sys.stderr)
    return 0


def _ld_matrix(arguments: argparse.Namespace) -> int:
    hits = read_hits(arguments.hits, ranked=False)
    with _opened(arguments.store) as store:
        written = matrix_hits(store, hits, arguments.out_prefix)
    print(written.summary(), file=sys.stderr)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ogquery", description="Query OpenGWAS Stores.")
    commands = parser.add_subparsers(dest="command", required=True)
    ld = commands.add_parser("ld", help="LD Stores and Genotype Stores")
    ld_commands = ld.add_subparsers(dest="ld_command", required=True)
    info = ld_commands.add_parser(
        "info",
        help="every limit a request against the store must respect, and its provenance",
    )
    info.add_argument(
        "store", help="the LD Store's path or http(s) URL, or a Genotype Store's path"
    )
    info.add_argument("--json", action="store_true", help="print JSON, NaN as null")
    info.set_defaults(run=_ld_info)
    clump = ld_commands.add_parser(
        "clump",
        help="clump a list of hits, writing leads, clumped, absent and unclumped hits",
    )
    clump.add_argument(
        "store", help="the LD Store's path or http(s) URL, or a Genotype Store's path"
    )
    clump.add_argument(
        "hits", help="a TSV with a header: an alid or a cpra column, p, and optionally z"
    )
    clump.add_argument("out_prefix", help="writes OUT_PREFIX.{leads,clumped,absent,unclumped}.tsv")
    clump.add_argument("--r2", type=float, required=True, help="join at r² above this")
    clump.add_argument("--kb", type=float, required=True, help="within this many kb")
    clump.add_argument("--p1", type=float, help="only a hit with p below this may lead (with --p2)")
    clump.add_argument("--p2", type=float, help="only a hit with p below this may join (with --p1)")
    clump.set_defaults(run=_ld_clump)
    store_help = "the LD Store's path or http(s) URL, or a Genotype Store's path"
    key_help = "a TSV with a header and an alid or a cpra column; p and z are not read"
    proxies = ld_commands.add_parser(
        "proxies", help="every proxy of a list of variants, and the variants the store lacks"
    )
    proxies.add_argument("store", help=store_help)
    proxies.add_argument("hits", help=key_help)
    proxies.add_argument("out_prefix", help="writes OUT_PREFIX.{proxies,keys,absent}.tsv")
    proxies.add_argument("--r2", type=float, required=True, help="proxies at r² of at least this")
    proxies.add_argument("--kb", type=float, required=True, help="within this many kb")
    proxies.set_defaults(run=_ld_proxies)
    matrix = ld_commands.add_parser(
        "matrix", help="the signed-r matrix of a list of variants, NaN where unstored"
    )
    matrix.add_argument("store", help=store_help)
    matrix.add_argument("hits", help=key_help)
    matrix.add_argument("out_prefix", help="writes OUT_PREFIX.{matrix,keys,absent}.tsv")
    matrix.set_defaults(run=_ld_matrix)
    top_hits_cli.add_parser(commands).set_defaults(run=top_hits_cli.run)
    return parser


def _refused(message: str) -> int:
    print(f"ogquery: {message}", file=sys.stderr)
    return REFUSED


def main(argv: Sequence[str] | None = None) -> int:
    """Run `ogquery` with `argv` (the process's arguments if None), and return its exit status."""
    arguments = _parser().parse_args(argv)
    try:
        status: int = arguments.run(arguments)
    except (
        Refusal, InputError, VariantNormalisationError, GenotypeExtraMissing, HttpExtraMissing,
    ) as error:
        return _refused(str(error))
    return status
