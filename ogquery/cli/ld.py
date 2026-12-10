"""`ogquery ld clump|proxies|matrix`: #46's LD commands, as they were built (opengwas/ogquery#43,
#45), until opengwas/ogquery#49 reshapes them into the flat `clump`, `proxies` and `ld`.

`ld clump STORE IN.tsv OUT_PREFIX --r2 R2 --kb KB [--p1 P1 --p2 P2]` clumps a list of hits with
`LDStore.clump`; reading the hits and writing the answer are `ogquery.ld_clump_cli`'s. `ld proxies
STORE IN.tsv OUT_PREFIX --r2 R2 --kb KB` and `ld matrix STORE IN.tsv OUT_PREFIX` answer with
`LDStore.proxies` and `LDStore.matrix`, through `ogquery.ld_query_cli`. Each refuses a GWAS Store
by name; a key or a value the library refuses exits 3 (`ogquery.cli.main`).
"""

from __future__ import annotations

import argparse
import sys

from ogquery.cli.common import example, open_ld, require_kind
from ogquery.ld_clump_cli import clump_hits, read_hits
from ogquery.ld_query_cli import matrix_hits, proxy_hits
from ogquery.render import ANSWERED

_STORE_HELP = "the LD Store's path or http(s) URL, or a Genotype Store's path"
_KEY_HELP = "a TSV with a header and an alid or a cpra column; p and z are not read"
_RAW = argparse.RawDescriptionHelpFormatter


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    ld = commands.add_parser(
        "ld", help="clump, proxies and matrix against an LD Store or a Genotype Store",
        epilog=example("ogquery ld clump ld-store hits.tsv out --r2 0.1 --kb 1000"),
        formatter_class=_RAW,
    )  # fmt: skip
    ld_commands = ld.add_subparsers(dest="ld_command", required=True)
    clump = ld_commands.add_parser(
        "clump",
        help="clump a list of hits, writing leads, clumped, absent and unclumped hits",
        epilog=example("ogquery ld clump ld-store hits.tsv out --r2 0.1 --kb 1000"),
        formatter_class=_RAW,
    )
    clump.add_argument("store", help=_STORE_HELP)
    clump.add_argument(
        "hits", help="a TSV with a header: an alid or a cpra column, p, and optionally z"
    )
    clump.add_argument("out_prefix", help="writes OUT_PREFIX.{leads,clumped,absent,unclumped}.tsv")
    clump.add_argument("--r2", type=float, required=True, help="join at r² above this")
    clump.add_argument("--kb", type=float, required=True, help="within this many kb")
    clump.add_argument("--p1", type=float, help="only a hit with p below this may lead (with --p2)")
    clump.add_argument("--p2", type=float, help="only a hit with p below this may join (with --p1)")
    proxies = ld_commands.add_parser(
        "proxies", help="every proxy of a list of variants, and the variants the store lacks",
        epilog=example("ogquery ld proxies ld-store variants.tsv out --r2 0.8 --kb 500"),
        formatter_class=_RAW,
    )  # fmt: skip
    proxies.add_argument("store", help=_STORE_HELP)
    proxies.add_argument("hits", help=_KEY_HELP)
    proxies.add_argument("out_prefix", help="writes OUT_PREFIX.{proxies,keys,absent}.tsv")
    proxies.add_argument("--r2", type=float, required=True, help="proxies at r² of at least this")
    proxies.add_argument("--kb", type=float, required=True, help="within this many kb")
    matrix = ld_commands.add_parser(
        "matrix", help="the signed-r matrix of a list of variants, NaN where unstored",
        epilog=example("ogquery ld matrix ld-store variants.tsv out"),
        formatter_class=_RAW,
    )  # fmt: skip
    matrix.add_argument("store", help=_STORE_HELP)
    matrix.add_argument("hits", help=_KEY_HELP)
    matrix.add_argument("out_prefix", help="writes OUT_PREFIX.{matrix,keys,absent}.tsv")
    return ld


def run(arguments: argparse.Namespace) -> int:
    command: str = arguments.ld_command
    require_kind(f"ld {command}", arguments.store, "ld")
    if command == "clump":
        hits = read_hits(arguments.hits)
        with open_ld(arguments.store) as store:
            written = clump_hits(
                store, hits, arguments.out_prefix,
                r2=arguments.r2, kb=arguments.kb, p1=arguments.p1, p2=arguments.p2,
            )  # fmt: skip
    elif command == "proxies":
        keys = read_hits(arguments.hits, ranked=False)
        with open_ld(arguments.store) as store:
            written = proxy_hits(
                store, keys, arguments.out_prefix, r2=arguments.r2, kb=arguments.kb
            )
    else:
        keys = read_hits(arguments.hits, ranked=False)
        with open_ld(arguments.store) as store:
            written = matrix_hits(store, keys, arguments.out_prefix)
    print(written.summary(), file=sys.stderr)
    return ANSWERED
