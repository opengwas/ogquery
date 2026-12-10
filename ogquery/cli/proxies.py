"""`ogquery proxies -s STORE VARIANT...`: every proxy of each variant (ADR 0005, decision 25;
opengwas/ogquery#45, #49).

`LDStore.proxies` answers, one row per pair: the variant as the store names it (`alid` or `cpra`),
as written (`input_key`), its proxy, the signed r, r², the distance in bp, the allele each of the
two keys' r is signed for, and what changed in the variant's key (`normalised`). The variants the
store lacks, and the counts, go to stderr. `--r2` and `--window` default to the library's, 0.8
and 10,000 kb.
"""

from __future__ import annotations

import argparse
import sys

from ogquery.cli.common import add_format, add_store, example, open_ld, require_kind
from ogquery.cli.ldinputs import add_variants, given_hits, parse_window
from ogquery.ld.format.identity import key_columns
from ogquery.ld_clump_cli import (
    absent_hits,
    changes_of,
    n_normalised,
    resolve_hits,
    signed_for,
    write_absent,
)
from ogquery.render import ANSWERED, NOTHING_FOUND, is_terminal, render_rows


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "proxies", help="every proxy of a list of variants in an LD Store",
        epilog=example("ogquery proxies -s LD-STORE 21:14000167:A:T --r2 0.8 --window 500kb"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser)
    add_format(parser)
    add_variants(parser)
    parser.add_argument("--r2", type=float, help="proxies at r² of at least this (default 0.8)")
    parser.add_argument(
        "--window", help="within this, in kb or mb (default 10000kb, the library's)"
    )
    return parser


def run(arguments: argparse.Namespace) -> int:
    options = {} if arguments.r2 is None else {"r2": arguments.r2}
    if arguments.window is not None:
        options["kb"] = parse_window(arguments.window)
    require_kind("proxies", arguments.store, "ld")
    hits = given_hits(arguments)
    with open_ld(arguments.store) as store:
        spelt, unheld = resolve_hits(store, hits)
        got = store.proxies([hit.key for hit in spelt], **options)
        signed = signed_for(store)
        key = key_columns(store.cpra_normal_form).key
    by_key = {hit.key: hit for hit in spelt}
    rows = [
        {key: query, "input_key": by_key[query].input_key, f"proxy_{key}": proxy, "r": r,
         "r2": r2, "distance": int(distance), "signed_for": signed(query),
         "proxy_signed_for": signed(proxy), "normalised": changes_of(by_key[query]) or None}
        for query, proxy, r, r2, distance in zip(
            got.query.tolist(), got.proxy.tolist(), got.r.tolist(), got.r2.tolist(),
            got.distance.tolist(), strict=True,
        )
    ]  # fmt: skip
    columns = [key, "input_key", f"proxy_{key}", "r", "r2", "distance", "signed_for",
               "proxy_signed_for", "normalised"]  # fmt: skip
    render_rows(
        sys.stdout, columns, rows, format=arguments.format, terminal=is_terminal(sys.stdout)
    )
    absent = absent_hits(spelt, unheld, got.absent)
    write_absent(sys.stderr, absent, key_column=key, format=arguments.format)
    print(
        f"ogquery proxies: {len(rows)} proxies of {len(spelt) - len(got.absent)} variants; "
        f"{len(absent)} absent; {n_normalised(spelt, unheld)} keys normalised",
        file=sys.stderr,
    )
    return NOTHING_FOUND if len(absent) == len(hits.hits) else ANSWERED
