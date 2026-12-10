"""`ogquery clump -s STORE FILE`: a list of hits clumped against an LD Store (ADR 0005, decision
24; opengwas/ogquery#43, #49).

`FILE` (`-` is stdin) is read by `ogquery.ld_clump_cli.read_hits`: an `alid` or `cpra` column and
`p` or `log10_p`, ranked by `|z|` if there is a `z` column, else by log10 p; `top-hits --unclumped`
output is read as it is. `LDStore.clump` clumps, and one row per input hit, in input order, says
what became of it: `status` is `lead`, `clumped`, `below_p2` (p at or above p2: left out),
`unled` (p1 <= p < p2, and no lead reached it) or `absent`, with its `reason`. The counts go to
stderr. Defaults are the stored Clumps' configuration: r² = the store's `t_far`, 8,000 kb and
p1 = p2 = 5e-8.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from ogquery.cli.common import add_format, add_store, example, open_ld, require_kind
from ogquery.cli.ldinputs import parse_window
from ogquery.ld.format.identity import key_columns
from ogquery.ld_clump_cli import (
    absent_hits,
    changes_of,
    n_normalised,
    read_hits,
    resolve_hits,
    signed_for,
)
from ogquery.render import (
    ANSWERED,
    NOTHING_FOUND,
    is_terminal,
    render_rows,
    write_absent,
    write_summary,
)
from ogquery.top_hits import CLUMPS_KB, CLUMPS_THRESHOLD

STATUSES = ("lead", "clumped", "below_p2", "unled", "absent")


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "clump", help="clump a list of hits against an LD Store",
        description="Clump a list of hits against an LD Store, as plink2 --clump does: one row "
        "per hit, with its lead, its r with the lead and its status (lead, clumped, below_p2, "
        "unled or absent, with the reason). Hits are ranked by |z|, else by log10 p.",
        epilog=example(
            "ogquery top-hits --unclumped ... | ogquery clump -s LD-STORE -",
            "ogquery clump -s LD-STORE hits.tsv --r2 0.001 --window 8000kb --p1 5e-8 --p2 5e-6",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser, ancestry=True)
    add_format(parser)
    parser.add_argument(
        "hits", metavar="FILE",
        help="a TSV with a header: an alid or cpra column, p or log10_p, and optionally z; "
        "- is stdin",
    )  # fmt: skip
    parser.add_argument(
        "--r2", type=float, help="join at r² above this (default: the store's t_far)"
    )
    parser.add_argument(
        "--window", default=f"{CLUMPS_KB}kb",
        help=f"join within this, in kb or mb (default {CLUMPS_KB}kb)",
    )  # fmt: skip
    for name, what in (("--p1", "lead"), ("--p2", "join")):
        parser.add_argument(
            name, type=float, default=CLUMPS_THRESHOLD,
            help=f"only a hit with p below this may {what} (default {CLUMPS_THRESHOLD:g})",
        )  # fmt: skip
    return parser


COLUMNS_TAIL = (
    "input_key",
    "p",
    "score",
    "status",
    "lead",
    "r_with_lead",
    "signed_for",
    "lead_signed_for",
    "reason",
    "normalised",
)


def run(arguments: argparse.Namespace) -> int:
    kb = parse_window(arguments.window)
    require_kind("clump", arguments.store, "ld")
    hits = read_hits(arguments.hits)
    with open_ld(arguments.store) as store:
        spelt, unheld = resolve_hits(store, hits)
        r2 = store.t_far if arguments.r2 is None else arguments.r2
        got = store.clump(
            [hit.key for hit in spelt],
            np.array([hit.score for hit in spelt], dtype=np.float64),
            r2=r2, kb=kb, p=[hit.p for hit in spelt], p1=arguments.p1, p2=arguments.p2,
        )  # fmt: skip
        signed = signed_for(store)
        key = key_columns(store.cpra_normal_form).key
    absent = {hit.line: reason for hit, reason in absent_hits(spelt, unheld, got.absent)}
    clumped = dict(
        zip(got.alid.tolist(), zip(got.lead.tolist(), got.r.tolist(), strict=True), strict=True)
    )
    left_out = {**dict.fromkeys(got.above_p2, "below_p2"), **dict.fromkeys(got.unled, "unled")}
    spelling = {hit.line: hit for hit in spelt}  # a held hit, keyed as the store spells it
    rows = []
    for hit in hits.hits:
        held = spelling.get(hit.line, hit)
        row: dict[str, object] = {
            key: held.key, "input_key": hit.input_key, "p": hit.p_text, "score": hit.score,
            "normalised": changes_of(held) or None,
        }  # fmt: skip
        if hit.line in absent:
            row.update(status="absent", reason=absent[hit.line])
        elif held.key in left_out:
            row["status"] = left_out[held.key]
        else:
            lead, r = clumped[held.key]
            row.update(
                status="lead" if lead == held.key else "clumped", lead=lead, r_with_lead=r,
                signed_for=signed(held.key), lead_signed_for=signed(lead),
            )  # fmt: skip
        rows.append(row)
    render_rows(
        sys.stdout, [key, *COLUMNS_TAIL], rows,
        format=arguments.format, terminal=is_terminal(sys.stdout),
    )  # fmt: skip
    counts = {s: sum(1 for row in rows if row["status"] == s) for s in STATUSES}
    summary = ", ".join(f"{n} {'leads' if s == 'lead' else s}" for s, n in counts.items())
    write_absent(
        sys.stderr,
        [(h.input_key, why) for h, why in absent_hits(spelt, unheld, got.absent)],
        format=arguments.format,
    )
    normalised = n_normalised(spelt, unheld)
    write_summary(
        sys.stderr, "clump", {**counts, "normalised": normalised},
        f"{summary}; {normalised} keys normalised", format=arguments.format,
    )  # fmt: skip
    return NOTHING_FOUND if rows and counts["absent"] == len(rows) else ANSWERED
