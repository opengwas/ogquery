"""`ogquery top-hits RELEASE --analysis ID`: an Analysis's Top Hits as a TSV on stdout
(opengwas/ogquery#44; ADR 0004).

Each row is a Top Hit in genomic order: its key, named as the release spells it (`alid` at
0.3.0, `cpra` at 0.4.0: `resolve`'s own), `z`, `se`, `p` and `association_status`. Those are the
names `ogquery ld clump` reads, so the output can be piped into it unchanged.

With `--clump` each row adds `lead_<key>` (its lead's key, empty outside any clump), the signed
`r` (empty likewise), `clump_status` (`lead`, `member`, `absent`, `ambiguous` or `imputed`, as the
library names it), `source` (`stored` or `computed`) and `ld_store` (the LD Store's name, its
`r2` and `kb`, empty on a row no LD Store answered). The comment-free header keeps the file a
plain TSV that `ld clump` reads. With no `--ld-store`, `--r2` or `--kb` the stored Clumps are
read and the library refuses an Analysis that has none; the command makes no rule of its own.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np

import ogquery.ld
from ogquery.analyses import UnknownAnalysisError
from ogquery.clumped_top_hits import (
    ClumpConfiguration,
    ClumpedTopHits,
    ClumpUnavailable,
    TopHitClumpOptions,
)
from ogquery.format import carries_cpra
from ogquery.release import open_release
from ogquery.top_hits import MalformedClumps, UnstoredThresholdError

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase

#: What the library refuses a Top-Hit request with, beyond `Refusal` and `InputError`.
REQUEST_REFUSALS = (UnstoredThresholdError, UnknownAnalysisError, ClumpUnavailable, MalformedClumps)
_PLAIN = ("z", "se", "p", "association_status")
#: The threshold `top_hits` itself defaults to: the stored tier opengwasdb always writes.
DEFAULT_THRESHOLD = 5e-8


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser("top-hits", help="an Analysis's Top Hits, optionally clumped")
    parser.add_argument("release", help="the Store Release's directory")
    parser.add_argument("--analysis", required=True, metavar="ID", help="the analysis_id")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help="the p-value tier (default 5e-8); a tier the release does not store is refused",
    )
    parser.add_argument("--clump", action="store_true", help="clump the Top Hits")
    parser.add_argument("--ld-store", metavar="STORE", help="clump against this LD Store")
    parser.add_argument("--r2", type=float, help="the clumping r² (needs --clump)")
    parser.add_argument("--kb", type=float, help="the clumping window in kb (needs --clump)")
    return parser


def _configuration(item: ClumpConfiguration | None) -> str:
    if item is None:
        return ""
    return f"{item.name} r2={item.r2!r} kb={item.kb!r}"


def _number(value: float) -> object:
    return "" if math.isnan(value) else value


def top_hit_rows(
    q: _StoreQueryBase,
    key: str,
    arguments: argparse.Namespace,
    stack: ExitStack,
) -> tuple[list[str], list[dict[str, object]]]:
    """The header and rows `top-hits` writes for `arguments`; `key` is the release's key
    column, so an Analysis with no Top Hits still writes its header."""
    if not arguments.clump:
        if arguments.ld_store or arguments.r2 is not None or arguments.kb is not None:
            raise argparse.ArgumentTypeError("--ld-store, --r2 and --kb need --clump")
        hits = q.top_hits(analysis_id=arguments.analysis, threshold=arguments.threshold)
        return [key, *_PLAIN], [_row(r, key) for r in q.resolve(hits)]
    options = TopHitClumpOptions(
        ld_store=ogquery.ld.open(arguments.ld_store) if arguments.ld_store else None,
        r2=arguments.r2,
        kb=arguments.kb,
    )
    if options.ld_store is not None:
        stack.enter_context(options.ld_store)
    clumped: ClumpedTopHits = q.top_hits(
        analysis_id=arguments.analysis, threshold=arguments.threshold, clump=True,
        clump_options=options,
    )
    led = np.flatnonzero(clumped.lead_variant_index >= 0)
    leads = dataclasses.replace(
        clumped.associations.take(led), variant_index=clumped.lead_variant_index[led]
    )
    lead_keys = {int(i): str(r[key]) for i, r in zip(led, q.resolve(leads), strict=True)}
    columns = [key, *_PLAIN, f"lead_{key}", "r", "clump_status", "source", "ld_store"]
    rows = []
    for i, resolved_row in enumerate(q.resolve(clumped.associations)):
        row = _row(resolved_row, key)
        row[f"lead_{key}"] = lead_keys.get(i, "")
        row["r"] = _number(float(clumped.r[i]))
        row["clump_status"] = str(clumped.clump_status[i])
        row["source"] = str(clumped.source[i])
        row["ld_store"] = _configuration(clumped.ld_store[i])
        rows.append(row)
    return columns, rows


def _row(resolved: dict[str, object], key: str) -> dict[str, object]:
    return {
        key: resolved[key],
        "z": resolved["z"],
        "se": resolved["se"],
        "p": resolved["pval"],
        "association_status": resolved["association_status"],
    }


def run(arguments: argparse.Namespace) -> int:
    """Write the TSV; library refusals propagate to `cli.main`'s handling."""
    from ogquery.cli import _refused

    try:
        release = open_release(arguments.release)
    except OSError as error:
        return _refused(f"cannot open {arguments.release}: {error}")
    try:
        with ExitStack() as stack:
            query = stack.enter_context(release.query())
            key = "cpra" if carries_cpra(release.manifest.format_version) else "alid"
            try:
                columns, rows = top_hit_rows(query, key, arguments, stack)
            except REQUEST_REFUSALS as error:
                return _refused(str(error))
            except argparse.ArgumentTypeError as error:
                return _refused(str(error))
    except OSError as error:
        return _refused(f"cannot open {arguments.ld_store or arguments.release}: {error}")
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return 0
