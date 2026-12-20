"""`ogquery top-hits -s STORE [ANALYSIS...]`: an Analysis's Top Hits, Clump Leads by default
(ADR 0005, decisions 13 and 21-23, and its amendment; opengwas/ogquery#50).

The default threshold is 5e-8, the tier the stored Clumps are made at. `--threshold` takes any
value up to the loosest stored tier: the library reads the smallest tier at or above it and
keeps the hits at or below it. Above every tier a Dense or Hybrid Store refuses, naming its
tiers, and a Ragged Store scans.

Without `--unclumped` the rows are the Clump Leads, and the hits no clump holds (absent from the
LD Store, imputed, ambiguous), read from the stored Clumps only: a threshold looser than 5e-8 or
a Store not yet clumped is refused, naming `--unclumped` and `clump`. At a stricter threshold the
stored Clumps are kept to the hits at it and `n_in_clump` counts what is left. With `--unclumped`
every hit is printed with the lead the stored Clumps give it; a hit none holds has NA in
`lead_cpra`, `r_with_lead`, `n_in_clump` and `ld_store`.

Each row is the association schema (`ogquery.render.ASSOCIATION_COLUMNS`) and four columns,
`lead_cpra`, `r_with_lead`, `n_in_clump` and `ld_store` (`TOP_HIT_COLUMNS`), printed by the
renderer.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ogquery.cli.across import Emit, Target, ask_each
from ogquery.cli.answers import Query, association_rows, query_of
from ogquery.cli.common import Refused, add_format, add_store, example
from ogquery.cli.inputs import ANALYSIS_HEADERS, read_identifiers
from ogquery.clumped_top_hits import (
    ClumpConfiguration,
    ClumpedTopHits,
    clump_leads,
    stored_clumps_of,
    with_stored_leads,
)
from ogquery.render import TOP_HIT_COLUMNS, write_error
from ogquery.top_hits import CLUMPS_THRESHOLD

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase

STORED = f"{CLUMPS_THRESHOLD:g}"
#: What to do where no Clumps are stored.
UNCLUMPED = "use --unclumped for every hit, or `ogquery clump` to clump them against an LD Store"


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "top-hits",
        help="Top Hits at a threshold: Clump Leads by default",
        description="The Top Hits of some Analyses (every Analysis with none named): the Clump "
        f"Leads, read from the stored Clumps, or with --unclumped every hit with its lead. "
        f"The threshold defaults to {STORED}, the stored Clumps' tier.",
        epilog=example(
            "ogquery top-hits -s /data/opengwasdb/stores-0.4.0/OGS-00013/store.opengwasdb "
            "GCST90475105 --threshold 1e-10"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser, several=True)
    parser.add_argument("analyses", nargs="*", metavar="ANALYSIS", help="Analysis IDs")
    parser.add_argument("--analyses-from", metavar="FILE", help="a file of IDs; - is stdin")
    parser.add_argument("--column", metavar="NAME", help="the column of --analyses-from's table")
    parser.add_argument(
        "--threshold", type=float, default=CLUMPS_THRESHOLD,
        help=f"the p-value (default {STORED}). Read the tightest stored tier at or above it "
        "and keep hits at or below the threshold. Above every tier, a Dense or Hybrid Store "
        "refuses and a Ragged Store scans",
    )  # fmt: skip
    parser.add_argument(
        "--unclumped",
        action="store_true",
        help="every hit with its lead, not only the Clump Leads; the only answer where no "
        "Clumps are stored",
    )
    add_format(parser)
    return parser


def _configuration(item: ClumpConfiguration | None) -> str | None:
    if item is None:
        return None
    kb = int(item.kb) if float(item.kb).is_integer() else item.kb
    return f"{item.name} r2={item.r2!r} kb={kb}"


def top_hit_rows(
    release_store_id: str,
    query: Query,
    answer: ClumpedTopHits,
    sizes: np.ndarray,
) -> list[Mapping[str, object]]:
    """The rows of `answer` under `TOP_HIT_COLUMNS`: each hit as `association_rows` gives it, and
    its lead's CPRA, r, clump size (`sizes`, 0 for none) and LD Store, NA for a hit in no clump."""
    resolve = query.resolve
    common = association_rows(query, answer.associations, release_store_id)
    led = np.flatnonzero(answer.lead_variant_index >= 0)
    leads = {}
    if len(led):
        lead_rows = replace(
            answer.associations.take(led), variant_index=answer.lead_variant_index[led]
        )
        leads = {int(i): row.get("cpra") for i, row in zip(led, resolve(lead_rows), strict=True)}
        if None in leads.values():
            raise Refused(
                "this Store names its variants by ALID, not CPRA, and lead_cpra has no CPRA "
                "to print: use --unclumped on a Store with no Clumps, or a 0.4.0 Store"
            )
    rows: list[Mapping[str, object]] = []
    for i, cells in enumerate(common):
        cells["lead_cpra"] = leads.get(i)
        cells["r_with_lead"] = float(answer.r[i]) if i in leads else None
        cells["n_in_clump"] = int(sizes[i]) if sizes[i] else None
        cells["ld_store"] = _configuration(answer.ld_store[i]) if i in leads else None
        rows.append(cells)
    return rows


def _named(arguments: argparse.Namespace) -> list[str] | None:
    """The Analyses asked for, None for none named (every Analysis). A file with no IDs is
    refused, not read as every Analysis."""
    named = list(arguments.analyses)
    if arguments.analyses_from is not None:
        found = read_identifiers(arguments.analyses_from, ANALYSIS_HEADERS, column=arguments.column)
        if not found:
            raise Refused(f"{arguments.analyses_from} holds no Analysis IDs")
        named += found
    return named or None


def run(arguments: argparse.Namespace) -> int:
    """Each Store's Top Hits (`ogquery.cli.across`): of the Analyses named, in the Store that
    holds each, or of every Analysis of each Store. Without `--unclumped`, a Store whose manifest
    declares no stored Clumps is refused where `-s` named it and skipped otherwise."""
    threshold: float = arguments.threshold
    named = _named(arguments)

    def ask(target: Target, emit: Emit) -> list[str]:
        assert target.release is not None
        with query_of(target) as query:
            asked = list(target.analyses) or None
            every = [row["analysis_id"] for row in query.analyses_table().values()]
            if arguments.unclumped:
                # The hits are derived; their lead labels, from the stored Clumps, are not.
                hits = query.top_hits(analysis_ids=asked, threshold=threshold)
                stored, _ = stored_clumps_of(
                    query, asked or every, min(threshold, CLUMPS_THRESHOLD)
                )
                answer = with_stored_leads(hits, stored)
                sizes = answer.n_in_clump
            else:
                answer, sizes = _clumped(
                    query, threshold, asked, every, format=arguments.format
                )
            rows = top_hit_rows(target.release.manifest.store_id, query, answer, sizes)
        emit(TOP_HIT_COLUMNS, rows)
        return []

    if arguments.unclumped:
        return ask_each(arguments, "top-hits", ask, analyses=named)
    return ask_each(
        arguments, "top-hits", ask, cannot=_no_clumps, fix=UNCLUMPED, analyses=named
    )


def _no_clumps(target: Target) -> str | None:
    """What a Store lacks to answer the clumped default: stored Clumps, which its manifest
    declares where it holds them (spec §18.1)."""
    assert target.release is not None
    return None if target.release.manifest.clumps else "no stored Clumps"


def _clumped(
    query: _StoreQueryBase,
    threshold: float,
    named: list[str] | None,
    every: list[str],
    *,
    format: str | None,
) -> tuple[ClumpedTopHits, np.ndarray]:
    """The stored Clumps' leads, and lone hits, for the Analyses asked for, each with its
    `n_in_clump` (`clump_leads`), derived once they are chosen: a member is counted, never
    printed, so nothing is derived from it. An Analysis named and holding none is refused by
    name; with none named, those holding none are skipped, one stderr line naming them, and a
    Store where none holds any is refused."""
    how = UNCLUMPED
    ids = named or every
    # Above the Clumps' tier there are none to read; a Dense or Hybrid Store above its highest
    # tier refuses naming its tiers (`UnstoredThresholdError`), asked of one Analysis.
    stored, missing = stored_clumps_of(
        query, ids[:1] if threshold > CLUMPS_THRESHOLD else ids, threshold
    )
    if threshold > CLUMPS_THRESHOLD:
        raise Refused(
            f"Clumps are stored at {STORED} only, and threshold {threshold:g} is looser: {how}"
        )
    if stored is None or (missing and named):
        raise Refused(f"no Clumps are stored for {', '.join(missing)}: {how}")
    if missing:
        write_error(
            sys.stderr,
            f"skipped {len(missing)} Analyses with no stored Clumps: {', '.join(missing)}",
            format=format,
            error="skipped",
        )
    leads, sizes = clump_leads(stored)
    return query._finished_clumps(leads), sizes
