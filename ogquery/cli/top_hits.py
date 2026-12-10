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
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ogquery.cli.common import Refused, add_format, add_store, example, open_gwas, require_kind
from ogquery.cli.inputs import ANALYSIS_HEADERS, read_identifiers
from ogquery.clumped_top_hits import (
    ClumpConfiguration,
    ClumpedTopHits,
    ClumpUnavailable,
    with_stored_leads,
)
from ogquery.release import VariantTableReaderRequired
from ogquery.render import ANSWERED, TOP_HIT_COLUMNS, is_terminal, render_rows
from ogquery.top_hits import CLUMPS_THRESHOLD

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase

STORED = f"{CLUMPS_THRESHOLD:g}"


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
            "ukb-b-19953 --threshold 1e-10"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser)
    parser.add_argument("analyses", nargs="*", metavar="ANALYSIS", help="Analysis IDs")
    parser.add_argument("--analyses-from", metavar="FILE", help="a file of IDs; - is stdin")
    parser.add_argument("--column", metavar="NAME", help="the column of --analyses-from's table")
    parser.add_argument(
        "--threshold", type=float, default=CLUMPS_THRESHOLD,
        help=f"the p-value (default {STORED}): any value up to the loosest stored tier; a "
        "Dense or Hybrid Store refuses a looser one, and a Ragged Store scans for it",
    )  # fmt: skip
    parser.add_argument(
        "--unclumped", action="store_true",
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
    release_store_id: str, query: _StoreQueryBase, answer: ClumpedTopHits
) -> list[Mapping[str, object]]:
    """The rows of `answer` under `TOP_HIT_COLUMNS`: each hit as `resolve` names it, and its
    lead's CPRA, r, clump size and LD Store, NA for a hit in no clump."""
    resolve = query.resolve
    resolved = list(resolve(answer.associations, include_variant_info=True))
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
    sizes = answer.n_in_clump
    rows: list[Mapping[str, object]] = []
    for i, row in enumerate(resolved):
        cells = {k: (None if v == "." else v) for k, v in row.items()}
        cells["p"] = cells.pop("pval")
        cells["store_id"] = release_store_id
        cells["lead_cpra"] = leads.get(i)
        cells["r_with_lead"] = float(answer.r[i]) if i in leads else None
        cells["n_in_clump"] = int(sizes[i]) if sizes[i] else None
        cells["ld_store"] = _configuration(answer.ld_store[i]) if i in leads else None
        rows.append(cells)
    return rows


def _analyses(arguments: argparse.Namespace) -> Sequence[str] | None:
    named = list(arguments.analyses)
    if arguments.analyses_from is not None:
        named += read_identifiers(
            arguments.analyses_from, ANALYSIS_HEADERS, column=arguments.column
        )
    return named or None


def run(arguments: argparse.Namespace) -> int:
    require_kind("top-hits", arguments.store, "gwas")
    threshold: float = arguments.threshold
    release = open_gwas(arguments.store)
    try:
        query = release.query()
    except VariantTableReaderRequired as error:
        raise Refused(f"cannot open {arguments.store}: {error}") from error
    with query:
        ids = _analyses(arguments)
        if arguments.unclumped:
            answer = with_stored_leads(
                query.top_hits(analysis_ids=ids, threshold=threshold),
                _stored_clumps(query, min(threshold, CLUMPS_THRESHOLD), ids),
            )
        else:
            answer = _clumped(query, threshold, ids)
        rows = top_hit_rows(release.manifest.store_id, query, answer)
        if not arguments.unclumped:  # sized with their members, then the members dropped
            rows = [row for row, status in zip(rows, answer.clump_status, strict=True)
                    if status != "member"]
    render_rows(
        sys.stdout, TOP_HIT_COLUMNS, rows, format=arguments.format,
        terminal=is_terminal(sys.stdout),
    )
    return ANSWERED


def _stored_clumps(
    query: _StoreQueryBase, threshold: float, ids: Sequence[str] | None
) -> ClumpedTopHits | None:
    """The stored Clumps at `threshold` (at most the Clumps' tier), None where the Store has
    none for these Analyses."""
    try:
        return query.top_hits(analysis_ids=ids, clump=True, threshold=threshold)
    except ClumpUnavailable:
        return None


def _clumped(query: _StoreQueryBase, threshold: float, ids: Sequence[str] | None) -> ClumpedTopHits:
    how = "use --unclumped for every hit, or `ogquery clump` to clump them against an LD Store"
    if threshold > CLUMPS_THRESHOLD:
        raise Refused(
            f"Clumps are stored at {STORED} only, and threshold {threshold:g} is looser: {how}"
        )
    try:
        return query.top_hits(analysis_ids=ids, clump=True, threshold=threshold)
    except ClumpUnavailable as error:
        raise Refused(f"{error}; no Clumps are stored for them: {how}") from error
