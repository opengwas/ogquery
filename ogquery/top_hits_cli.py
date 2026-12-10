"""The rows of `ogquery top-hits RELEASE --analysis ID`: an Analysis's Top Hits as a TSV on stdout
(opengwas/ogquery#44; ADR 0004). The command itself is `ogquery.cli.top_hits`'s, until
opengwas/ogquery#50 reshapes it.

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
import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np

from ogquery.analyses import UnknownAnalysisError
from ogquery.clumped_top_hits import (
    ClumpConfiguration,
    ClumpedTopHits,
    ClumpUnavailable,
    TopHitClumpOptions,
)
from ogquery.format import CpraNormalFormMismatch
from ogquery.top_hits import MalformedClumps, UnstoredThresholdError

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase
    from ogquery.ld import LDStore

#: What the library refuses a Top-Hit request with, beyond `Refusal` and `InputError`; they share
#: no base class. `CpraNormalFormMismatch` is computed clumping's. `ogquery.cli.main` exits 3 on
#: each.
REQUEST_REFUSALS = (
    UnstoredThresholdError,
    UnknownAnalysisError,
    ClumpUnavailable,
    MalformedClumps,
    CpraNormalFormMismatch,
)
_PLAIN = ("z", "se", "p", "association_status")


def _window(kb: float) -> str:
    """`kb` as one number, whether the Clumps were stored or computed: `8000`, not `8000.0`."""
    return str(int(kb)) if float(kb).is_integer() else repr(float(kb))


def _configuration(item: ClumpConfiguration | None) -> str:
    if item is None:
        return ""
    return f"{item.name} r2={item.r2!r} kb={_window(item.kb)}"


def _blank_if_nan(value: float) -> object:
    return "" if math.isnan(value) else value


def _row(resolved: dict[str, object], key: str) -> dict[str, object]:
    return {
        key: resolved[key],
        "z": resolved["z"],
        "se": resolved["se"],
        "p": resolved["pval"],
        "association_status": resolved["association_status"],
    }


def top_hit_rows(
    q: _StoreQueryBase, key: str, arguments: argparse.Namespace, ld_store: LDStore | None
) -> tuple[list[str], list[dict[str, object]]]:
    """The header and rows `top-hits` writes. `key` is the column `resolve` names for the
    release, so an Analysis with no Top Hits still writes its header. `threshold` is passed only
    when given, so `top_hits`'s own default applies."""
    threshold = {} if arguments.threshold is None else {"threshold": arguments.threshold}
    if not arguments.clump:
        hits = q.top_hits(analysis_id=arguments.analysis, **threshold)
        return [key, *_PLAIN], [_row(r, key) for r in q.resolve(hits)]
    clumped: ClumpedTopHits = q.top_hits(
        analysis_id=arguments.analysis, clump=True, **threshold,
        clump_options=TopHitClumpOptions(ld_store=ld_store, r2=arguments.r2, kb=arguments.kb),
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
        row["r"] = _blank_if_nan(float(clumped.r[i]))
        row["clump_status"] = str(clumped.clump_status[i])
        row["source"] = str(clumped.source[i])
        row["ld_store"] = _configuration(clumped.ld_store[i])
        rows.append(row)
    return columns, rows
