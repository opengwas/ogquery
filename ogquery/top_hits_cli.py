"""`ogquery top-hits RELEASE --analysis ID`: an Analysis's Top Hits as a TSV on stdout
(opengwas/ogquery#44; ADR 0004).

Each row is a Top Hit in genomic order: its key, named as the release spells it (`alid` at
0.3.0, `cpra` at 0.4.0: `resolve`'s own), `z`, `se`, `p` and `association_status`. Those are the
names `ogquery ld clump` reads, so the output can be piped into it unchanged. A release that
keeps sample sizes adds `n` before `association_status`, and a Dense or Hybrid one `n_basis`
beside it (ADR 0006), as `resolve` gives them: `.` where a row has no `n`.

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
from contextlib import ExitStack, closing
from typing import TYPE_CHECKING

import numpy as np

from ogquery.analyses import UnknownAnalysisError
from ogquery.associations import MissingSampleSize
from ogquery.clumped_top_hits import (
    ClumpConfiguration,
    ClumpedTopHits,
    ClumpUnavailable,
    TopHitClumpOptions,
)
from ogquery.encoding.codec import InvalidSampleSizeCode
from ogquery.encoding.plan import UnsupportedEncoding
from ogquery.format import CpraNormalFormMismatch, UnsupportedFormatVersion
from ogquery.ld_clump_cli import KEY_COLUMNS
from ogquery.release import open_release
from ogquery.top_hits import MalformedClumps, UnstoredThresholdError

if TYPE_CHECKING:
    from ogquery.facade import _StoreQueryBase
    from ogquery.ld import LDStore

#: What refuses `open_release`: a path the system cannot open, a format this build cannot read
#: (`UnsupportedFormatVersion`), a manifest with no `encoding` block (`UnsupportedEncoding`), and
#: every `ValueError` or `KeyError` of a malformed manifest or release (`ReleaseIdUnknown`,
#: `MalformedRsidIndex`, an unreadable manifest). Caught around `open_release` alone.
OPENING_REFUSALS = (OSError, UnsupportedFormatVersion, UnsupportedEncoding, ValueError, KeyError)
#: What refuses opening the release's query and axis, once `open_release` has read it: a
#: `ValueError` naming a declaration the layout's facade refuses (a `sample_size_scope` that is
#: neither scope, an `n` grid or plane the layout does not keep, or one its scopes disagree
#: with; spec §6a, §8), `VariantTableReaderRequired` among them. A `KeyError` or `OSError`
#: there is no refusal and is not translated.
QUERY_REFUSALS = (ValueError,)
#: What the library refuses a Top-Hit request with, beyond `Refusal` and `InputError`; they share
#: no base class. `CpraNormalFormMismatch` is computed clumping's; `MissingSampleSize` is a
#: returned imputed row whose Analysis records no usable reference N, and
#: `InvalidSampleSizeCode` a returned row whose stored N code is 0 (spec §6a).
REQUEST_REFUSALS = (
    UnstoredThresholdError,
    UnknownAnalysisError,
    ClumpUnavailable,
    MalformedClumps,
    CpraNormalFormMismatch,
    MissingSampleSize,
    InvalidSampleSizeCode,
)
_PLAIN = ("z", "se", "p", "association_status")
#: The columns only some releases' answers carry, written before `association_status` when the
#: answer carries them: `n` (a Ragged plane's, or a Dense or Hybrid release's, ADR 0006) and
#: `n_basis` (a Dense or Hybrid release's).
_OPTIONAL = ("n", "n_basis")


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser("top-hits", help="an Analysis's Top Hits, optionally clumped")
    parser.add_argument("release", help="the Store Release's directory")
    parser.add_argument("--analysis", required=True, metavar="ID", help="the analysis_id")
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="the p-value threshold; the library's default, 5e-8, if not given. It is read from "
        "the tightest stored tier at or above it and cut there. A Dense or Hybrid release "
        "refuses one looser than every tier it stores; a Ragged release scans for it",
    )
    parser.add_argument("--clump", action="store_true", help="clump the Top Hits")
    parser.add_argument("--ld-store", metavar="STORE", help="clump against this LD Store")
    parser.add_argument("--r2", type=float, help="the clumping r² (needs --clump)")
    parser.add_argument("--kb", type=float, help="the clumping window in kb (needs --clump)")
    return parser


def _window(kb: float) -> str:
    """`kb` as one number, whether the Clumps were stored or computed: `8000`, not `8000.0`."""
    return str(int(kb)) if float(kb).is_integer() else repr(float(kb))


def _configuration(item: ClumpConfiguration | None) -> str:
    if item is None:
        return ""
    return f"{item.name} r2={item.r2!r} kb={_window(item.kb)}"


def _blank_if_nan(value: float) -> object:
    return "" if math.isnan(value) else value


def _plain(optional: list[str]) -> list[str]:
    """`_PLAIN` with the answer's `optional` columns before `association_status`."""
    return [*_PLAIN[:-1], *optional, _PLAIN[-1]]


def _row(resolved: dict[str, object], key: str, optional: list[str]) -> dict[str, object]:
    return {
        key: resolved[key],
        "z": resolved["z"],
        "se": resolved["se"],
        "p": resolved["pval"],
        **{name: resolved[name] for name in optional},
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
        optional = [name for name in _OPTIONAL if name in hits]
        return [key, *_plain(optional)], [_row(r, key, optional) for r in q.resolve(hits)]
    clumped: ClumpedTopHits = q.top_hits(
        analysis_id=arguments.analysis, clump=True, **threshold,
        clump_options=TopHitClumpOptions(ld_store=ld_store, r2=arguments.r2, kb=arguments.kb),
    )
    led = np.flatnonzero(clumped.lead_variant_index >= 0)
    leads = dataclasses.replace(
        clumped.associations.take(led), variant_index=clumped.lead_variant_index[led]
    )
    lead_keys = {int(i): str(r[key]) for i, r in zip(led, q.resolve(leads), strict=True)}
    optional = [name for name in _OPTIONAL if name in clumped.associations]
    columns = [key, *_plain(optional), f"lead_{key}", "r", "clump_status", "source", "ld_store"]
    rows = []
    for i, resolved_row in enumerate(q.resolve(clumped.associations)):
        row = _row(resolved_row, key, optional)
        row[f"lead_{key}"] = lead_keys.get(i, "")
        row["r"] = _blank_if_nan(float(clumped.r[i]))
        row["clump_status"] = str(clumped.clump_status[i])
        row["source"] = str(clumped.source[i])
        row["ld_store"] = _configuration(clumped.ld_store[i])
        rows.append(row)
    return columns, rows


def run(arguments: argparse.Namespace) -> int:
    """Write the TSV. A refusal in opening the release or the LD Store, or in the request, exits
    2; an `OSError` after opening is not translated."""
    from ogquery.cli import _opened, _refused

    if not arguments.clump and (
        arguments.ld_store is not None or arguments.r2 is not None or arguments.kb is not None
    ):
        return _refused("--ld-store, --r2 and --kb need --clump")
    with ExitStack() as stack:
        try:
            release = open_release(arguments.release)
        except OPENING_REFUSALS as error:
            return _refused(f"cannot open {arguments.release}: {error}")
        try:  # a 0.2 release with no Variant Table reader refuses its query and its axis
            query = stack.enter_context(release.query())
            axis = stack.enter_context(closing(release.variant_axis(aliases=False)))
        except QUERY_REFUSALS as error:
            return _refused(f"cannot open {arguments.release}: {error}")
        key = next(c for c in axis.identity_columns if c in KEY_COLUMNS)
        ld_store = None
        if arguments.ld_store is not None:
            ld_store = stack.enter_context(_opened(arguments.ld_store))
        try:
            columns, rows = top_hit_rows(query, key, arguments, ld_store)
        except REQUEST_REFUSALS as error:
            return _refused(str(error))
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return 0
