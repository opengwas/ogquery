"""`ogquery ld -s STORE VARIANT...` and `ld -s STORE --region CHR:START-END`: r between variants
(ADR 0005, decision 26; opengwas/ogquery#45, #49).

`LDStore.matrix` answers for the variants named, `LDStore.region` for a region. One row per pair
`a, b, r` (each pair once, in the order asked, or genomic order for a region), with the allele
each variant's r is signed for; a pair the store does not hold is NA, never filled. `--square`
prints the labelled matrix instead, each row with the allele its r is signed for. The variants
the store lacks go to stderr. A region is
`LDStore.region` of its centre, with the variants outside it dropped.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence

import numpy as np
import numpy.typing as npt

from ogquery.cli.common import (
    UsageError,
    add_format,
    add_store,
    example,
    open_ld,
    require_kind,
)
from ogquery.cli.inputs import parse_region
from ogquery.cli.ldinputs import add_variants, given_hits
from ogquery.ld.format.identity import key_columns
from ogquery.ld_clump_cli import absent_hits, n_normalised, resolve_hits, signed_for
from ogquery.render import (
    ANSWERED,
    NOTHING_FOUND,
    is_terminal,
    render_rows,
    write_absent,
    write_summary,
)


def add_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "ld", help="r between variants, or across a region, in an LD Store",
        epilog=example(
            "ogquery ld -s LD-STORE 21:14000167:A:T 21:14300055:A:G",
            "ogquery ld -s LD-STORE --region 21:14,000,000-14,500,000 --square",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    add_store(parser, ancestry=True)
    add_format(parser)
    add_variants(parser)
    parser.add_argument("--region", metavar="CHR:START-END", help="every variant in a region")
    parser.add_argument("--square", action="store_true", help="the labelled matrix, not pairs")
    return parser


def _pairs(
    labels: Sequence[str], signed_for_: Sequence[str], r: npt.NDArray[np.float64]
) -> Iterator[dict[str, object]]:
    first, second = np.triu_indices(len(labels), 1)
    for i, j in zip(first.tolist(), second.tolist(), strict=True):
        yield {"a": labels[i], "b": labels[j], "r": r[i, j],
               "a_signed_for": signed_for_[i], "b_signed_for": signed_for_[j]}  # fmt: skip


def run(arguments: argparse.Namespace) -> int:
    named = bool(arguments.variants) or arguments.variants_from is not None
    if named == (arguments.region is not None):
        raise UsageError("name variants, or a --region, not both and not neither")
    require_kind("ld", arguments.store, "ld")
    region = None if arguments.region is None else parse_region(arguments.region)
    hits = given_hits(arguments) if region is None else None
    with open_ld(arguments.store) as store:
        spelt, unheld = resolve_hits(store, hits) if hits is not None else ([], [])
        if region is None:
            got = store.matrix([hit.key for hit in spelt])
            r = got.r
            labels = got.variants.keys.tolist()
        else:
            chrom, start, end = region
            centre = (start + end) // 2
            got = store.region(chrom, centre, max(centre - start, end - centre))
            inside = (got.variants.position >= start) & (got.variants.position <= end)
            r = got.r[np.ix_(inside, inside)]
            labels = got.variants.keys[inside].tolist()
        signed = signed_for(store)
        key = key_columns(store.cpra_normal_form).key
    if arguments.square:
        columns = [key, "signed_for", *labels]
        rows: Iterator[dict[str, object]] | list[dict[str, object]] = [
            {key: label, "signed_for": signed(label), **dict(zip(labels, row, strict=True))}
            for label, row in zip(labels, r.tolist(), strict=True)
        ]
    else:
        columns = ["a", "b", "r", "a_signed_for", "b_signed_for"]
        rows = _pairs(labels, [signed(label) for label in labels], r)
    n = render_rows(
        sys.stdout, columns, rows, format=arguments.format, terminal=is_terminal(sys.stdout)
    )
    absent = absent_hits(spelt, unheld, got.absent)
    write_absent(sys.stderr, [(h.input_key, why) for h, why in absent], format=arguments.format)
    normalised = n_normalised(spelt, unheld)
    write_summary(
        sys.stderr, "ld",
        {"variants": len(labels), "rows": n, "absent": len(absent), "normalised": normalised},
        f"{len(labels)} variants, {n} rows; {len(absent)} absent; {normalised} keys normalised",
        format=arguments.format,
    )  # fmt: skip
    return NOTHING_FOUND if hits is not None and len(absent) == len(hits.hits) else ANSWERED
