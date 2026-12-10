"""`ogquery ld proxies STORE IN.tsv OUT_PREFIX --r2 R2 --kb KB` and `ogquery ld matrix STORE IN.tsv
OUT_PREFIX` (opengwas/ogquery#45; ADR 0004).

The input is tab-separated with a header and needs only its key column, `alid` or `cpra`; `p` and
`z`, if present, are not read. Reading it, the store's spelling of each key, the hits no store
holds and the writing are `ld clump`'s (`ogquery.ld_clump_cli`), not a second implementation.

`LDStore.proxies` and `LDStore.matrix` answer; everything they answer is written as it answers it.
`ld proxies` writes `<prefix>.proxies.tsv`: each query's key as the store names its keys (`alid`
or `cpra`), as written (`input_key`), each proxy's (`proxy_<key column>`), the signed r, r²,
distance in bp, the allele each of the two keys' r is signed for, and what changed in the query's
key (`normalised`). `ld matrix` writes `<prefix>.matrix.tsv`: the signed r of the held keys, in
request order, the keys as header row and first column, an unstored pair as the library gives it
(`nan`), never filled; r is signed for each key's allele as the store's form says
(`ld_clump_cli.signed_for`). Both write `<prefix>.absent.tsv`: `input_key`, the key as asked, and
the reason (`ld_clump_cli.absent_rows`). Nothing is written when a key or the request is refused.
"""

from __future__ import annotations

from dataclasses import dataclass

from ogquery.ld import LDStore
from ogquery.ld.format.identity import key_columns
from ogquery.ld_clump_cli import (
    Hits,
    absent_rows,
    changes_of,
    n_normalised,
    resolve_hits,
    signed_for,
    write_table,
)


@dataclass(frozen=True)
class QueryWritten:
    """What `proxy_hits` or `matrix_hits` wrote: its command, each file and what it holds."""

    command: str
    summaries: tuple[str, ...]
    n_normalised: int

    def summary(self) -> str:
        files = ", ".join(self.summaries)
        return f"ogquery ld {self.command}: {files}; {self.n_normalised} keys normalised"


def proxy_hits(store: LDStore, hits: Hits, prefix: str, *, r2: float, kb: float) -> QueryWritten:
    """The proxies `LDStore.proxies` answers for `hits`, in `<prefix>.proxies.tsv` and
    `.absent.tsv` (module docstring)."""
    spelt, unheld = resolve_hits(store, hits)
    got = store.proxies([hit.key for hit in spelt], r2=r2, kb=kb)
    signed = signed_for(store)
    key = key_columns(store.cpra_normal_form).key
    by_key = {hit.key: hit for hit in spelt}
    rows = [
        [query, by_key[query].input_key, proxy, repr(r), repr(r2_), int(distance),
         signed(query), signed(proxy), changes_of(by_key[query])]
        for query, proxy, r, r2_, distance in zip(
            got.query.tolist(), got.proxy.tolist(), got.r.tolist(), got.r2.tolist(),
            got.distance.tolist(), strict=True,
        )
    ]  # fmt: skip
    absent = absent_rows(spelt, unheld, got.absent)
    header = [key, "input_key", f"proxy_{key}", "r", "r2", "distance", "signed_for",
              "proxy_signed_for", "normalised"]  # fmt: skip
    write_table(f"{prefix}.proxies.tsv", header, rows)
    write_table(f"{prefix}.absent.tsv", ["input_key", key, "reason", "normalised"], absent)
    return QueryWritten(
        "proxies",
        (
            f"{len(rows)} proxies in {prefix}.proxies.tsv",
            f"{len(absent)} absent in {prefix}.absent.tsv",
        ),
        n_normalised(spelt, unheld),
    )


def matrix_hits(store: LDStore, hits: Hits, prefix: str) -> QueryWritten:
    """The signed-r matrix `LDStore.matrix` answers for `hits`, in `<prefix>.matrix.tsv` and
    `.absent.tsv` (module docstring)."""
    spelt, unheld = resolve_hits(store, hits)
    got = store.matrix([hit.key for hit in spelt])  # fill is never given: NaN stays NaN
    key = key_columns(store.cpra_normal_form).key
    held = got.variants.keys.tolist()
    rows = [[name, *(repr(r) for r in row)] for name, row in zip(held, got.r.tolist(), strict=True)]
    absent = absent_rows(spelt, unheld, got.absent)
    write_table(f"{prefix}.matrix.tsv", [key, *held], rows)
    write_table(f"{prefix}.absent.tsv", ["input_key", key, "reason", "normalised"], absent)
    return QueryWritten(
        "matrix",
        (
            f"{len(held)} x {len(held)} matrix in {prefix}.matrix.tsv",
            f"{len(absent)} absent in {prefix}.absent.tsv",
        ),
        n_normalised(spelt, unheld),
    )
