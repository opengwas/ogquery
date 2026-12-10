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
(`nan`), never filled. Both write `<prefix>.keys.tsv`, one row per held key in request order: the
key, `input_key`, the allele its r is signed for (`ld_clump_cli.signed_for`; every r in either
file is signed for its key's) and what changed in it (`normalised`), so a held key with no proxy
still shows its record; and `<prefix>.absent.tsv` (`ld_clump_cli.write_absent`). Nothing is
written when a key or the request is refused.
"""

from __future__ import annotations

from collections.abc import Sequence

from ogquery.ld import LDStore
from ogquery.ld.format.identity import key_columns
from ogquery.ld_clump_cli import (
    Hit,
    Hits,
    Written,
    absent_hits,
    changes_of,
    n_normalised,
    resolve_hits,
    signed_for,
    write_absent,
    write_table,
)


def _write_keys(store: LDStore, prefix: str, key_column: str, held: Sequence[Hit]) -> int:
    """`<prefix>.keys.tsv` of `ld proxies` and `ld matrix`: each held key (module docstring)."""
    signed = signed_for(store)
    rows: list[list[object]] = [
        [hit.key, hit.input_key, signed(hit.key), changes_of(hit)] for hit in held
    ]
    write_table(f"{prefix}.keys.tsv", [key_column, "input_key", "signed_for", "normalised"], rows)
    return len(rows)


def proxy_hits(store: LDStore, hits: Hits[Hit], prefix: str, *, r2: float, kb: float) -> Written:
    """The proxies `LDStore.proxies` answers for `hits`, in `<prefix>.proxies.tsv`, `.keys.tsv`
    and `.absent.tsv` (module docstring)."""
    spelt, unheld = resolve_hits(store, hits)
    got = store.proxies([hit.key for hit in spelt], r2=r2, kb=kb)
    signed = signed_for(store)
    key = key_columns(store.cpra_normal_form).key
    absent = absent_hits(spelt, unheld, got.absent)
    gone = set(got.absent)
    by_key = {hit.key: hit for hit in spelt}
    rows = [
        [query, by_key[query].input_key, proxy, repr(r), repr(r2_), int(distance),
         signed(query), signed(proxy), changes_of(by_key[query])]
        for query, proxy, r, r2_, distance in zip(
            got.query.tolist(), got.proxy.tolist(), got.r.tolist(), got.r2.tolist(),
            got.distance.tolist(), strict=True,
        )
    ]  # fmt: skip
    header = [key, "input_key", f"proxy_{key}", "r", "r2", "distance", "signed_for",
              "proxy_signed_for", "normalised"]  # fmt: skip
    write_table(f"{prefix}.proxies.tsv", header, rows)
    counts = {
        "proxies": len(rows),
        "keys": _write_keys(store, prefix, key, [h for h in spelt if h.key not in gone]),
        "absent": write_absent(prefix, key, absent, ranked=False),
    }
    return Written(counts, prefix, n_normalised(spelt, unheld), "proxies")


def matrix_hits(store: LDStore, hits: Hits[Hit], prefix: str) -> Written:
    """The signed-r matrix `LDStore.matrix` answers for `hits`, in `<prefix>.matrix.tsv`,
    `.keys.tsv` and `.absent.tsv` (module docstring)."""
    spelt, unheld = resolve_hits(store, hits)
    got = store.matrix([hit.key for hit in spelt])  # fill is never given: NaN stays NaN
    key = key_columns(store.cpra_normal_form).key
    absent = absent_hits(spelt, unheld, got.absent)
    held = got.variants.keys.tolist()
    by_key = {hit.key: hit for hit in spelt}  # the matrix's own held keys, in its order
    rows = [[name, *(repr(r) for r in row)] for name, row in zip(held, got.r.tolist(), strict=True)]
    write_table(f"{prefix}.matrix.tsv", [key, *held], rows)
    counts = {
        "matrix": len(held),
        "keys": _write_keys(store, prefix, key, [by_key[name] for name in held]),
        "absent": write_absent(prefix, key, absent, ranked=False),
    }
    return Written(counts, prefix, n_normalised(spelt, unheld), "matrix")
