"""LD Stores: per-ancestry LD for clumping, proxies and LD matrices, read side (ogquery#2).

The read path of opengwasdb's `opengwasdb.ld`, moved here from opengwasdb `c8ebe4ca`
(ADR 0002), and the Genotype Store's reader from `964ac1b2` (opengwas/ogquery#11). The public
surface (opengwasdb's `docs/spec/ld-store.md` §8, §9):

    store = ogquery.ld.open(path_or_url, cache_bytes=None)  # LDStore; keeps 4 GiB of chunks
    store.matrix(alids, fill=None)                  # LDMatrix: signed r, NaN where unstored
    store.region(chrom, centre, radius, fill=None)  # LDMatrix; radius ≤ far_bp / 2
    store.proxies(alids, r2=0.8, kb=10_000)         # Proxies; r2=None uses each chromosome's
    store.clump(alids, score, r2=..., kb=...)       # Clumps; own t_far, reported per chromosome
    store.variants_in(chrom, start, stop)           # Variants; count_in is its length
    store.has(alids)                                # bool per ALID

A request the store cannot answer exactly raises `Refusal`, naming its reason. The LD operations
as the Data API applies them, validated, judged and answered in stages, are
`ogquery.ld.operations` (ogquery#80). An http(s)
URL needs the `http` extra (`pip install ogquery[http]`), and a Genotype Store, whose answers
are computed from the pgens it pins, the `genotype` extra (`pip install ogquery[genotype]`); a
Genotype Store is opened from a local path only.
Building and validating are opengwasdb's.
"""

from ogquery.ld.format import AnswerKind, InputError, Provenance, Refusal, RefusalReason
from ogquery.ld.query import Clumps, LDMatrix, LDStore, Proxies, Reader, open
from ogquery.ld.store import Variants

__all__ = [
    "AnswerKind",
    "Clumps",
    "InputError",
    "LDMatrix",
    "LDStore",
    "Provenance",
    "Proxies",
    "Reader",
    "Refusal",
    "RefusalReason",
    "Variants",
    "open",
]
