"""`LDStore`: the object a caller queries (ld-store §8, §9).

The four queries are methods of one opened store, because each needs the same state:
the reader, t_far and the distances the store measured. That keeps the interface to
`ogquery.ld.open` and four calls, while the reader, the codes and the refusal rules stay
behind it. Each method delegates to a module of its own, so the tickets that implement
them (ogld#4: matrices; ogld#6: proxies and clumping) edit different files.

Two reads answer what a store holds before any r is read: `variants_in` (and its count,
`count_in`) for a region, and `has` for a list of ALIDs (ogld#79; ogquery#2).

An `LDStore` reads through the `Reader` protocol, so a reader of either kind plugs into it: the LD
Store's `StoreReader`, or a Genotype Store's `GenotypeReader`, which computes r from the pgens the
store pins and needs the `genotype` extra (opengwas/ogquery#11; ADR 0002, amended). `open` reads the
root once and hands it to the reader of its kind.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Final, Literal, cast

import numpy as np
import numpy.typing as npt

from ogquery.format import CpraNormalForm
from ogquery.identity import normalise_chromosome
from ogquery.ld.format import InputError, Provenance
from ogquery.ld.format.identity import FormHolder, require_ld_joinable
from ogquery.ld.query import clumping, matrices
from ogquery.ld.query import proxies as proxies_query
from ogquery.ld.query.kind import GENOTYPE, open_kind
from ogquery.ld.query.reader import Reader
from ogquery.ld.query.results import Clumps, LDMatrix, Proxies
from ogquery.ld.store.location import OpenedStore
from ogquery.ld.store.reader import StoreReader, opened_ld
from ogquery.ld.store.tables import VariantRows
from ogquery.opening import is_http, require_genotype

#: Proxies' window when a caller gives none, in kb (ogld's); the LD operations cap it at a store's
#: far_bp (`ogquery.ld.operations`).
PROXIES_KB: Final = 10_000


class LDStore:
    """An opened LD Store. Get one from `ogquery.ld.open`."""

    def __init__(
        self, reader: Reader, *, kind: Literal["ld_store", "genotype_store"] | None = None,
    ) -> None:
        self._reader = reader
        self._kind = kind

    @property
    def kind(self) -> Literal["ld_store", "genotype_store"] | None:
        """The root attribute that identified an opened store, None for an unlabelled reader."""
        return self._kind

    @property
    def provenance(self) -> Provenance:
        """The store's provenance, as recorded (ld-store §7)."""
        return self._reader.provenance

    def close(self) -> None:
        """Close the store's reader: its chunk cache and companion, or a Genotype Store's pgen
        handles and ALID mappings. Closing twice is closing once, as a reader's `close` is."""
        self._reader.close()

    def __enter__(self) -> LDStore:
        return self

    def __exit__(self, kind: object, value: object, traceback: object) -> None:
        self.close()

    @property
    def cpra_normal_form(self) -> CpraNormalForm:
        """The store's identity (ld-store §2, §7; `ogquery.ld.format.identity`): `SORTED_FORM`
        for a sorted store, whose r is signed for A1, and a CPRA store's recorded form, whose r
        is signed for ALT. `ogquery.ld.format.require_ld_joinable` compares it with a release's."""
        return self._reader.cpra_normal_form

    @property
    def release_id(self) -> str:
        """The name a join refusal gives this store: where it was opened from."""
        return self._reader.release_id

    def _joined(self, release: FormHolder | None) -> None:
        """Refuse, before any key is looked up, a `release` whose keys this store's cannot be
        compared with (`require_ld_joinable`, opengwasdb ADR 0108 §9): a 0.4.0 release needs a
        CPRA store on its sequence, a 0.3 release a sorted one. A caller passing no release
        looks up keys it vouches for itself."""
        if release is not None:
            require_ld_joinable(release, self)

    @property
    def t_far(self) -> float:
        """The Far Threshold this store recorded (ld-store §3): every answer's, but on a
        chromosome a Genotype Store of 0.3.0 reads from its own sample mask, whose own is
        `t_far_of`'s (opengwasdb#538)."""
        return self._reader.provenance["t_far"]

    def t_far_of(self, chrom: str) -> float:
        """The Far Threshold of `chrom`'s pairs, which a request on it is judged by and its
        unstored pairs are bounded by: `t_far`, but for a chromosome a 0.3.0 Genotype Store reads
        from its own sample mask, whose mask's it is (opengwasdb#538). `chrom` is normalised as
        `region`'s is."""
        return self._reader.t_far_of(normalise_chromosome(chrom))

    @property
    def t_partner(self) -> float:
        """The Partner Threshold this store recorded (ld-store §7; partner-rows §3): the smallest
        r² a request within `near_bp` may ask for, as `t_far` is beyond it. A store that holds no
        Partner Rows, as every 0.1.0 LD Store, records none, and is refused here with the
        `InputError` `clump` and `proxies` refuse it with, naming the missing component: a
        `PartnerRowsMissing` (`ogquery.ld.store.reader`)."""
        return self._reader.require_partner_rows()

    @property
    def chromosomes(self) -> tuple[str, ...]:
        """The chromosomes the store holds, as its variant table records them and in its order:
        each one `t_far_of` answers for."""
        return self._reader.chromosomes

    @property
    def near_bp(self) -> int:
        """The distance up to which the store holds every pair (ld-store §7)."""
        return self._reader.provenance["near_bp"]

    @property
    def far_bp(self) -> int:
        """The distance up to which the store measured pairs (ld-store §7)."""
        return self._reader.provenance["far_bp"]

    def matrix(
        self, alids: Sequence[str], *, fill: float | None = None, release: FormHolder | None = None
    ) -> LDMatrix:
        """The signed-r matrix of `alids`, in request order; NaN where unstored unless `fill`.
        Given the `release` the keys come from, the join guard runs first (`_joined`)."""
        self._joined(release)
        with self._reader.request():
            return matrices.matrix(self._reader, alids, fill=fill)

    def region(
        self, chrom: str, centre: int, radius: int, *, fill: float | None = None
    ) -> LDMatrix:
        """The signed-r matrix within `radius` bp of `centre`; refused if radius > far_bp / 2."""
        with self._reader.request():
            return matrices.region(self._reader, chrom, centre, radius, fill=fill)

    def proxies(
        self,
        alids: Sequence[str],
        *,
        r2: float | None = 0.8,
        kb: float = PROXIES_KB,
        release: FormHolder | None = None,
    ) -> Proxies:
        """Each key's proxies at r̂² ≥ r2 within kb × 1,000 bp, with signed r. `r2=None`
        uses each named chromosome's own `t_far_of`; the default remains 0.8. The result reports
        the request scalar in `r2_min` and every threshold in `r2_by_chromosome`. Given the
        `release` the keys come from, the join guard runs first (`_joined`)."""
        self._joined(release)
        with self._reader.request():
            return proxies_query.proxies(self._reader, alids, r2=r2, kb=kb)

    def clump(
        self,
        alids: Sequence[str],
        score: npt.ArrayLike,
        *,
        r2: float | None,
        kb: float,
        p: npt.ArrayLike | None = None,
        p1: float | None = None,
        p2: float | None = None,
        release: FormHolder | None = None,
    ) -> Clumps:
        """Clump `alids` by `score`: join at r̂² > r2, within kb × 1,000 bp, as plink2 does.
        The required `r2` may be None to use each named chromosome's own `t_far_of`; the result
        reports the request scalar in `r2` and every threshold in `r2_by_chromosome`.
        Given `p` (one p-value per ALID) with `p1` and `p2`, as plink2's `--clump-p1` and
        `--clump-p2`: only a hit with p < p1 may lead, one with p < p2 may join, and one with
        p >= p2 is named in `Clumps.above_p2`; the three are given together or not at all.
        Given the `release` the keys come from, the join guard runs first (`_joined`): an opened
        `StoreRelease` will do, or a `ReleaseForm(release_id, cpra_normal_form)` without one."""
        self._joined(release)
        with self._reader.request():
            return clumping.clump(self._reader, alids, score, r2=r2, kb=kb, p=p, p1=p1, p2=p2)

    def variants_in(self, chrom: str, start: int, stop: int) -> VariantRows:
        """The Variant Set's variants on `chrom` with start ≤ position ≤ stop, in genomic order.

        What a `region` would hold, read from the variant table alone, so a caller can see how
        large a region is before it asks for its r (ogld#79). It judges no radius: unlike
        `region`, nothing here reads a pair, so no far_bp limit applies. `chrom` is normalised
        as `region` normalises it (`chr22` is `22`); a range with start > stop is an
        `InputError`, never an empty answer.
        """
        chrom, start, stop = _range(chrom, start, stop)
        with self._reader.request():
            return self._reader.variants(self._reader.rows_in(chrom, start, stop))

    def count_in(self, chrom: str, start: int, stop: int) -> int:
        """How many variants `variants_in` would return: their positions read, no string column."""
        chrom, start, stop = _range(chrom, start, stop)
        with self._reader.request():
            return len(self._reader.rows_in(chrom, start, stop))

    def has(self, alids: Sequence[str]) -> npt.NDArray[np.bool_]:
        """Whether the Variant Set holds each ALID, in request order (ogld#79).

        True exactly where `matrix`, `proxies` and `clump` find the ALID present, and False where
        they report it absent, a malformed ALID included. An indel spelt reference first is
        refused (`ogquery.alid.ReferenceFirstIndel`), as those queries refuse it, rather than
        answered False: the store would hold that variant under its sorted ALID. So is an SNV
        spelt with its alleles reversed (`ogquery.alid.ReversedSnv`), and in a CPRA store a CPRA
        whose REF and ALT swapped the store holds.
        """
        with self._reader.request():
            found: npt.NDArray[np.bool_] = self._reader.rows_of(alids) >= 0
            return found


def _range(chrom: str, start: int, stop: int) -> tuple[str, int, int]:
    """A region's chromosome, normalised, and its whole-number bounds, start ≤ stop; else an
    `InputError` naming what is wrong."""
    for name, value in (("start", start), ("stop", stop)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise InputError(f"{name} is a whole-number position, not {value!r}")
    if start > stop:
        raise InputError(f"a region's start is at most its stop: start {start}, stop {stop}")
    return normalise_chromosome(chrom), int(start), int(stop)


def open(location: str | os.PathLike[str], *, cache_bytes: int | None = None) -> LDStore:
    """Open the LD Store at a local path or an HTTP(S) URL, or the Genotype Store at a local path
    (ld-store §1; ogld#4).

    The store keeps at most `cache_bytes` of the chunks and shard indexes its reads fetch, 4 GiB
    if None, and none if 0; anything but an int ≥ 0 is an `InputError` (ld-store §10; ogld#32).
    A URL needs the `http` extra (`pip install ogquery[http]`). An LD Store is read by
    `StoreReader`; a Genotype Store by `GenotypeReader`, imported only when one is opened, and
    only with the `genotype` extra (`pip install ogquery[genotype]`): without it this raises
    `ogquery.opening.GenotypeExtraMissing`, naming the extra. A Genotype Store is read from local
    files only: its reader finds the pgens it pins by path, relative to its root, and memory-maps
    its arrays (opengwasdb's `docs/spec/genotype-store.md`), so an http(s) URL whose root is one is
    an `InputError` saying so -- before the extra is checked, which would not make it readable."""
    kinded = open_kind(location, cache_bytes=cache_bytes)
    reader: Reader
    if kinded.kind == GENOTYPE:
        if is_http(kinded.location):
            raise InputError(
                f"{kinded.location} is a Genotype Store, which is read from a local path only: "
                "the pgens it pins and its sidecar arrays are local files, which its reader opens "
                "by path and memory-maps, so it cannot be read over HTTP(S)"
            )
        require_genotype(kinded.location)
        from ogquery.ld.genotypes.reader import GenotypeReader

        record = kinded.record()
        provenance = cast(Provenance, record if isinstance(record, dict) else {})
        reader = GenotypeReader.from_opened(
            OpenedStore(kinded.root, kinded.location, provenance, kinded.cache)
        )
    else:
        reader = StoreReader.from_opened(opened_ld(kinded.root, kinded.location, kinded.cache))
    return LDStore(reader, kind=kinded.kind)
