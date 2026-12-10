"""On-demand LD from pinned pgens, composing the canonical VariantTable (ADR 0100).

`GenotypeReader` satisfies the public `ogquery.ld.Reader` protocol structurally, as
`StoreReader` does: it composes the same `OpenedStore` and `VariantTable` and holds its own
computed-LD half, rather than inheriting the LD Store reader's. From opengwasdb `964ac1b2`'s
`opengwasdb/ld/genotypes/reader.py` (opengwas/ogquery#11; ADR 0002, amended): it needs pgenlib
and threadpoolctl, which only the `genotype` extra installs, and this module imports threadpoolctl,
so only `ogquery.ld.open` on a Genotype Store imports it, after `require_genotype`.
No decoded calls survive a request. Adjustment arrays are read-only mmaps, shared by worker
processes through the page cache.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from threadpoolctl import threadpool_limits

from ogquery.format import CpraNormalForm
from ogquery.ld.format import Codes, InputError, Provenance, REncoding
from ogquery.ld.format.geometry import global_rows, local_rows, position_rows
from ogquery.ld.genotypes.adjust import Block, r
from ogquery.ld.genotypes.layout import (
    KEY,
    MASKED_SINCE,
    READABLE,
    ChromosomeSamples,
    Fileset,
    axis_order_problem,
    chromosome_samples,
    mapped_arrays,
    mask_index,
    mask_selection_problem,
    open_filesets,
    samples_sha256,
    selected_iids,
)
from ogquery.ld.genotypes.pgen import Genotypes, import_pgenlib
from ogquery.ld.store.location import ChunkCache, OpenedStore, open_group
from ogquery.ld.store.reader import record_store_opened
from ogquery.ld.store.tables import VariantRows
from ogquery.ld.store.variants import VariantTable
from ogquery.ld.store.workers import ComponentWorkers

_READ_ROWS = 8192
_BLAS_LOCK = threading.Lock()
_BLAS_CONTROL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ogld_blas")
_blas_users = 0
_blas_control: AbstractContextManager[object] | None = None


def _limit_blas() -> AbstractContextManager[object]:
    control: AbstractContextManager[object] = threadpool_limits(limits=1, user_api="blas")
    control.__enter__()
    return control


@contextmanager
def _one_blas_thread() -> Iterator[None]:
    """Hold every BLAS threadpoolctl controls to one thread while any request runs.

    Only a BLAS threadpoolctl has a controller for is held: OpenBLAS, as Linux's and Windows'
    NumPy wheels carry, and MKL. Where it controls none -- NumPy's macOS 14+ arm64 wheels link
    Accelerate, which it cannot control -- the limit does nothing, and BLAS keeps its own
    threads (ADR 0002, amended).
    """
    global _blas_users, _blas_control
    # The pool is process-wide, and threadpoolctl retains a controlling thread. Both
    # changes run on that same thread; restoration waits for the last active request.
    with _BLAS_LOCK:
        if not _blas_users:
            _blas_control = _BLAS_CONTROL.submit(_limit_blas).result()
        _blas_users += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _blas_users -= 1
            if not _blas_users:
                assert _blas_control is not None
                _BLAS_CONTROL.submit(_blas_control.__exit__, None, None, None).result()
                _blas_control = None


#: The pgen handles kept idle across decodes. A handle keeps the file pages its decode touched,
#: so keeping all 22 EUR pgens' handles added ~830 MB to a whole-genome clump's peak RSS; eight
#: keeps the reuse that matters (a chromosome's components, a chr22 request) within the bound.
_HANDLES_KEPT = 8


class _PgenHandles:
    """Pgen readers leased one to a decoding thread at a time, at most `_HANDLES_KEPT` kept.

    A pgen handle takes ~16 ms to build on the EUR pgens; keeping the handles a request's decodes
    already made is a handle cache, never a decoded call cache. At most one thread holds a handle
    at a time (pgenlib readers are not shared). The idle list is bounded because a handle also
    keeps the pgen file pages its decode touched: all 22 at once measurably grew a clump's peak
    RSS, so the least recently returned handle is closed when the bound is reached. `close`
    closes every idle handle, and a handle leased when `close` runs is closed when its lease ends.
    """

    def __init__(self, filesets: list[Fileset], *, keep: int = _HANDLES_KEPT) -> None:
        if keep < 1:
            raise ValueError(f"at least one pgen handle must be kept idle, not {keep}")
        self._filesets = filesets
        self._keep = keep
        self._idle: list[tuple[int, Genotypes]] = []
        self._lock = threading.Lock()
        self._closed = False

    @contextmanager
    def lease(self, index: int) -> Iterator[Genotypes]:
        with self._lock:
            if self._closed:
                raise InputError(
                    f"{self._filesets[index].pgen}: its Genotype Store reader is closed"
                )
            handle = None
            for at, (fileset, idle) in enumerate(self._idle):
                if fileset == index:
                    handle = idle
                    del self._idle[at]
                    break
        if handle is None:
            handle = Genotypes(self._filesets[index])
        try:
            yield handle
        finally:
            self._release(index, handle)

    def _release(self, index: int, handle: Genotypes) -> None:
        evicted = None
        with self._lock:
            if not self._closed:
                if len(self._idle) >= self._keep:
                    _, evicted = self._idle.pop(0)
                self._idle.append((index, handle))
                keep = True
            else:
                keep = False
        if evicted is not None:
            evicted.close()
        if not keep:
            handle.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for _, handle in idle:
            handle.close()


class GenotypeReader(ComponentWorkers):
    """The query reader interface with computed LD; it composes the variant table and store.

    The variant half is `VariantTable`'s, exactly as `StoreReader` composes it (opengwas/ogld#94),
    and the adjustment data and pgen handles are this class's. A pgen handle serves one decoding
    thread at a time and is kept for the reader's lifetime (pgenlib handles are not shared
    concurrently); `_PgenHandles` leases it and `close()` closes it.
    """

    _opened: OpenedStore
    _encoding: REncoding
    _variant_table: VariantTable
    _ranges: dict[str, tuple[int, int]]
    _filesets: list[Fileset]
    _handles: _PgenHandles
    _arrays: dict[str, npt.NDArray[Any]]
    _chromosomes: dict[str, ChromosomeSamples]
    _query_workers: int
    _closed: bool

    @classmethod
    def open(
        cls, location: str | os.PathLike[str], *, cache_bytes: int | None = None
    ) -> GenotypeReader:
        """Open the Genotype Store at a local path, refusing an LD Store or another kind."""
        cache = ChunkCache(cache_bytes)
        root = open_group(location, cache=cache)
        record = root.attrs.get(KEY)
        provenance = cast(Provenance, record if isinstance(record, dict) else {})
        return cls.from_opened(OpenedStore(root, str(Path(location)), provenance, cache))

    @classmethod
    def from_opened(cls, opened: OpenedStore) -> GenotypeReader:
        """A reader over a root a dispatcher has already opened and named a Genotype Store."""
        root = opened.root
        record = root.attrs.get(KEY)
        if not isinstance(record, dict) or "ld_store" in root.attrs:
            raise InputError(
                f"{opened.location}: not a Genotype Store: missing {KEY} or found ld_store"
            )
        if root.metadata.zarr_format != 3 or record.get("format_version") not in READABLE:
            raise InputError(f"{opened.location}: unsupported Genotype Store format")
        import_pgenlib()
        path = Path(opened.location)
        reader = cls()
        reader._opened = opened
        reader._encoding = REncoding.of(record.get("encoding"))
        reader._variant_table = VariantTable(opened)
        reader._ranges = reader._variant_table.ranges
        reader._filesets = open_filesets(path, record["filesets"])
        reader._handles = _PgenHandles(reader._filesets)
        reader._arrays = mapped_arrays(path, record["arrays"])
        reader._chromosomes = _chromosomes(opened.location, record, reader)
        reader._query_workers = 1
        reader._closed = False
        record_store_opened(reader.cpra_normal_form, reader.release_id)
        return reader

    def request(self) -> AbstractContextManager[object]:
        """One public query holds the one-BLAS-thread guard for its whole duration."""
        return _one_blas_thread()

    def close(self) -> None:
        """Close the reader, the pgen handles it kept, and the ALID mappings its table kept."""
        self._closed = True
        self._handles.close()
        self._variant_table.close()
        self._arrays = {}

    @property
    def location(self) -> str:
        """Where the store was opened from, as the caller named it."""
        return self._opened.location

    @property
    def provenance(self) -> Provenance:
        """The root group's `genotype_store` attribute, as recorded (ld-store §7)."""
        return self._opened.provenance

    @property
    def cpra_normal_form(self) -> CpraNormalForm:
        """The store's identity: sorted before format 0.2.0, CPRA from it (`VariantTable`)."""
        return self._variant_table.cpra_normal_form

    @property
    def release_id(self) -> str:
        """The name a join refusal gives this store: where it was opened from."""
        return self.location

    @property
    def encoding(self) -> REncoding:
        """The encoding the store records, which every code it reads is decoded with (§3)."""
        return self._encoding

    # ------------------------------------------------------- the variant table's reads
    #
    # As in `StoreReader`, their one owner is `ogquery.ld.store.VariantTable` (#94): both readers
    # answer through the table they compose, so neither drifts on an ALID, a region or a locus.

    def rows_of(self, alids: Sequence[str]) -> npt.NDArray[np.int64]:
        return self._variant_table.rows_of(alids)

    def rows_in(self, chrom: str, start: int, stop: int) -> npt.NDArray[np.int64]:
        return self._variant_table.rows_in(chrom, start, stop)

    def region_rows(self, chrom: str, start: int, stop: int) -> npt.NDArray[np.int64]:
        """`rows_in`'s rows, for `region` (ogquery's `Reader.region_rows`; ogquery ADR 0002).

        An LD Store's reader opens its chromosome's Near Band here, before deciding a region holds
        no variant. A Genotype Store has no Near Band: it computes a region's r from the pgens, so
        its region's rows are the variant table's, as `rows_in` reads them."""
        return self.rows_in(chrom, start, stop)

    @property
    def chromosomes(self) -> tuple[str, ...]:
        """The chromosomes the store holds: `VariantTable.names`, in the order it records them."""
        return tuple(self._variant_table.names)

    def chromosome_range(self, chrom: str) -> tuple[int, int]:
        return self._variant_table.chromosome_range(chrom)

    def alids_of(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.str_]:
        return self._variant_table.alids_of(rows)

    def loci_of(
        self, rows: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.str_], npt.NDArray[np.int64]]:
        return self._variant_table.loci_of(rows)

    def variants(self, rows: npt.NDArray[np.int64]) -> VariantRows:
        return self._variant_table.variants(rows)

    # ------------------------------------------------------------ the computed LD half

    def require_partner_rows(self) -> float:
        """The Partner Threshold this sidecar recorded (ld-store §7; partner-rows §3)."""
        return float(self.provenance["t_partner"])

    def t_far_of(self, chrom: str) -> float:
        """`chrom`'s own t_far (`chromosome_samples`): its mask's in a 0.3.0 store, the store's
        before; a chromosome the store does not hold is refused (opengwasdb#538)."""
        return self.chromosome_samples(chrom).t_far

    def chromosome_samples(self, chrom: str) -> ChromosomeSamples:
        """The samples chromosome `chrom` is read from, its n and its Far Threshold with its
        floors (opengwasdb#538). A store before 0.3.0 reads every chromosome from its one sample
        axis, at the store's own n and t_far. A chromosome the store does not hold is refused."""
        try:
            return self._chromosomes[chrom]
        except KeyError:
            raise InputError(f"{self.location}: holds no chromosome {chrom!r}") from None

    def _data(self, rows: npt.NDArray[np.int64], chrom: str) -> Block:
        """The Block of `rows`, all on `chrom`, read from `chrom`'s sample mask alone: a row whose
        fileset is read for another mask is refused, never read as this chromosome's."""
        if self._closed:
            raise InputError(f"{self.location}: Genotype Store reader is closed")
        held = self.chromosome_samples(chrom)
        a = self._arrays
        files = a["fileset"][rows]
        sources = np.unique(files)
        for index in sources:
            if self._filesets[int(index)].mask != held.mask:
                raise InputError(
                    f"{self.location}: {self._filesets[int(index)].pgen.name} is read for sample "
                    f"mask {self._filesets[int(index)].mask}, and chromosome {chrom}'s rows in it "
                    f"for mask {held.mask}: a sample outside a chromosome's mask is never read"
                )
        if len(sources) == 1:
            calls = self._calls(int(sources[0]), a["pgen_row"][rows])
        else:
            calls = np.empty((len(rows), held.n), dtype=np.float64)
            for index in sources:
                at = np.flatnonzero(files == index)
                with self._handles.lease(int(index)) as genotypes:
                    calls[at] = genotypes.rows(a["pgen_row"][rows[at]])
        # Completeness was checked by Variant Set selection. Inputs are pinned on open and
        # immutable thereafter, as for LD arrays; rescanning every dosage costs a full memory
        # pass without adding integrity beyond that contract (ADR 0100).
        return Block(calls, a["projection"][rows], a["norm"][rows], a["sign"][rows])

    def _calls(self, fileset: int, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        source = self._filesets[fileset]
        if len(rows) < _READ_ROWS:
            with self._handles.lease(fileset) as genotypes:
                return genotypes.rows(rows)
        calls = np.empty((len(rows), len(source.subset)), dtype=np.float64)

        def read(bounds: tuple[int, int]) -> None:
            lo, hi = bounds
            with self._handles.lease(fileset) as genotypes:
                genotypes.rows_into(rows[lo:hi], calls[lo:hi])

        bounds = [(lo, min(lo + _READ_ROWS, len(rows))) for lo in range(0, len(rows), _READ_ROWS)]
        # Native pgen decoding releases the GIL. Four disjoint output slices avoid both the
        # serial 95 ms dosage decode and a concatenation-sized copy measured in opengwas/ogld#91.
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="ogld_pgen") as pool:
            list(pool.map(read, bounds))
        return calls

    def adjusted_dosages(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """The standardised, PC-adjusted ALT dosages of `rows`, all on one chromosome, read on
        that chromosome's sample mask: an n x m float64 matrix X, column j the row's dosages with
        the store's covariates regressed out, signed for ALT as its r is and scaled so XᵀX / n is
        the r the store computes for those rows, unrounded and with no pair masked (`pair_r` is
        that r quantised and kept by the store's floors). For a completion panel's
        eigendecomposition (opengwas/opengwasdb#535). Rows on more than one chromosome are
        refused, and so is a store before 0.3.0 (`_one_chromosome`)."""
        rows, held = self._one_chromosome(rows, "adjusted dosages")
        block = self._data(rows, held.chromosome)
        lo, hi = held.basis_rows
        basis = np.asarray(self._arrays["basis"][lo:hi], dtype=np.float64)
        residual = block.calls - block.projection @ basis.T
        scale = block.sign * np.sqrt(held.n) / block.norm
        adjusted: npt.NDArray[np.float64] = (residual * scale[:, None]).T
        return adjusted

    def dosages(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """The dosages of `rows`, all on one chromosome, as decoded from their pgens on that
        chromosome's sample mask: an m x n float64 matrix, unadjusted and unsigned (a count of
        each pgen's ALT, which the row's sign maps to the store's), its columns the samples
        `chromosome_iids` names. They are the calls a build counted alleles over, so a minor
        allele count taken from them is the build's own (opengwas/opengwasdb#535). Refused as
        `adjusted_dosages` is."""
        rows, held = self._one_chromosome(rows, "dosages")
        return self._data(rows, held.chromosome).calls

    def chromosome_iids(self, chrom: str) -> tuple[str, ...]:
        """The IIDs chromosome `chrom` is read for, in the order `dosages` gives its columns: its
        sample mask's, as a fileset read for that mask selects them from its psam (each such
        fileset was held to that selection at open). Refused before 0.3.0."""
        held = self.chromosome_samples(chrom)
        self._require_masks("sample IIDs")
        fileset = next(f for f in self._filesets if f.mask == held.mask)
        return tuple(selected_iids(fileset.psam, fileset.subset.tolist(), _order(fileset)))

    def _one_chromosome(
        self, rows: npt.NDArray[np.int64], what: str
    ) -> tuple[npt.NDArray[np.int64], ChromosomeSamples]:
        """`rows`, checked, and the samples of the one chromosome they are on: rows on more than
        one are refused, as is a store before 0.3.0 (`_require_masks`)."""
        self._require_masks(what)
        rows = self._variant_table.checked_rows(rows)
        chrom, _ = self.loci_of(rows)
        names = np.unique(chrom)
        if len(names) != 1:
            raise InputError(
                f"{self.location}: {what} are read on one chromosome's sample mask, and these "
                f"rows are on {names.tolist()}"
            )
        return rows, self.chromosome_samples(str(names[0]))

    def _require_masks(self, what: str) -> None:
        """Refuse a store before 0.3.0, naming its format: it has no per-chromosome sample masks,
        so every chromosome is read from its one sample axis, and what a CPRA-native read asks of
        it (dosages on a chromosome's own samples) it does not hold. A 0.2.0 store's rows are
        signed for ALT already (opengwas/opengwasdb ADR 0111); a 0.1.0 store's for A1."""
        version = self.provenance.get("format_version")
        if READABLE.index(str(version)) < READABLE.index(MASKED_SINCE):
            raise InputError(
                f"{self.location}: is a Genotype Store of format {version!r}; {what} are read "
                f"from a store of format {MASKED_SINCE} or later, signed for ALT with each "
                "chromosome on its own sample mask (opengwas/opengwasdb#538)"
            )

    def pair_r(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        rows = self._variant_table.checked_rows(rows)
        out = np.full((len(rows), len(rows)), np.nan)
        chrom, position = self.loci_of(rows)
        for name in np.unique(chrom):
            at = np.flatnonzero(chrom == name)
            block = self._data(rows[at], str(name))
            held = self.chromosome_samples(str(name))
            for first in range(0, len(at), 512):
                stop = min(first + 512, len(at))
                values = self._values(
                    r(block[first:stop], block), position[at[first:stop]], position[at], held
                )
                if len(at) == len(rows):
                    out[first:stop] = values
                else:
                    out[np.ix_(at[first:stop], at)] = values
        np.fill_diagonal(out, 1.0)
        return out

    def _values(
        self,
        correlations: npt.NDArray[np.float64],
        row_position: npt.NDArray[np.int64],
        span_position: npt.NDArray[np.int64],
        held: ChromosomeSamples,
    ) -> npt.NDArray[np.float64]:
        codes = self.encoding.quantise(correlations)
        values = self.encoding.dequantise(codes)
        distance = np.abs(row_position[:, None] - span_position)
        p = self.provenance
        stored = self.encoding.stored_mask(
            distance,
            codes,
            near_bp=p["near_bp"],
            far_bp=p["far_bp"],
            far_code_floor=held.far_code_floor,
        )
        values[~stored] = np.nan
        return values

    def region_r(self, start: int, stop: int) -> npt.NDArray[np.float64]:
        rows = self._variant_table.checked_rows(np.arange(start, stop, dtype=np.int64))
        chrom, position = self.loci_of(rows)
        if len(rows) and chrom[0] != chrom[-1]:
            raise InputError(f"{self.location}: a region cannot cross chromosomes")
        out = np.empty((len(rows), len(rows)), dtype=np.float64)
        if not len(rows):
            return out
        held = self.chromosome_samples(str(chrom[0]))
        block = self._data(rows, held.chromosome)
        for first in range(0, len(rows), 128):
            last = min(first + 128, len(rows))
            raw = r(block[first:last], block[first:])
            # Small stripes keep quantisation's temporary arrays in cache. Compute each
            # off-diagonal tile only once, then mirror its codes like the LD Store
            # (opengwas/ogld#91).
            for lo in range(first, last, 16):
                hi = min(lo + 16, last)
                out[lo:hi, first:] = self._values(
                    raw[lo - first : hi - first], position[lo:hi], position[first:], held
                )
            out[first:last, :first] = out[:first, first:last].T
            diagonal = out[first:last, first:last]
            lower = np.tril_indices(last - first, k=-1)
            diagonal[lower] = diagonal.T[lower]
        np.fill_diagonal(out, 1.0)
        return out

    def partner_row(self, chrom: str, row: int) -> tuple[npt.NDArray[np.int32], Codes]:
        start, _ = self.chromosome_range(chrom)
        lead = int(global_rows(row, start))
        position = int(self.loci_of(np.array([lead], dtype=np.int64))[1][0])
        far = self.provenance["far_bp"]
        rows = self.rows_in(chrom, position - far, position + far)
        held = self.chromosome_samples(chrom)
        return self._partners(start, lead, rows, self._data(rows, chrom), held)

    def partner_rows(
        self, chrom: str, local_rows: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], Codes]:
        pairs = [self.partner_row(chrom, int(row)) for row in local_rows]
        indptr = np.r_[0, np.cumsum([len(pair[0]) for pair in pairs])].astype(np.int64)
        if not pairs:
            return indptr, np.empty(0, dtype=np.int32), self.encoding.quantise(np.empty(0))
        return indptr, np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])

    @contextmanager
    def clump_rows(
        self, chrom: str, rows: npt.NDArray[np.int64], window: float
    ) -> Iterator[Callable[[int], tuple[npt.NDArray[np.int32], Codes]]]:
        start, _ = self.chromosome_range(chrom)
        hits = global_rows(rows, start)
        positions = self.loci_of(hits)[1]
        # This is component-local working memory, released when its greedy ends, not a call cache.
        # No non-hit is decoded and no eliminated lead's correlation row is computed.
        block = self._data(hits, chrom)
        held = self.chromosome_samples(chrom)

        def partners(row: int) -> tuple[npt.NDArray[np.int32], Codes]:
            lead = int(global_rows(row, start))
            at = self._locate(hits, lead)
            lo, hi = position_rows(positions, positions[at] - window, positions[at] + window)
            first, last = int(lo), int(hi)
            return self._partners(
                start, lead, hits[first:last], block[first:last], held, positions[first:last]
            )

        yield partners

    def _locate(self, rows: npt.NDArray[np.int64], lead: int) -> int:
        """The index of `lead` in the ascending `rows` of its window, refusing loudly if absent.

        The window comes from the store, so the lead is in it; a store whose positions and rows
        disagree must fail here, naming the ALID, rather than read the neighbouring variant's
        row as the lead's (ld-store §2).
        """
        lo, hi = position_rows(rows, lead, lead)
        if int(hi) - int(lo) != 1:
            alid = str(self.alids_of(np.array([lead], dtype=np.int64))[0])
            raise InputError(f"{self.location}: the lead {alid} is not among its window's rows")
        return int(lo)

    def _partners(
        self,
        start: int,
        lead: int,
        rows: npt.NDArray[np.int64],
        block: Block,
        held: ChromosomeSamples,
        position: npt.NDArray[np.int64] | None = None,
    ) -> tuple[npt.NDArray[np.int32], Codes]:
        at = self._locate(rows, lead)
        codes = self.encoding.quantise(r(block[at : at + 1], block))[0]
        if position is None:
            position = self.loci_of(rows)[1]
        distance = np.abs(position - position[at])
        p = self.provenance
        keep = (rows != lead) & self.encoding.partner_mask(
            distance,
            codes,
            near_bp=p["near_bp"],
            far_bp=p["far_bp"],
            partner_code_floor=held.partner_code_floor,
            far_code_floor=held.far_code_floor,
        )
        return local_rows(rows[keep], start).astype(np.int32), codes[keep]


def _chromosomes(
    location: str, record: dict[str, Any], reader: GenotypeReader
) -> dict[str, ChromosomeSamples]:
    """Each chromosome's samples, checked against the filesets that read them (opengwasdb#538).

    Before 0.3.0 every chromosome is read from the one sample axis at the store's n and t_far.
    From it, the store must record exactly the chromosomes its variant table holds, and each
    fileset must read exactly its mask's samples: as many as the mask holds, and the same IIDs
    (their SHA-256, as `panel.samples_sha256` hashes them). A fileset read for a sample outside
    its mask is refused here, naming it, so no request can read that sample as a genotype.
    """
    basis = reader._arrays["basis"].shape[0]
    held = chromosome_samples(record)
    if held is None:
        return {
            name: ChromosomeSamples(
                name, 0, basis, None, None, (0, basis), record["panel"].get("samples_sha256"),
                float(record["t_far"]), int(record["far_code_floor"]),
                int(record["partner_code_floor"]),
            )
            for name in reader._ranges
        }
    if set(held) != set(reader._ranges):
        raise InputError(
            f"{location}: records the samples of chromosomes {sorted(held)}, and its variant "
            f"table holds {sorted(reader._ranges)}"
        )
    for samples in held.values():
        if samples.basis_rows[1] > basis:
            raise InputError(f"{location}: mask {samples.mask}'s basis rows are outside basis.npy")
    masks = list(record["sample_masks"])
    axis = _axis(location, record, reader._filesets, masks)
    for fileset in reader._filesets:
        _check_mask(location, fileset, masks, axis)
    return held


def _axis(
    location: str, record: dict[str, Any], filesets: list[Fileset], masks: list[dict[str, Any]]
) -> list[str]:
    """The sample axis's IIDs, in its order: the selection of the first fileset read for a mask
    of the whole axis (`panel.n` samples, `panel.samples_sha256`'s), which a store must have, read
    in its psam's own order (`axis_order_problem`), so the axis is the psam's, not its own."""
    n, digest = record["panel"]["n"], record["panel"]["samples_sha256"]
    for fileset in filesets:
        if fileset.mask < len(masks) and masks[fileset.mask]["n"] == n:
            problem = axis_order_problem(fileset.subset.tolist(), _order(fileset))
            if problem is not None:
                raise InputError(
                    f"{location}: {fileset.pgen.name} sets the sample axis and {problem}; the "
                    "axis is the psam's own order (ADR 0113, decision 1)"
                )
            axis = selected_iids(fileset.psam, fileset.subset.tolist(), _order(fileset))
            if samples_sha256(axis) != digest:
                raise InputError(
                    f"{location}: {fileset.psam.name}'s samples read for {fileset.pgen.name} are "
                    "not the sample axis panel.samples_sha256 records"
                )
            return axis
    raise InputError(f"{location}: no fileset is read for the whole sample axis")


def _order(fileset: Fileset) -> list[int] | None:
    return None if fileset.order is None else fileset.order.tolist()


def _check_mask(
    location: str, fileset: Fileset, masks: list[dict[str, Any]], axis: list[str]
) -> None:
    """`fileset` is read for exactly its mask's samples, at the mask's positions on the axis and
    in their order (`mask_selection_problem`), or refused naming it and its mask, before any call
    is decoded. A fileset none of whose rows the store kept is held to its mask too."""
    try:
        mask = masks[mask_index(fileset.mask, len(masks), f"{fileset.pgen.name}'s sample mask")]
    except ValueError as broken:
        raise InputError(f"{location}: {broken}") from broken
    if len(fileset.subset) != int(mask["n"]):
        raise InputError(
            f"{location}: {fileset.pgen.name} is read for {len(fileset.subset)} samples, and its "
            f"sample mask {fileset.mask} holds {mask['n']}: a sample outside a chromosome's mask "
            "is never read as a genotype"
        )
    read = selected_iids(fileset.psam, fileset.subset.tolist(), _order(fileset))
    if samples_sha256(read) != mask["samples_sha256"]:
        raise InputError(
            f"{location}: {fileset.psam.name}'s samples read for {fileset.pgen.name} are not its "
            f"sample mask {fileset.mask}'s (their SHA-256 differs): a sample outside a "
            "chromosome's mask is never read as a genotype"
        )
    problem = mask_selection_problem(read, axis, mask["samples"])
    if problem is not None:
        raise InputError(
            f"{location}: {fileset.pgen.name}, sample mask {fileset.mask}, {problem}: a sample "
            "outside a chromosome's mask is never read as a genotype"
        )
