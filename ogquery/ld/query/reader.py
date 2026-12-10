"""The reader interface the four queries name (opengwas/ogld#91).

`ogquery.ld.store.StoreReader` and `ogquery.ld.genotypes.reader.GenotypeReader` both satisfy it
structurally: one reads materialised arrays, the other computes the same answers from pinned pgens.
The queries depend on this seam only, so neither reader has to be the other's base class.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ogquery.format import CpraNormalForm
from ogquery.ld.format import Codes, Provenance, REncoding
from ogquery.ld.store.tables import VariantRows


@runtime_checkable
class Reader(Protocol):
    """What a query reads: the store's facts, its variants, its pair answers and its rows.

    `_query_workers` and `_set_query_workers` are the component pool's size; `clump` reads it
    from here so no query signature carries a thread count (reader of either kind holds it).
    """

    _query_workers: int

    @property
    def location(self) -> str: ...

    @property
    def provenance(self) -> Provenance: ...

    @property
    def encoding(self) -> REncoding: ...

    def close(self) -> None: ...

    def request(self) -> AbstractContextManager[object]:
        """What one public query holds for its duration: the genotype reader's BLAS bound, and
        nothing for an LD Store, whose reads decode stored codes."""
        ...

    def _set_query_workers(self, requested: int) -> None: ...

    def rows_of(self, alids: Sequence[str]) -> npt.NDArray[np.int64]: ...

    def rows_in(self, chrom: str, start: int, stop: int) -> npt.NDArray[np.int64]:
        """The rows on `chrom` in [start, stop], from the variant table alone: what `variants_in`,
        `count_in` and `has` read, opening no LD component."""
        ...

    def region_rows(self, chrom: str, start: int, stop: int) -> npt.NDArray[np.int64]:
        """`rows_in`'s rows, for `region`: a reader opens here what its region read needs, and
        refuses what it cannot read, before deciding a region holds no variant (ogquery#2)."""
        ...

    def chromosome_range(self, chrom: str) -> tuple[int, int]: ...

    @property
    def chromosomes(self) -> tuple[str, ...]:
        """The chromosomes the store holds: its variant table's labels, in its recorded order."""
        ...

    def alids_of(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.str_]: ...

    def loci_of(
        self, rows: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.str_], npt.NDArray[np.int64]]: ...

    def variants(self, rows: npt.NDArray[np.int64]) -> VariantRows: ...

    @property
    def cpra_normal_form(self) -> CpraNormalForm: ...

    @property
    def release_id(self) -> str: ...

    def pair_r(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]: ...

    def region_r(self, start: int, stop: int) -> npt.NDArray[np.float64]: ...

    def require_partner_rows(self) -> float: ...

    def t_far_of(self, chrom: str) -> float:
        """The Far Threshold every pair on `chrom` is kept by: the store's own t_far, but for a
        chromosome a Genotype Store of 0.3.0 reads from its own sample mask, whose t_far is its
        mask's (opengwasdb#538). A request on `chrom` is judged, and its Bound published, by it."""
        ...

    def partner_rows(
        self, chrom: str, local_rows: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], Codes]: ...

    def clump_rows(
        self, chrom: str, rows: npt.NDArray[np.int64], window: float
    ) -> AbstractContextManager[Callable[[int], tuple[npt.NDArray[np.int32], Codes]]]: ...
