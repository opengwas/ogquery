"""What a query returns: an LD matrix, a proxies table, a clumping (ld-store §8, §9).

Each is a frozen dataclass of numpy arrays plus the store facts that make it
self-describing: t_far and the distances the store measured. So a result read on its own
still says what every unstored pair means, and no second matrix is needed for it (owner,
7 November 2026).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from ogquery.identity import chromosome_rank
from ogquery.ld.format import answer_kinds
from ogquery.ld.store.tables import VariantRows, check_columns, columns_of


@dataclass(frozen=True)
class LDMatrix:
    """One signed-r matrix over `variants`, rows and columns in the same order (ld-store §8).

    `r[i, j]` is the Stored r of variants i and j, signed for each one's A1 in a sorted store
    and for its ALT in a CPRA store (ld-store §3), with 1 on the diagonal. A pair the store
    does not hold is NaN, unless the caller passed `fill`, in which case it is `fill`, recorded
    here. `absent` lists the requested ALIDs outside the
    Variant Set; they are not rows. `kinds()` says which answer each cell is, on a matrix
    made without a fill.
    """

    r: npt.NDArray[np.float64]
    variants: VariantRows
    absent: tuple[str, ...]
    t_far: float
    near_bp: int
    far_bp: int
    fill: float | None

    def __post_init__(self) -> None:
        if self.r.shape != (len(self.variants), len(self.variants)):
            raise ValueError(f"r is {self.r.shape}, but there are {len(self.variants)} variants")

    def kinds(self) -> npt.NDArray[np.str_]:
        """The `AnswerKind` value of every cell: stored, bound or not_measured (ld-store §8).

        Recovered from the variants' chromosomes and positions and their t_far (each one's
        chromosome's, `row_t_far`), and defined only
        for a matrix made without a fill: a filled cell cannot be told from a stored one,
        so a filled matrix raises rather than mislabel. Ask for the matrix with fill=None.
        """
        if self.fill is not None:
            raise ValueError(
                f"this matrix was made with fill={self.fill}, and a filled cell cannot be told "
                "from a stored one; kinds() needs the matrix made with fill=None"
            )
        return answer_kinds(
            self.r,
            chrom=self.variants.chrom,
            position=self.variants.position,
            t_far=self.row_t_far(),
            near_bp=self.near_bp,
            far_bp=self.far_bp,
        )

    def row_t_far(self) -> float | npt.NDArray[np.float64]:
        """The t_far each row's unstored far pairs are bounded by: `t_far`, for every row."""
        return self.t_far


@dataclass(frozen=True)
class LDMatrixByChromosome(LDMatrix):
    """An `LDMatrix` over chromosomes whose t_far differ: a Genotype Store of 0.3.0 reads a
    chromosome from its own sample mask, at its own t_far (opengwasdb#538). `t_far` is the
    largest, which bounds every unstored pair; `t_far_by_chromosome` gives each chromosome's,
    which `kinds()` labels its cells by. A matrix of one t_far is a plain `LDMatrix` of it."""

    t_far_by_chromosome: Mapping[str, float] = field(default_factory=dict)

    def row_t_far(self) -> float | npt.NDArray[np.float64]:
        held = self.t_far_by_chromosome
        return np.array([held[str(c)] for c in self.variants.chrom], dtype=np.float64)


@dataclass(frozen=True)
class Proxies:
    """Every proxy of each query variant: one row per (query, proxy) pair (ld-store §9).

    A proxy is another Variant Set variant within the window whose r̂² reaches the query
    chromosome's threshold in `r2_by_chromosome`; a variant is never its own proxy. `r2_min` is
    the requested scalar, or None when each chromosome's own t_far was requested. Rows are grouped
    by query in request order, then by
    r² descending, distance ascending and proxy key. `r` is signed for each variant's ALT in a
    CPRA store (format 0.3.0) and for its A1 in a sorted one (ld-store §3); `distance` is
    |position difference| in bp.
    """

    query: npt.NDArray[np.str_]
    proxy: npt.NDArray[np.str_]
    r: npt.NDArray[np.float64]
    r2: npt.NDArray[np.float64]
    distance: npt.NDArray[np.int64]
    absent: tuple[str, ...]
    r2_min: float | None
    window_bp: float
    t_far: float
    r2_by_chromosome: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_columns(self)

    def __len__(self) -> int:
        return len(self.r)

    def columns(self) -> dict[str, npt.NDArray[np.generic]]:
        return columns_of(self)


@dataclass(frozen=True)
class Clumps:
    """A greedy clumping of the requested variants: one row per present variant (ogld#6).

    In request order. `lead` is the ALID of the clump the variant joined (its own for a
    lead) and `r` its signed r with that lead (1 for a lead). Clumping is strongest
    score first, ties by genomic order then ALID, and a variant joins the strongest lead
    it reaches at r̂² above its chromosome's threshold in `r2_by_chromosome` and distance
    < `window_bp`, as plink2 does. `r2` is the requested scalar, or None when each chromosome's
    own t_far was requested.

    Given p-values (`LDStore.clump`'s `p`, `p1`, `p2`) a variant has a row only if it clumped.
    `above_p2` names the requested variants with p >= p2, which plink2 leaves out, and `unled`
    those with p1 <= p < p2 that no lead reached; each is counted apart from `absent` (not in the
    Variant Set) and from the other. Both are empty when no p-values were given.
    """

    alid: npt.NDArray[np.str_]
    chrom: npt.NDArray[np.str_]
    position: npt.NDArray[np.int64]
    score: npt.NDArray[np.float64]
    lead: npt.NDArray[np.str_]
    r: npt.NDArray[np.float64]
    absent: tuple[str, ...]
    r2: float | None
    window_bp: float
    r2_by_chromosome: Mapping[str, float] = field(default_factory=dict)
    above_p2: tuple[str, ...] = ()
    unled: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        check_columns(self)

    def __len__(self) -> int:
        return len(self.alid)

    def columns(self) -> dict[str, npt.NDArray[np.generic]]:
        return columns_of(self)

    def leads(self) -> npt.NDArray[np.str_]:
        """The lead ALIDs, strongest first, ties by genomic order then ALID (ogld#6): the
        order the greedy pass took them in, by the engine's order of the columns a result
        holds: chromosome (`opengwasdb.variants.normalise.chromosome_rank`), position, then ALID
        bytewise, which is `opengwasdb.variants.axis.alid_sort_key`'s order for every ALID a Store
        holds, never one re-formed from an ALID's alleles."""

        def key(i: int) -> tuple[float, int, int, str]:
            rank = chromosome_rank(str(self.chrom[i]))
            return (-float(self.score[i]), rank, int(self.position[i]), str(self.alid[i]))

        order = sorted(np.flatnonzero(self.lead == self.alid).tolist(), key=key)
        return self.alid[np.array(order, dtype=np.int64)]
