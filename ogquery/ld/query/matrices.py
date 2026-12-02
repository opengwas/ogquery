"""LD matrices: for a list of ALIDs, and for a region (ld-store §8; ogld#4).

Both return one signed-r matrix (owner, 7 November 2026). Every pair the store does not
hold is NaN, the Bound and Not Measured alike, and the matrix's positions and t_far say
which (`LDMatrix.kinds`). A caller's `fill` replaces exactly those cells, in this module
and nowhere else, and is recorded on the result, so a filled cell is never mistaken for a
stored one. The store itself is never written.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ogquery.identity import normalise_chromosome
from ogquery.ld.format import judge_region
from ogquery.ld.query.reader import Reader
from ogquery.ld.query.requests import absent_chromosomes, holds_chromosome, published_t_far
from ogquery.ld.query.results import LDMatrix, LDMatrixByChromosome


def matrix(reader: Reader, alids: Sequence[str], *, fill: float | None) -> LDMatrix:
    """The signed-r matrix of the present `alids`, in request order (ld-store §8; ogld#4).

    Unstored pairs are NaN, replaced by `fill` only when the caller passed one. Never a
    refusal: a pair more than far_bp apart is a NaN whose kind is Not Measured.
    """
    found = reader.rows_of(alids)
    absent = tuple(alid for alid, row in zip(alids, found, strict=True) if row < 0)
    rows = found[found >= 0]
    named = absent_chromosomes(reader, absent)
    return _ld_matrix(reader, rows, reader.pair_r(rows), absent, fill, named)


def region(reader: Reader, chrom: str, centre: int, radius: int, *, fill: float | None) -> LDMatrix:
    """The signed-r matrix of every variant with |position − centre| ≤ radius on `chrom`,
    in genomic order (ld-store §8; ogld#4). Refused unless 2 × radius ≤ far_bp."""
    judge_region(radius=radius, far_bp=reader.provenance["far_bp"]).raise_if_refused()
    name = normalise_chromosome(chrom)
    rows = reader.region_rows(name, centre - radius, centre + radius)
    # The region's rows are contiguous, so the reader reads each one as one slice (ogld#14).
    start, stop = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
    # An empty region still names its chromosome, whose t_far bounds it (opengwasdb#538).
    named = [name] if holds_chromosome(reader, name) else []
    return _ld_matrix(reader, rows, reader.region_r(start, stop), (), fill, named)


def _ld_matrix(
    reader: Reader,
    rows: npt.NDArray[np.int64],
    r: npt.NDArray[np.float64],
    absent: tuple[str, ...],
    fill: float | None,
    named: list[str],
) -> LDMatrix:
    """The matrix `r` of `rows`, with the caller's `fill`, if any, in place of every NaN:
    written in place, so a query holds one float64 copy of its result (ogld#14). Its t_far is
    that of every chromosome the request names: its rows' and `named` (an Absent key's, or an
    empty region's), so a Bound is never published at a floor its chromosome is not kept at."""
    if fill is not None:
        r[np.isnan(r)] = float(fill)
    p = reader.provenance
    variants = reader.variants(rows)
    chromosomes = sorted({*variants.chrom.tolist(), *named})
    held = {str(c): reader.t_far_of(str(c)) for c in chromosomes}
    t_far = published_t_far(reader, held)
    if len(set(held.values())) > 1:
        return LDMatrixByChromosome(
            r, variants, absent, t_far, p["near_bp"], p["far_bp"], fill, t_far_by_chromosome=held
        )
    return LDMatrix(r, variants, absent, t_far, p["near_bp"], p["far_bp"], fill)
