"""The orders a query's rows are given in, decided once for every reader (#59).

ogdb-api and opengwasr's Local Source answer the same questions and must order them the same
way, so the rules live here and both call them:

- `strength`: a hit's |z|, by which `top_hits(rank="strength")` ranks each Analysis's hits;
  a missing z is weaker than any.
- `rank_top_hits`: which of a record's hits `top_hits` keeps under a `limit`, and in what
  order, by strength within each Analysis or in genome order (`Rank`).
- `strongest_first`: that order by strength, as rows, for a caller with more columns to order
  (`ogquery.clumped`).
- `genome_key`: genome order over resolved rows -- chromosome, position, then the alleles --
  which is the Variant Index order a release's Variant Table is sorted in (spec §4.0), so rows
  of one release sorted by it stand in `variant_index` order.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from numbers import Integral
from typing import Literal, overload

import numpy as np

from ogquery.associations import Associations
from ogquery.identity import chromosome_sort_key

#: How `top_hits` orders, and limits, the hits it returns.
#: ``"genome"``: in genomic order, ``(analysis_index, variant_index)``, the order a Top-Hit
#: tier is stored in; `limit` keeps the answer's first rows in that order.
#: ``"strength"``: each Analysis's hits strongest first (`strength`), ties in Variant Index
#: order; `limit` keeps each Analysis's strongest, as the Data API does (ogdb-api#24).
Rank = Literal["genome", "strength"]
RANKS: tuple[Rank, ...] = ("genome", "strength")

#: What a missing z ranks as: below every |z|, so it is the weakest hit.
MISSING_STRENGTH = -1.0


@overload
def strength(z: float) -> float: ...


@overload
def strength(z: np.ndarray) -> np.ndarray: ...


def strength(z: float | np.ndarray) -> float | np.ndarray:
    """|z| as float64, `MISSING_STRENGTH` where z is NaN (a missing association): the weakest.

    One z gives a float, an array an array of the same shape.
    """
    magnitude = np.abs(np.asarray(z, dtype=np.float64))
    ranked = np.where(np.isnan(magnitude), MISSING_STRENGTH, magnitude)
    if ranked.ndim == 0:
        return float(ranked)
    return ranked


def strongest_first(found: Associations, limit: int | None) -> np.ndarray:
    """The rows of `found` that ``rank="strength"`` keeps, in its order: Analyses in index order,
    each one's rows strongest first (`strength`), ties in Variant Index order, at most `limit`."""
    analysis = found.analysis_index
    order = np.lexsort((found.variant_index, -strength(found.z), analysis))
    if limit is None or not len(order):
        return order
    grouped = analysis[order]
    starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
    sizes = np.diff(np.r_[starts, len(order)])
    within = np.arange(len(order)) - np.repeat(starts, sizes)
    return order[within < limit]


def rank_top_hits(found: Associations, *, limit: int | None, rank: Rank) -> Associations:
    """`found`, a record in genomic order, ordered and limited as `rank` says (`Rank`), with
    `truncated` saying whether the limit left any hit out.

    Under ``"genome"`` the limit is the answer's: its first `limit` rows. Under
    ``"strength"`` it is each Analysis's: the `limit` strongest of each, a missing z the
    weakest. No limit keeps every hit, and nothing is truncated.
    """
    if rank not in RANKS:
        raise ValueError(f"rank is one of {list(RANKS)}, not {rank!r}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit is a count of hits, at least 0, not {limit}")
    if rank == "genome":
        kept = found.head(limit)
        return replace(kept, truncated=kept.count < found.count)
    rows = strongest_first(found, limit)
    return replace(found.take(rows), truncated=len(rows) < found.count)


#: The allele columns a resolved row is ordered by, after its chromosome and position, by the
#: variant key it carries: REF then ALT at 0.4.0, whose Variant Table is sorted by them (spec
#: §4.0, §21.5), and the effect then the other allele at 0.3.0, whose table is sorted by those.
ALLELE_ORDER: Mapping[str, tuple[str, str]] = {
    "cpra": ("ref", "alt"),
    "alid": ("effect_allele", "other_allele"),
}


def genome_key(row: Mapping[str, object]) -> tuple[tuple[int, str], int, str, str]:
    """Where a resolved row (`StoreQuery.resolve`) stands in genome order.

    Chromosome in the canonical order (`1`-`22`, `X`, `Y`, `MT`, then any other label by its
    text: `ogquery.identity.chromosome_sort_key`), then position, then the alleles, compared as
    text, which for alleles is bytewise. At 0.4.0 that is (chromosome, position, CPRA): REF and
    ALT are the CPRA's own fields, and the Variant Table is sorted by them. Rows of one release
    sorted by this key are in `variant_index` order, a multi-allelic site's included; rows of
    several releases need their release ahead of it in the key.

    A row carrying neither `cpra` nor `alid` is refused (`ValueError`), and one lacking a
    column the key reads raises `KeyError` naming it: a row is never given a place it was not
    read with.
    """
    convention = next((name for name in ALLELE_ORDER if name in row), None)
    if convention is None:
        raise ValueError(
            "a resolved row carries `cpra` (0.4.0) or `alid` (0.3.0) to be placed in genome "
            f"order; this one has {sorted(row)}"
        )
    first, second = ALLELE_ORDER[convention]
    position = _column(row, "position")
    if not isinstance(position, Integral) or isinstance(position, bool):
        raise TypeError(f"a resolved row's position is an integer, not {position!r}")
    return (
        chromosome_sort_key(str(_column(row, "chromosome"))),
        int(position),
        str(_column(row, first)),
        str(_column(row, second)),
    )


def _column(row: Mapping[str, object], name: str) -> object:
    if name not in row:
        raise KeyError(
            f"a resolved row placed in genome order needs {name!r}; it has {sorted(row)}"
        )
    return row[name]
