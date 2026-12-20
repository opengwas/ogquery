"""Resolve index-keyed query results to human-readable rows (issue #104).

Every association-returning method on `StoreQuery`/`RaggedStoreQuery`/
`HybridStoreQuery` (`ogquery.facade`) returns index-keyed parallel
arrays (ADR-0020) -- `variant_index`/`analysis_index` rather than variant/
analysis identity. `resolve_rows()` is the join back to identity.

The public identity of each row (a Top Hit's too: `resolve(top_hits(...))`) is its key
column, and the column's name states the convention: `alid` (with `effect_allele`,
`other_allele`) at 0.3.0, `cpra` (with `ref`, `alt`) at 0.4.0, each after `chromosome` and
`position`. A row never carries both. `include_variant_info=True` adds `rsid` and
`source_alid` (`source_cpra` at 0.4.0). An index outside the release's Variant Index space
is refused: `ReleaseMismatchError` for a result from another release, `ValueError` for a
row the release lacks.

The identity columns come from the Variant Axis's key index (`identity_columns`,
`identity_by_indices`) -- an ALID *is*
`chromosome:position:effect_allele:other_allele`, and the index recovers
it from the store's already-loaded mmap'd ALID search index with zero
`variants.tsv.gz` I/O. rsid is the one identity field that index can't
produce (it isn't part of the alid), so it's resolved via
`variant_axis.rsids_by_indices()`, and only when `include_variant_info=True`;
so is `source_alid`, the row's pre-liftover ALID (`source_alids_by_indices`, #470).
On 0.3.0 those invert the rsID index, sized to the rows asked, and slice the
`source_alid` sidecar, and read no table (#469, #470). On the 0.2 series they read
the table's rows (`by_indices`, which
adaptively picks a bounded random-access resolution or one sequential scan),
the one part of this join that can cost anywhere from milliseconds to tens of
seconds on a large dense query. `eaf` always rides the row: it is already
materialised in the query result the facade returned, so resolving it costs
no extra I/O and hiding it saved nothing (issue #136). It rides `result`
rather than the variant table, so a store that carries none yields `.` per
cell rather than paying for a lookup. The
analysis side comes from `analyses.all()`, already fully loaded at
store-open (ADR 0030, no extra I/O). Rows are yielded lazily, so the CLI's
CSV writer streams rather than materialising the whole resolved table. `n`
rides the row the same way, but only from a result that carries it: a Ragged
release with a per-association sample-size plane (ADR 0067), or a Dense or Hybrid
release that keeps per-variant N, whose rows add `n_basis` -- `stored`,
`analysis_level` or `fallback` -- beside it (ADR 0006). `n` is an `int` where it is a
whole count and the `float` it is otherwise (a non-whole `sample_size`), `.` where
there is none.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np

from ogquery.analyses import AnalysesIndex
from ogquery.associations.record import statistics_of
from ogquery.guard import IndexSpace, require_space
from ogquery.panel_axis import AnyVariantAxis


def resolve_rows(
    analyses: AnalysesIndex,
    variant_axis: AnyVariantAxis,
    result: Mapping[str, np.ndarray],
    *,
    include_variant_info: bool = False,
) -> Iterator[dict[str, object]]:
    """Yield one human-readable row per association in `result`.

    Each row carries analysis_id/analysis_label, variant identity, eaf,
    z, se, beta, pval, log10_p, and association_status. The identity columns are
    `chromosome, position, alid, effect_allele, other_allele` at 0.3.0 and
    `chromosome, position, ref, alt, cpra` at 0.4.0; `include_variant_info=True` adds
    `rsid` and `source_alid` (0.3.0) or `source_cpra` (0.4.0), "." when the store has
    none for that association, matching the Store Variant Table's own missing marker.
    beta, pval and log10_p
    are the query record's own (`statistics_of`, ADR 0104): NaN for a missing
    association or an infinite SE, and `pval` 0.0 where p is below float64's
    range while `log10_p` stays exact. `rsid` is omitted from the row
    entirely when `include_variant_info=False` (the default) rather than
    filled with a placeholder: resolving it is the expensive part of this
    join at scale. `eaf` is always present -- it is already in `result`, so
    resolving it costs nothing and a missing cell is the same "." (#136).

    A `result` is refused unless it was read from the release `variant_axis` belongs to
    (`ogquery.guard`): its indices are scoped to that release, and another's names other
    Analyses and variants. The check is made now, not at the first row.
    """
    require_space(
        variant_axis.index_space, getattr(result, "variant_space", None), "the result's variants"
    )
    require_space(
        analyses.index_space, getattr(result, "analysis_space", None), "the result's Analyses"
    )
    return _rows(analyses, variant_axis, result, include_variant_info)


def _rows(
    analyses: AnalysesIndex,
    variant_axis: AnyVariantAxis,
    result: Mapping[str, np.ndarray],
    include_variant_info: bool,
) -> Iterator[dict[str, object]]:
    space = variant_axis.index_space
    analysis_rows = analyses.all()
    variant_index = result["variant_index"]
    derived = statistics_of(result)

    # Read once per answer: a record builds its label columns afresh on each access.
    n_basis = result["n_basis"] if "n_basis" in result else None
    identity = variant_axis.identity_by_indices(variant_index, expect_space=space)
    info = (
        _variant_info(variant_axis, variant_index, space) if include_variant_info else {}
    )

    for i in range(len(variant_index)):
        analysis = analysis_rows[int(result["analysis_index"][i])]
        row: dict[str, object] = {
            "analysis_id": analysis["analysis_id"],
            "analysis_label": analysis.get("analysis_label", ""),
            **_variant_identity(identity, i, variant_axis.identity_columns),
            "z": float(result["z"][i]),
            "se": float(result["se"][i]),
            "beta": float(derived.beta[i]),
            "pval": float(derived.pval[i]),
            "log10_p": float(derived.log10_p[i]),
            "eaf": _eaf_or_missing(result, i),
            "association_status": str(result["association_status"][i]),
        }
        if "n" in result:
            row["n"] = _n_or_missing(result["n"], i)
        if n_basis is not None:  # a Dense or Hybrid release's: where `n` came from (ADR 0006)
            row["n_basis"] = str(n_basis[i])
        for name in ("r2_pred", "effective_n"):
            if name in result:  # a 0.4.0 completed release's score and effective sample size
                value = float(result[name][i])
                row[name] = "." if np.isnan(value) else value
        row.update({name: values[i] or "." for name, values in info.items()})
        yield row


def _variant_info(
    variant_axis: AnyVariantAxis, variant_index: np.ndarray, space: IndexSpace
) -> dict[str, np.ndarray]:
    """The variant info a row resolved with it carries: each row's rsID and `source_alid`
    (`source_cpra` from 0.4.0), None where it has none, which the row spells ``.``."""
    return {
        "rsid": variant_axis.rsids_by_indices(variant_index, expect_space=space),
        variant_axis.source_column: variant_axis.source_alids_by_indices(
            variant_index, expect_space=space
        ),
    }


def _variant_identity(
    identity: dict[str, np.ndarray], i: int, columns: tuple[str, ...]
) -> dict[str, object]:
    """One row's identity columns, in the release's column order (`VariantAxis.identity_columns`:
    chromosome, position, ALID and alleles; from 0.4.0 chromosome, position, REF, ALT and
    CPRA, with no `effect_allele`: every statistic is for ALT), from the key index
    (`VariantAxis.identity_by_indices`)."""
    return {
        name: int(identity[name][i]) if name == "position" else identity[name][i]
        for name in columns
    }


def _n_or_missing(n: np.ndarray, i: int) -> object:
    """This association's sample size, or "." where it has none: an `int` where it is a
    whole count, as a stored N always is, and otherwise the `float` it is (an Analysis's
    `sample_size` may be an effective N such as 63549.7), never truncated."""
    value = float(n[i])
    if not np.isfinite(value):
        return "."
    return int(value) if value.is_integer() else value


def _eaf_or_missing(result: Mapping[str, np.ndarray], i: int) -> object:
    """This association's stored EAF, or "." (ADR 0036).

    NaN is the store's per-cell "no EAF here" marker, and `eaf` is absent
    from results produced before ADR 0036 landed; both resolve to the same
    "." the rest of this row uses for an unknown value, so a reader never has
    to tell "the store has no EAF array" apart from "this cell has none".
    """
    eaf = result.get("eaf")
    if eaf is None or i >= len(eaf):
        return "."
    value = float(eaf[i])
    return "." if not np.isfinite(value) else value
