"""The LD Store format as a reader reads it: encoding, thresholds, answers, refusals, provenance.

The semantics core of opengwasdb's `docs/spec/ld-store.md`, read side: a store's encoding of r,
`REncoding`, which owns which encodings a reader implements and dequantisation (§3; ADR 0090), the
row and band geometry (§2, §4, §5, in `ogquery.ld.format.geometry`), the answer kind of a pair
(§8) and the decision for a request (§9). It also names the provenance types (§7). Every other
layer takes these from here, so no component rounds, thresholds or refuses by a rule of its own.

The build side of the format -- quantising and the floors, t_far, the build's default distances,
the validation rules, the keys a build derives and the geometry only a build or validation
computes -- stays in opengwasdb, which imports this (ogquery#2; ADR 0002).
"""

from ogquery.ld.format.encoding import Codes, REncoding
from ogquery.ld.format.geometry import near_row_lengths
from ogquery.ld.format.identity import (
    CPRA_COLUMNS,
    LD_CPRA_SINCE,
    SORTED_COLUMNS,
    SORTED_FORM,
    KeyColumns,
    ReleaseForm,
    key_columns,
    require_ld_joinable,
    stored_form,
)
from ogquery.ld.format.provenance import (
    FORMAT_VERSION,
    PARTNER_ROWS_SINCE,
    READABLE_FORMATS,
    Adjustment,
    Build,
    Counts,
    Encoding,
    Panel,
    PcCheck,
    PcDiagnostic,
    PcFile,
    PcNull,
    PcScan,
    Ploidy,
    Provenance,
    Source,
    SourceKind,
    VariantFilters,
    claims_partner_rows,
    release_of,
)
from ogquery.ld.format.semantics import (
    AnswerKind,
    Decision,
    InputError,
    Refusal,
    RefusalReason,
    answer_kind,
    answer_kinds,
    judge_partner_request,
    judge_region,
    judge_request,
    judge_window,
)

__all__ = [
    "CPRA_COLUMNS",
    "LD_CPRA_SINCE",
    "SORTED_COLUMNS",
    "SORTED_FORM",
    "KeyColumns",
    "ReleaseForm",
    "key_columns",
    "require_ld_joinable",
    "stored_form",
    "FORMAT_VERSION",
    "PARTNER_ROWS_SINCE",
    "READABLE_FORMATS",
    "Adjustment",
    "AnswerKind",
    "Build",
    "Codes",
    "Counts",
    "Decision",
    "Encoding",
    "InputError",
    "Panel",
    "PcCheck",
    "PcDiagnostic",
    "PcFile",
    "PcNull",
    "PcScan",
    "Ploidy",
    "Provenance",
    "REncoding",
    "Refusal",
    "RefusalReason",
    "Source",
    "SourceKind",
    "VariantFilters",
    "answer_kind",
    "answer_kinds",
    "claims_partner_rows",
    "judge_partner_request",
    "judge_region",
    "judge_request",
    "judge_window",
    "near_row_lengths",
    "release_of",
]
