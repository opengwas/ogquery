"""What a Store Release answers, as digests: the proof that a rewrite changed no answer.

A rewrite (`opengwasdb.store.rewrite`) changes how a release is stored, never what
it answers. Before it publishes, it asks the source and the staged release the same
deterministic set of questions and refuses on any difference. This module is that
set of questions and the digest of each answer. It has one owner, here: the Store
Reader contract bundle's expected answers are its output (`tests/contract/`,
opengwasdb#474), and opengwasdb's rewrite proof and store-comparison benchmark call it
for `release_digests`, `digest_array` and `result_digests`. It was
`opengwasdb.store.query_digests`, and moved here with the Store Reader (ogquery#1).

Every association-returning question the query facade answers is asked: each
Analysis's associations; a PheWAS of variants spread over the axis, by ALID and by
rsID, and of two identifiers no release holds; a range PheWAS; a lookup; and the
top hits at five thresholds, overall and per Analysis, both Observed-Only and with
imputed cells. A Dense or Hybrid release refuses the two thresholds it stores no tier
for (#483); the digest of that answer is of the refusal's type and message
(`refusal_digest`), so the proof compares the refusal where it cannot compare rows.
Every array each answer holds is digested (`result_digests`), with
the `variants_table()` and `analyses_table()` column by column, and the lookup, range
and widest top-hit answers resolved to rows, with variant info. Both, and the variant-only
reads, name each row's rsID and `source_alid`, so every row's `source_alid` is compared through
`variants_table()`, and the rows an answer reaches through its resolved rows: a 0.2
release reads them from its Variant Table, a 0.3.0 one from its sidecars (#469, #470).

**Values, not digests: `pval` and `log10_p`.** Every answer's `pval`, and a resolved row's
`pval` and `log10_p`, are kept as numbers (`VALUES`), not digested. Both are the libm's
(`ogquery.stats`: `erfc`, `erf`, `log` and `log1p`), which differ in the last ulp
between one C library and another, so answers written on one machine and read on another
are compared with `differences(..., rtol=CROSS_MACHINE_RTOL)`: four float64 ulps, NaN at
the same place counting as equal. They are the only values so derived: every other float
an answer holds is stored, or `beta`, ``z * se``, which IEEE rounds the same everywhere.
Between two releases read by one build -- the rewrite's proof -- `differences` compares
them exactly, its default: there a difference is a difference in what was stored.
`readable_differences` compares readable rows by the same rule.

The **ALID probes** ask about the ALIDs a spread of variants misses: the longest the
release holds, and one at each length where an ALID index changes how it searches
(`PROBED_ALID_LENGTHS`). Spread variants are short -- on OGS-00007 and OGS-00025 the
longest of them is 15 and 16 bytes -- so without the probes no question would reach
the sidecar's full-byte compare (#467 review). They are their own section, so the
store-reader pins, written before it, still name every shape they hold.

The **range probes** ask `range_phewas` where a position index can go wrong
(`range_questions`, #468): a range at the first and at the last variant; either side of
the first chromosome boundary; an empty range between two variants and one on a
chromosome the release lacks; and a range starting and ending on a position several
variants share. Each is chosen from the release's own rows, so it is deterministic, and
each is asked Observed-Only and with imputed cells. They are their own section too.

The **misses** ask about rsIDs no release names, by PheWAS and inside a lookup of the
spread identifiers. A 0.2 Dense or Hybrid release looks such an rsID up in
`index.sqlite`'s `variant_aliases`; a 0.3.0 release has no such table and answers it
as a miss without opening SQLite (ADR 0102, #471). Their own section, as the probes.

The **refusals** ask what the contract answers with an error (spec §18, §19): `top_hits`,
`analysis()` and `lookup()` of an Analysis the release does not hold
(`UnknownAnalysisError`) and a range on a chromosome no ALID can spell
(`UnsupportedChromosome`). A refusal's digest is of its type and message
(`refusal_digest`); a refusal that answers instead raises, since only the refusal is
expected, so `differences` never has to compare an answer with a refusal.

**One enumeration.** `questions` yields every question once, with the errors that are its
answer; `release_answers` asks each once per open and renders the answer twice: its
digest, and, for a reader in another language that cannot reproduce Python's digests,
its readable rows (`readable_answer`: the row count, the first rows, and the first row of
each `association_status`; a refusal's type and named `fields`). `release_digests`, the
rewrite's proof, is the first rendering alone. A release is opened with the Store Reader
alone, `query_release(open_release(path))`, unless a caller passes its own `query`:
opengwasdb passes `query_store`, which also reads a 0.2.x release's Variant Table.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np

from ogquery import banded
from ogquery.analyses import UnknownAnalysisError
from ogquery.associations import Associations
from ogquery.associations.dense_columns import (
    HELD_BYTES,
    KeptExceptions,
    hold_batch_columns,
    holding_analyses,
)
from ogquery.associations.dense_n import KeptN, keeping_n
from ogquery.encoding import codec
from ogquery.guard import IndexSpace, ReleaseIdentity
from ogquery.handoff import Handed, hand, taken
from ogquery.identity import VariantNormalisationError
from ogquery.indexed import list_indexed_subsets
from ogquery.opening import reading_release
from ogquery.rho import OverflowOnlyAnalysisError
from ogquery.top_hits import SharedTiers, UnstoredThresholdError, sharing
from ogquery.variant_columns import VariantColumns
from ogquery.variant_keys import VariantKeys, utf8_lengths

#: Opens a release for its questions: the query facade over the release at a path.
QueryOpener = Callable[[Path], Any]

#: The arrays every association result holds; a digest that could not see one of them
#: could call two different answers equal.
RESULT_ARRAY_NAMES: tuple[str, ...] = tuple(Associations.empty())

#: The thresholds asked of `top_hits`: the three a Top-Hit Index holds, and two
#: it does not, which a Ragged release answers by scanning (`z_critical`) and a Dense
#: or Hybrid one refuses.
THRESHOLDS = (5e-8, 5e-6, 5e-4, 1e-2, 0.2)

#: How many variants the PheWAS and lookup shapes name, spread over the axis.
N_VARIANTS_ASKED = 7

#: The most variants the range PheWAS spans, and the most cells (variants by Analyses)
#: it resolves (`_range_last`): every fixture release has fewer, so each is asked over
#: the whole span, and so is OGS-00015 (241 Analyses) over 10,000 variants.
RANGE_ROWS_ASKED = 10_000
RANGE_CELLS_ASKED = 2_500_000

#: How many Analyses the per-Analysis shapes name, spread over the release. Every
#: fixture release has fewer, so each is asked about every one of its Analyses.
N_ANALYSES_ASKED = 8

#: ALID lengths, in bytes, where an ALID index changes how it searches: either side of
#: the sidecar's 24-byte key (`alid_sidecar.KEY_WIDTH`) and of the 0.2 series' 32-byte
#: slot (`alid.ALID_WIDTH`). The probes ask one ALID of each length a release holds.
PROBED_ALID_LENGTHS = (23, 24, 25, 32, 33)

#: How many of a release's longest ALIDs the probes ask.
N_LONGEST_PROBED = 3

#: Identifiers no release holds: an absent answer must stay absent.
ABSENT_IDENTIFIERS = ("1:1:A:C", "rs0")

#: rsIDs no release names, which the misses section asks (module docstring).
ABSENT_RSIDS = ("rs0", "rs999999999")

#: The `ABSENT_IDENTIFIERS` that are ALIDs: the absent identifiers a projected question set
#: asks, since it asks by ALID alone (`questions`).
ABSENT_ALIDS = tuple(i for i in ABSENT_IDENTIFIERS if not i.startswith("rs"))

#: What a 0.4.0 release is asked in their place: `rs0` is refused there (spec §4.0), not
#: absent, so the absent rsID is one no release names.
_ABSENT_IDENTIFIERS_CPRA = ("1:1:A:C", "rs999999999")
_ABSENT_RSIDS_CPRA = ("rs999999999",)


def _is_cpra(variants: Mapping[int, Mapping[str, Any]]) -> bool:
    """Whether `variants` (a `variants_table()`) are a 0.4.0 release's: they have a `cpra`."""
    if isinstance(variants, VariantColumns):
        return len(variants) > 0 and "cpra" in variants.columns
    return any("cpra" in row for row in variants.values())


def _text_column(variants: VariantColumns, name: str) -> np.ndarray:
    """Column `name` as an object array of `str`, in row order: a column its maker types as
    text (`VariantColumns.text`, the axis's own) as it is; any other converted row by row."""
    values = variants.column(name)
    if name in variants.text:
        return values
    out = np.empty(len(values), dtype=object)
    out[:] = [v if type(v) is str else str(v) for v in values.tolist()]
    return out


def _key_column(variants: VariantColumns) -> np.ndarray:
    """Each row's key (`_variant_key`), in row order, as an object array of `str`."""
    return _text_column(variants, "cpra" if "cpra" in variants.columns else "alid")


def variant_columns(q: Any) -> VariantColumns:
    """`q.variants_table()` as columns (`VariantColumns`): read by column from the facade's
    own Variant Axis (`VariantAxis.variant_columns`), never a record per row, where `q` is a
    facade whose class answers `variants_table` as the Store Reader's facades do; otherwise
    `q.variants_table()`'s rows, as columns. Looked up on the class, as `_walk` looks up
    `_answering_only`, so an adapter's own `variants_table` is the one asked."""
    axis = _own_axis(q)
    if axis is not None:
        columns: VariantColumns = axis.variant_columns()
        return columns
    return VariantColumns.of_table(q.variants_table())


def _own_axis(q: Any) -> Any:
    """`q`'s Variant Axis where `q` answers `variants_table` as the Store Reader's facades do
    (`variant_columns`), else None."""
    from ogquery.facade import _StoreQueryBase

    axis = getattr(q, "_variant_axis", None)
    own = getattr(type(q), "variants_table", None) is _StoreQueryBase.variants_table
    return axis if own and hasattr(axis, "variant_columns") else None


#: The chromosomes a range probe looks for one the release lacks in, in their order.
PROBED_CHROMOSOMES = (*(str(n) for n in range(1, 23)), "X", "Y", "MT")

#: The end of a range that runs to a chromosome's end: past every human position, and
#: within what a tabix index addresses (2**29), so a 0.2 release answers it too.
CHROMOSOME_END = 500_000_000

#: An Analysis no release holds, and a chromosome no ALID can spell: a number outside
#: 1-26 (`identity.normalise_chromosome`). The refusals ask them.
UNKNOWN_ANALYSIS = "absent"
UNSUPPORTED_CHROMOSOME = "27"

#: The errors a refusal question may raise; any other is a failure, not an answer.
REFUSAL_ERRORS = (UnknownAnalysisError, VariantNormalisationError)

#: The fields kept as numbers rather than digested (module docstring): every answer's
#: `pval`, keyed ``<section>/<question>`` (a resolved row's under ``resolved/``), and a
#: resolved row's `log10_p`, keyed by its question.
PVAL = "pval"
LOG10_P = "log10_p"
VALUES = (LOG10_P, PVAL)

#: How far apart two `VALUES` read on different machines may be, relatively: four
#: float64 ulps. The libm differs between C libraries in the last ulp (#474); a
#: relative change of 1e-9 is still a difference.
CROSS_MACHINE_RTOL = 4 * float(np.finfo(np.float64).eps)


class IncompleteResultError(ValueError):
    """A query result lacks one of `RESULT_ARRAY_NAMES`, so its digest would not see it."""


#: The thresholds `THRESHOLDS` asks that no Top-Hit Index stores, and the `top_hits`
#: shapes that ask them.
UNSTORED_THRESHOLDS = (1e-2, 0.2)
UNSTORED_SHAPES = tuple(f"top_hits/{t}" for t in UNSTORED_THRESHOLDS) + ("top_hits/limit",)


def expects_refusal(q: Any, shape: str) -> bool:
    """Whether `shape` is one `q` is expected to refuse: a Dense or Hybrid release asked
    `top_hits` at a threshold it stores no tier for (#483). Any other refusal is a failure."""
    return adapter_name(q) in ("StoreQuery", "HybridStoreQuery") and shape.startswith(
        UNSTORED_SHAPES
    )


def adapter_name(q: Any) -> str:
    """The query facade `q` is: its class's name, or a private subclass's public facade
    (the legacy conversion asks its source through one, `legacy_expected`, #492)."""
    return next(cls.__name__ for cls in type(q).__mro__ if not cls.__name__.startswith("_"))


def refusal_digest(refused: Exception) -> dict[str, str]:
    """A refused question's answer: one `error` digest of the exception's type and message."""
    text = f"{type(refused).__name__}: {refused}"
    return {"error": hashlib.sha256(text.encode()).hexdigest()}


def digest_array(values: np.ndarray) -> str:
    """A sha256 over one result array's dtype, shape, order and values.

    NaN is canonicalised as a position: a NaN may carry a different payload in
    two stores and still mean the same missing cell, so the digest records
    where the NaNs are and hashes only the non-NaN bytes.
    """
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(str(values.shape).encode())
    if values.dtype.kind == "O":
        unique, inverse = np.unique(values, return_inverse=True)
        digest.update(np.asarray(inverse, dtype="int64").tobytes())
        for item in unique.tolist():
            digest.update(repr(item).encode())
            digest.update(b"\x1f")
    elif values.dtype.kind == "f":
        missing = np.isnan(values)
        digest.update(b"nan\x1f")
        digest.update(np.packbits(missing).tobytes())
        digest.update(b"values\x1f")
        digest.update(values[~missing].tobytes())
    else:
        digest.update(values.tobytes())
    return digest.hexdigest()


def result_digests(result: Mapping[str, np.ndarray]) -> dict[str, str]:
    """Digest EVERY array the query returned, not only the expected ones.

    Hashing just the known contract would silently discard an array one store
    returns and another does not, so the comparison would call two different
    results identical. The expected arrays must still be present; the digest map's
    keys are otherwise the result's own keys, so a comparison reports a one-sided
    extra array by name.
    """
    missing = [name for name in RESULT_ARRAY_NAMES if name not in result]
    if missing:
        raise IncompleteResultError(
            f"query result is missing array(s) {missing}; refusing an identity check "
            "that cannot see every array it claims to compare"
        )
    return {name: digest_array(values) for name, values in result.items()}


def _spread(values: list[Any], count: int) -> list[Any]:
    """`count` items spread evenly over `values`, first and last included."""
    if len(values) <= count:
        return list(values)
    positions = np.linspace(0, len(values) - 1, count).round().astype(int)
    return [values[int(i)] for i in positions]


def _spread_range(n: int, count: int) -> list[int]:
    """`_spread` of ``range(n)``, without the list: the positions `count` items spread evenly
    over `n` sit at."""
    if n <= count:
        return list(range(n))
    return [int(i) for i in np.linspace(0, n - 1, count).round().astype(int)]


def _table_digests(table: Mapping[int, Mapping[str, Any]]) -> dict[str, str]:
    """A `variants_table()` or `analyses_table()` as one digest per column."""
    if isinstance(table, VariantColumns):
        out = {"__keys__": digest_array(np.asarray(table.index, dtype="int64"))}
        for name in sorted(table.names) if len(table) else []:
            values = np.empty(len(table), dtype=object)
            values[:] = [repr(v) for v in table.objects(name).tolist()]
            out[name] = digest_array(values)
        return out
    keys = sorted(table)
    columns = sorted({name for row in table.values() for name in row})
    out = {"__keys__": digest_array(np.asarray(keys, dtype="int64"))}
    for name in columns:
        values = np.empty(len(keys), dtype=object)
        values[:] = [repr(table[key].get(name)) for key in keys]
        out[name] = digest_array(values)
    return out


def query_shapes(
    q: Any,
    variants: Mapping[int, Mapping[str, Any]] | None = None,
    reference: Reference | None = None,
) -> dict[str, Callable[[], Any]]:
    """Every association-returning question the facade answers, by a stable name.

    `variants` is `q.variants_table()`, passed when the caller already read it. With a
    `reference` the questions are the reference's own (`Reference`), asked without a
    limit where the facade would truncate (the projection limits them,
    `_Projector.associations`), and only of the Analyses `q` holds.
    """
    variants = q.variants_table() if variants is None else variants
    asked = reference_of(q, variants) if reference is None else reference
    ids = _held(q, asked.ids) if reference is not None else asked.ids
    identifiers, absent = _posed(asked, reference, _is_cpra(variants))
    shapes: dict[str, Callable[[], Any]] = {}
    for observed_only, flag in ((False, "all"), (True, "observed_only")):
        asking = _Asking(
            q, ids, identifiers, asked.first, asked.last, observed_only,
            limited=reference is None, absent=absent,
        )
        shapes.update({f"{name}/{flag}": shape for name, shape in asking.shapes().items()})
    return shapes


@dataclass(frozen=True)
class Reference:
    """The question set of one release, and where its answers are read.

    A release is asked the questions a reference release is asked, not its own spread
    (`release_answers`, ``reference=``), and each answer is projected onto the reference's
    index space: a row's `variant_index` is the reference's row of that ALID, its
    `analysis_index` the reference's index of that `analysis_id`. Two releases whose
    indices differ -- one spliced from the other, ADR 0109 -- then answer in one numbering,
    and a digest of an index array can be compared.

    `analyses` and `variants` are the reference's whole index maps; the rest are the
    questions it poses, chosen from its rows exactly as an unprojected release chooses
    from its own (`reference_of`).
    """

    #: `analysis_id` -> the reference's `analysis_index`.
    analyses: Mapping[str, int]
    #: ALID -> the reference's `variant_index`.
    variants: Mapping[str, int]
    #: The Analyses the per-Analysis questions name, spread over the reference.
    ids: list[str]
    #: The variants the PheWAS and lookup questions name: ALIDs, then rsIDs.
    identifiers: list[str]
    #: The ALIDs the ALID probes ask (`probed_alids`).
    probed: list[str]
    #: The range probes (`range_questions`), the whole-span range's two ends, and the
    #: bounds and the narrowing the reference records (`narrowed_range_question`).
    ranges: dict[str, tuple[str, int, int]]
    first: dict[str, Any]
    last: dict[str, Any]
    narrowed: dict[str, Any] | None = None
    #: What the reference's own indices are scoped to: the numbering a projected answer's
    #: `variant_index` and `analysis_index` are in, which they are stamped with.
    variant_space: IndexSpace | None = None
    analysis_space: IndexSpace | None = None

    def to_json(self) -> dict[str, Any]:
        """The reference as JSON holds it, so a proof can carry it across processes: every
        field, the index maps included, and `from_json` reads it back equal."""
        return {
            "analyses": dict(self.analyses),
            "variants": (
                self.variants.as_dict()
                if isinstance(self.variants, VariantKeys)
                else dict(self.variants)
            ),
            "ids": list(self.ids),
            "identifiers": list(self.identifiers),
            "probed": list(self.probed),
            "ranges": {name: list(asked) for name, asked in self.ranges.items()},
            "first": dict(self.first),
            "last": dict(self.last),
            "narrowed": self.narrowed,
            "variant_space": _space_json(self.variant_space),
            "analysis_space": _space_json(self.analysis_space),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Reference:
        """A reference written by `to_json`. A field it lacks is an error, not a default."""
        return cls(
            analyses={str(k): int(v) for k, v in data["analyses"].items()},
            variants=VariantKeys.of_mapping(
                {str(k): int(v) for k, v in data["variants"].items()}
            ),
            ids=[str(a) for a in data["ids"]],
            identifiers=[str(i) for i in data["identifiers"]],
            probed=[str(a) for a in data["probed"]],
            ranges={
                str(name): (str(c), int(start), int(end))
                for name, (c, start, end) in data["ranges"].items()
            },
            first=dict(data["first"]),
            last=dict(data["last"]),
            narrowed=None if data["narrowed"] is None else dict(data["narrowed"]),
            variant_space=_space_from_json(data["variant_space"]),
            analysis_space=_space_from_json(data["analysis_space"]),
        )


def _space_json(space: IndexSpace | None) -> dict[str, str] | None:
    return None if space is None else {
        "store_id": space.identity.store_id,
        "release_id": space.identity.release_id,
        "space": space.space,
    }


def _space_from_json(data: Mapping[str, str] | None) -> IndexSpace | None:
    if data is None:
        return None
    return IndexSpace(ReleaseIdentity(data["store_id"], data["release_id"]), data["space"])


def reference_of(q: Any, variants: Mapping[int, Mapping[str, Any]] | None = None) -> Reference:
    """The questions `q`'s release poses: the reference an unprojected release is its own
    of. `variants` is `q.variants_table()`, passed when the caller already read it."""
    if variants is None:
        native = _reference_of_sidecars(q)
        if native is not None:
            return native
    variants = variant_columns(q) if variants is None else variants
    analyses = q.analyses_table()
    if isinstance(variants, VariantColumns):
        return _reference_of_columns(q, variants, analyses)
    variants = cast(dict[int, dict[str, Any]], variants)
    ordered = [row["analysis_id"] for _, row in sorted(analyses.items())]
    records = [variants[key] for key in sorted(variants)]
    narrowed = narrowed_range_question(records, len(analyses))
    return Reference(
        analyses={row["analysis_id"]: int(i) for i, row in analyses.items()},
        variants={_variant_key(row): int(i) for i, row in variants.items()},
        ids=_spread(ordered, N_ANALYSES_ASKED),
        identifiers=_identifiers(_spread(records, N_VARIANTS_ASKED)),
        probed=probed_alids(variants),
        ranges=range_questions(variants),
        first=records[0],
        last=_range_last(records, len(analyses)),
        narrowed=narrowed,
        variant_space=q.variant_space,
        analysis_space=q.analysis_space,
    )


def _reference_of_columns(
    q: Any, variants: VariantColumns, analyses: dict[int, dict[str, str]]
) -> Reference:
    """`reference_of` over a variant table's columns: the same questions, chosen by the
    same rules from the same rows, with no record or dict made per row."""
    ordered = [row["analysis_id"] for _, row in sorted(analyses.items())]
    keys = _key_column(variants)
    chromosomes, positions = _sites(variants)
    narrowed = _narrowed_columns(chromosomes, positions, len(analyses))
    n = len(variants)
    first, last = variants.row(0), variants.row(n - 1)
    if narrowed is not None:
        last = {**last, "position": narrowed["end"]}
    spread = _spread_range(n, N_VARIANTS_ASKED)
    variant_keys = VariantKeys(keys, variants.index)
    # The keys' UTF-8 lengths are their offsets' steps, encoded together; a repeated key
    # (which a release's own table never holds) is measured again, row by row.
    lengths = variant_keys.byte_lengths() if len(variant_keys) == n else utf8_lengths(keys)
    return Reference(
        analyses={row["analysis_id"]: int(i) for i, row in analyses.items()},
        variants=variant_keys,
        ids=_spread(ordered, N_ANALYSES_ASKED),
        identifiers=_identifiers([variants.row(at) for at in spread]),
        probed=_probed_columns(keys, lengths),
        ranges=_range_questions_columns(chromosomes, positions),
        first=first,
        last=last,
        narrowed=narrowed,
        variant_space=q.variant_space,
        analysis_space=q.analysis_space,
    )


def _reference_of_sidecars(q: Any) -> Reference | None:
    """`reference_of` a native release from its sidecars (opengwas/opengwasdb#599): every
    row's key from the packed key sidecar, its site from the position sidecar, and whole
    rows for the variants the questions sample alone -- never the table's columns, which
    split every key. None where `q` is no Store Reader facade over sidecars (the 0.2
    series, an adapter), or its axis is empty: `reference_of` reads its table."""
    from ogquery.facade import _StoreQueryBase

    axis = getattr(q, "_variant_axis", None)
    own = getattr(type(q), "variants_table", None) is _StoreQueryBase.variants_table
    if not own or not hasattr(axis, "packed_keys"):
        return None
    packed, sites = axis.packed_keys(), axis.sites()  # type: ignore[union-attr]
    if packed is None or sites is None or len(packed[1]) < 2:
        return None
    data, offsets = packed
    chromosomes, positions = sites
    n = len(offsets) - 1
    analyses = q.analyses_table()
    ordered = [row["analysis_id"] for _, row in sorted(analyses.items())]
    narrowed = _narrowed_columns(chromosomes, positions, len(analyses))
    spread = _spread_range(n, N_VARIANTS_ASKED)
    rows = axis.rows_by_indices(  # type: ignore[union-attr]
        np.asarray(sorted({0, n - 1, *spread}), dtype=np.int64),
        expect_space=axis.index_space,  # type: ignore[union-attr]
    )
    first, last = rows[0], rows[n - 1]
    if narrowed is not None:
        last = {**last, "position": narrowed["end"]}
    lengths = np.diff(offsets)

    def key_at(at: int) -> str:
        return bytes(data[offsets[at] : offsets[at + 1]]).decode("utf-8")

    return Reference(
        analyses={row["analysis_id"]: int(i) for i, row in analyses.items()},
        variants=VariantKeys.of_packed(data, offsets, np.arange(n, dtype=np.int64)),
        ids=_spread(ordered, N_ANALYSES_ASKED),
        identifiers=_identifiers([rows[at] for at in spread]),
        probed=_probed(lengths, key_at),
        ranges=_range_questions_columns(chromosomes, positions),
        first=first,
        last=last,
        narrowed=narrowed,
        variant_space=q.variant_space,
        analysis_space=q.analysis_space,
    )


def _sites(variants: VariantColumns) -> tuple[np.ndarray, np.ndarray]:
    """Each row's chromosome (`str`) and position (int64), in row order."""
    chromosomes = _text_column(variants, "chromosome")
    return chromosomes, np.asarray(variants.column("position"), dtype=np.int64)


def _narrowed_columns(
    chromosomes: np.ndarray, positions: np.ndarray, n_analyses: int
) -> dict[str, Any] | None:
    """`narrowed_range_question` over the rows' sites."""
    if not len(positions):
        return None
    limit = max(1, min(RANGE_ROWS_ASKED, RANGE_CELLS_ASKED // max(n_analyses, 1)))
    inside = (chromosomes == chromosomes[0]) & (positions <= positions[-1])
    held = positions[inside]
    if len(held) <= limit:
        return None
    return {
        "chromosome": str(chromosomes[0]),
        "start": int(positions[0]),
        "end": int(held[limit - 1]),
        "unbounded_end": int(positions[-1]),
        "variants": limit,
        "unbounded_variants": len(held),
        "analyses": n_analyses,
    }


def _probed_columns(keys: np.ndarray, lengths: np.ndarray | None = None) -> list[str]:
    """`probed_alids` over the rows' keys, `lengths` their UTF-8 lengths where the caller
    has them (`utf8_lengths`)."""
    lengths = utf8_lengths(keys) if lengths is None else lengths
    return _probed(lengths, lambda at: str(keys[at]))


def _probed(lengths: np.ndarray, key_at: Callable[[int], str]) -> list[str]:
    """`probed_alids` over keys of UTF-8 `lengths`, each read (`key_at`) only if chosen."""
    by_length = np.argsort(-lengths, kind="stable")
    chosen = [key_at(i) for i in by_length[:N_LONGEST_PROBED].tolist()]
    for length in PROBED_ALID_LENGTHS:
        at = np.flatnonzero(lengths == length)
        if len(at) and key_at(int(at[0])) not in chosen:
            chosen.append(key_at(int(at[0])))
    return chosen


def _range_questions_columns(
    chromosomes: np.ndarray, positions: np.ndarray
) -> dict[str, tuple[str, int, int]]:
    """`range_questions` over the rows' sites, in row order: the same ranges, by the same
    rules (`_boundary_questions`, `_empty_questions`, `_shared_questions`)."""
    n = len(positions)
    if not n:
        return {}
    first_chrom, first_pos = str(chromosomes[0]), int(positions[0])
    last_chrom, last_pos = str(chromosomes[-1]), int(positions[-1])
    asked = {
        "first": (first_chrom, first_pos, first_pos),
        "to_first": (first_chrom, 1, first_pos),
        "last": (last_chrom, last_pos, last_pos),
        "from_last": (last_chrom, last_pos, CHROMOSOME_END),
    }
    same = chromosomes[1:] == chromosomes[:-1]
    changes = np.flatnonzero(~same)
    if len(changes):
        k = int(changes[0])
        asked["boundary/before"] = (str(chromosomes[k]), int(positions[k]), CHROMOSOME_END)
        asked["boundary/after"] = (str(chromosomes[k + 1]), 1, int(positions[k + 1]))
    gaps = np.flatnonzero(same & (positions[1:] - positions[:-1] >= 2))
    if len(gaps):
        k = int(gaps[0])
        asked["empty/between"] = (
            str(chromosomes[k]), int(positions[k]) + 1, int(positions[k + 1]) - 1
        )
    held = set(chromosomes[np.r_[0, changes + 1]].tolist())
    lacked = next((c for c in PROBED_CHROMOSOMES if c not in held), None)
    if lacked is not None:
        asked["empty/chromosome"] = (lacked, 1, CHROMOSOME_END)
    shared = np.flatnonzero(same & (positions[1:] == positions[:-1]))
    if len(shared):
        k = int(shared[0])
        chrom, pos = str(chromosomes[k]), int(positions[k])
        on = positions[chromosomes == chromosomes[k]]
        lower, higher = on[on < pos], on[on > pos]
        before = int(lower.max()) if len(lower) else 1
        after = int(higher.min()) if len(higher) else CHROMOSOME_END
        asked["shared"] = (chrom, pos, pos)
        asked["shared/from_before"] = (chrom, before, pos)
        asked["shared/to_after"] = (chrom, pos, after)
    return asked


def _held(q: Any, ids: Sequence[str]) -> list[str]:
    """`ids` that the release `q` reads holds, in their order."""
    held = {row["analysis_id"] for row in q.analyses_table().values()}
    return [a for a in ids if a in held]


class _Projector:
    """One release's answers, projected onto a `Reference`'s index space.

    Rows the reference has no index for are dropped: an Analysis it does not name, a
    variant it does not hold. That is done **before** any limit, so a limit never hides a
    hit that another Analysis displaced (ADR 0109 §8b).
    """

    def __init__(
        self,
        reference: Reference,
        variants: Mapping[int, Mapping[str, Any]] | None,
        analyses: dict[int, dict[str, str]],
        packed: tuple[np.ndarray, np.ndarray] | None = None,
        workers: int | None = None,
    ) -> None:
        """`packed`, a Variant Axis's keys as its sidecar stores them (`packed_keys`), maps
        every row of the axis in place of `variants`' key column: no key made a `str`. Its
        rows are mapped a slice at a time on `workers` processes (`_looked_up`)."""
        self.reference = reference
        if packed is not None:
            self.variants = _looked_up(VariantKeys.of_mapping(reference.variants), packed, workers)
        elif variants is None:
            raise ValueError("a projection maps a variant table or an axis's packed keys")
        elif isinstance(variants, VariantColumns):
            keys = _key_column(variants)
            self.variants = np.full(int(variants.index.max(initial=-1)) + 1, -1, dtype=np.int64)
            self.variants[variants.index] = VariantKeys.of_mapping(reference.variants).lookup(
                keys
            )
        else:
            self.variants = _index_map(
                {i: reference.variants.get(_variant_key(row), -1) for i, row in variants.items()}
            )
        self.analyses = _index_map(
            {i: reference.analyses.get(row["analysis_id"], -1) for i, row in analyses.items()}
        )

    def tables(
        self, variants: Mapping[int, Mapping[str, Any]], analyses: dict[int, dict[str, str]]
    ) -> tuple[Any, dict[int, dict[str, str]]]:
        projected = (
            self.columns(variants)
            if isinstance(variants, VariantColumns)
            else self.rows(
                cast(dict[int, dict[str, Any]], variants), self.variants, "variant_index"
            )
        )
        return projected, self.rows(analyses, self.analyses, "analysis_index")

    def columns(self, table: VariantColumns) -> VariantColumns:
        """`rows` of a variant table's columns: the rows the reference holds, at its index,
        ascending; of two rows at one index the later, as `rows` keeps it. A table made from
        an adapter's rows (`VariantColumns.of_table`) is projected as rows, and its columns
        collected from the rows kept: a field only a pruned row holds is no column."""
        if table._rows is not None:
            return VariantColumns.of_table(self.rows(table._rows, self.variants, "variant_index"))
        at = self.variants[table.index]
        kept = np.flatnonzero(at >= 0)
        order = kept[np.argsort(at[kept], kind="stable")]
        index = at[order]
        if len(index) > 1:
            last = np.r_[index[1:] != index[:-1], True]
            order, index = order[last], index[last]
        columns = {name: values[order] for name, values in table.columns.items()}
        if "variant_index" in columns:
            own = columns["variant_index"]
            columns["variant_index"] = np.empty(len(own), dtype=object)
            columns["variant_index"][:] = [
                type(v)(a) for v, a in zip(own.tolist(), index.tolist(), strict=True)
            ]
        return VariantColumns(index, columns)

    @staticmethod
    def rows(table: dict[int, dict[str, Any]], mapping: np.ndarray, key: str) -> Any:
        """`table`'s rows the reference holds, keyed by its index (a row's own `key`
        column too)."""
        out: dict[int, dict[str, Any]] = {}
        for i, row in table.items():
            at = int(mapping[i])
            if at >= 0:
                out[at] = {**row, key: type(row[key])(at)} if key in row else row
        return dict(sorted(out.items()))

    def apply(self, question: Question, answer: Any) -> tuple[Any, Any]:
        """`answer` projected, and the same rows in the release's own indices (what
        `resolve` reads). A refusal, a count of the reference's variants, a Rho answer
        by `analysis_id`: each as the reference would read it."""
        if isinstance(answer, Associations):
            limit = TOP_HITS_LIMIT if question.name.startswith("top_hits/limit") else None
            return self.associations(answer, limit)
        if isinstance(answer, Exception):
            return answer, None
        if question.name == "variant_count":
            return int((self.variants >= 0).sum()), None
        if question.section == "rho":
            return self.rho(question.name, answer), None
        if isinstance(answer, dict) and question.section == "variant_reads":
            return self.rows(answer, self.variants, "variant_index"), None
        return answer, None

    def associations(self, answer: Associations, limit: int | None) -> tuple[Associations, Any]:
        vi = self.variants[answer.variant_index.astype(np.int64)]
        ai = self.analyses[answer.analysis_index.astype(np.int64)]
        keep = np.flatnonzero((vi >= 0) & (ai >= 0))
        order = keep[np.lexsort((ai[keep], vi[keep]))]
        own = answer.take(order)
        projected = replace(
            own,
            variant_index=vi[order],
            analysis_index=ai[order],
            variant_space=self.reference.variant_space,
            analysis_space=self.reference.analysis_space,
            sample_sizes=self._project_sample_sizes(own.sample_sizes),
        )
        return projected.head(limit), own.head(limit)

    def _project_sample_sizes(self, sizes: np.ndarray | None) -> np.ndarray | None:
        """The release's per-Analysis sample sizes (its own numbering) in the reference's
        numbering, so `effective_n` follows the projected `analysis_index`. A reference
        Analysis the release does not hold is NaN, never a neighbour's value."""
        if sizes is None:
            return None
        width = max(self.reference.analyses.values(), default=-1) + 1
        out = np.full(max(width, int(self.analyses.max(initial=-1)) + 1), np.nan)
        for own, at in enumerate(self.analyses[: len(sizes)]):
            if at >= 0:
                out[at] = sizes[own]
        return out

    def rho(self, name: str, answer: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The answers that list every Analysis, in the release's own order, restricted to
        the reference's and put in its order: `rho_row` and a whole `rho_matrix`."""
        if not (name.startswith("rho_row/") or name == "rho_matrix") or not answer:
            return answer
        ids = answer["analysis_id"]
        at = np.array([self.reference.analyses.get(a, -1) for a in ids], dtype=np.int64)
        keep = np.flatnonzero(at >= 0)
        order = keep[np.argsort(at[keep], kind="stable")]
        if name == "rho_matrix":
            both = np.ix_(order, order)
            return {"analysis_id": ids[order], "rho": answer["rho"][both],
                    "n_null": answer["n_null"][both]}
        return {key: values[order] for key, values in answer.items()}


def _index_map(mapping: dict[int, int]) -> np.ndarray:
    """`mapping` as an array indexed by its key, -1 where it has none."""
    out = np.full(max(mapping, default=-1) + 1, -1, dtype=np.int64)
    out[list(mapping)] = list(mapping.values())
    return out


def _range_last(records: list[dict[str, Any]], n_analyses: int) -> dict[str, Any]:
    """Where the range PheWAS ends: the last variant's position, read on the first
    variant's chromosome, unless the range would then hold more variants than
    `RANGE_ROWS_ASKED`, or than `RANGE_CELLS_ASKED` over the release's Analyses, when it
    ends at the last variant within both bounds (#492).

    A range question over a large release's whole first chromosome resolves tens of
    millions of rows on each side (ADR 0105 §3: 844 M cells on OGS-00016); bounded, it
    still asks the range path over many rows, and every fixture release asks it unbounded.
    """
    narrowed = narrowed_range_question(records, n_analyses)
    return records[-1] if narrowed is None else {**records[-1], "position": narrowed["end"]}


def narrowed_range_question(
    records: list[dict[str, Any]], n_analyses: int
) -> dict[str, Any] | None:
    """The range PheWAS as `_range_last` narrows it, or None where it is asked over its
    whole span (every fixture release). Where it is narrowed the proof is weaker, so
    `release_answers` says so (``narrowed_range_question``) and the rewrite records it
    beside the range questions it could not pose (#492)."""
    limit = max(1, min(RANGE_ROWS_ASKED, RANGE_CELLS_ASKED // max(n_analyses, 1)))
    first, last = records[0], records[-1]
    positions = [
        int(r["position"])
        for r in records
        if r["chromosome"] == first["chromosome"] and int(r["position"]) <= int(last["position"])
    ]
    if len(positions) <= limit:
        return None
    return {
        "chromosome": str(first["chromosome"]),
        "start": int(first["position"]),
        "end": positions[limit - 1],
        "unbounded_end": int(last["position"]),
        "variants": limit,
        "unbounded_variants": len(positions),
        "analyses": n_analyses,
    }


def _identifiers(asked: list[dict[str, Any]]) -> list[str]:
    """The asked variants' ALIDs (CPRAs from 0.4.0), then the rsIDs of those that carry one."""
    return [_variant_key(r) for r in asked] + [r["rsid"] for r in asked if r["rsid"]]


def _posed(
    asked: Reference, reference: Reference | None, cpra: bool = False
) -> tuple[list[str], tuple[str, ...]]:
    """The variant identifiers the questions name, and the absent ones they add.

    A projected question set (`reference`) asks by ALID alone, never by rsID (ADR 0109
    §8b): a splice may rename a variant (§7), and a question posed by name would then ask
    about another row, or none, in one release than in the other. Names are compared on
    their own (`projected_arrays`, ``names``). Unprojected, every question is asked as it
    always was. A 0.4.0 release (`cpra`) is not asked `rs0`, which it refuses."""
    if reference is None:
        return list(asked.identifiers), _ABSENT_IDENTIFIERS_CPRA if cpra else ABSENT_IDENTIFIERS
    return [i for i in asked.identifiers if i in reference.variants], ABSENT_ALIDS


@dataclass(frozen=True)
class _Asking:
    """The questions asked of one release with one `observed_only` flag."""

    q: Any
    ids: list[str]
    identifiers: list[str]
    first: dict[str, Any]
    last: dict[str, Any]
    observed_only: bool
    #: Whether `top_hits/limit` asks the facade for its limit. A projected question set
    #: asks for none, and the projection applies `TOP_HITS_LIMIT` after it has dropped
    #: the rows that are not the reference's.
    limited: bool = True
    #: The identifiers no release holds that the PheWAS questions add (`_posed`).
    absent: tuple[str, ...] = ABSENT_IDENTIFIERS

    def shapes(self) -> dict[str, Callable[[], Any]]:
        q, o = self.q, self.observed_only
        shapes: dict[str, Callable[[], Any]] = {
            f"analysis/{a}": partial(q.analysis, a, observed_only=o) for a in self.ids
        }
        for identifier in [*self.identifiers, *self.absent]:
            shapes[f"phewas/{identifier}"] = partial(q.phewas, identifier, observed_only=o)
        shapes["range_phewas"] = partial(
            q.range_phewas,
            self.first["chromosome"],
            self.first["position"],
            self.last["position"],
            observed_only=o,
        )
        shapes["lookup"] = partial(q.lookup, self.identifiers, self.ids, observed_only=o)
        shapes.update(self._top_hits())
        if hasattr(q, "range_by_analysis"):
            shapes["range_by_analysis"] = partial(
                q.range_by_analysis, self.first["chromosome"], 1, 10**9, observed_only=o
            )
        return shapes

    def _top_hits(self) -> dict[str, Callable[[], Any]]:
        q, o = self.q, self.observed_only
        shapes: dict[str, Callable[[], Any]] = {}
        for threshold in THRESHOLDS:
            shapes[f"top_hits/{threshold}"] = partial(
                q.top_hits, threshold=threshold, observed_only=o
            )
            for a in self.ids:
                shapes[f"top_hits/{threshold}/{a}"] = partial(
                    q.top_hits, analysis_id=a, threshold=threshold, observed_only=o
                )
        limit = TOP_HITS_LIMIT if self.limited else None
        shapes["top_hits/limit"] = partial(q.top_hits, threshold=0.2, limit=limit, observed_only=o)
        return shapes


#: The limit `top_hits/limit` asks.
TOP_HITS_LIMIT = 3

#: The shapes whose answers are also resolved to rows.
RESOLVED_SHAPES = ("lookup/", "top_hits/0.2/all", "range_phewas/")


def _resolved(q: Any, result: Any) -> tuple[dict[str, str], dict[str, list[float]]]:
    """A result's resolved rows: every field digested but `VALUES`, which are returned."""
    rows = list(q.resolve(result, include_variant_info=True))
    names = sorted({name for row in rows for name in row} - set(VALUES))
    digests = {}
    for name in names:
        values = np.empty(len(rows), dtype=object)
        values[:] = [repr(row.get(name)) for row in rows]
        digests[name] = digest_array(values)
    return digests, {kind: [float(row[kind]) for row in rows] for kind in VALUES}


def _variant_key(row: Mapping[str, Any]) -> str:
    """The key a `variants_table()` row is asked by: its `cpra` on a 0.4.0 release, its `alid`
    before (spec §21.5). The row's own columns say which, as they are the release's series'."""
    return str(row["cpra"] if "cpra" in row else row["alid"])


def probed_alids(variants: dict[int, dict[str, Any]]) -> list[str]:
    """The release's longest ALIDs, then the first at each of `PROBED_ALID_LENGTHS`."""
    alids = [_variant_key(variants[key]) for key in sorted(variants)]
    by_length = sorted(range(len(alids)), key=lambda i: (-len(alids[i].encode()), i))
    chosen = [alids[i] for i in by_length[:N_LONGEST_PROBED]]
    for length in PROBED_ALID_LENGTHS:
        at = next((a for a in alids if len(a.encode()) == length), None)
        if at is not None and at not in chosen:
            chosen.append(at)
    return chosen


#: Every range question `range_questions` can pose, in the order it names them.
RANGE_QUESTIONS: tuple[str, ...] = (
    "first",
    "to_first",
    "last",
    "from_last",
    "boundary/before",
    "boundary/after",
    "empty/between",
    "empty/chromosome",
    "shared",
    "shared/from_before",
    "shared/to_after",
)


def range_questions(variants: dict[int, dict[str, Any]]) -> dict[str, tuple[str, int, int]]:
    """The ranges the range probes ask, by name, as ``(chromosome, start, end)``.

    Chosen from the rows of `variants` (`variants_table()`), in row order, which is
    genomic order. A case the release cannot pose -- one chromosome, so no boundary;
    no shared position; no gap; every listed chromosome held -- is left out, and named
    by `unposed_range_questions`, which the rewrite logs and records in its provenance.
    """
    rows = [
        (str(variants[k]["chromosome"]), int(variants[k]["position"])) for k in sorted(variants)
    ]
    if not rows:
        return {}
    (first_chrom, first_pos), (last_chrom, last_pos) = rows[0], rows[-1]
    asked = {
        "first": (first_chrom, first_pos, first_pos),
        "to_first": (first_chrom, 1, first_pos),
        "last": (last_chrom, last_pos, last_pos),
        "from_last": (last_chrom, last_pos, CHROMOSOME_END),
    }
    asked.update(_boundary_questions(rows))
    asked.update(_empty_questions(rows))
    asked.update(_shared_questions(rows))
    return asked


def unposed_range_questions(asked: Mapping[str, Any]) -> list[str]:
    """The names in `RANGE_QUESTIONS` that `asked` (`range_questions`) leaves out, in order."""
    return [name for name in RANGE_QUESTIONS if name not in asked]


def _boundary_questions(rows: list[tuple[str, int]]) -> dict[str, tuple[str, int, int]]:
    """Either side of the first chromosome boundary: from the last variant before it to
    its chromosome's end, and from its chromosome's start to the first variant after it."""
    for (before_chrom, before_pos), (after_chrom, after_pos) in zip(rows, rows[1:], strict=False):
        if before_chrom != after_chrom:
            return {
                "boundary/before": (before_chrom, before_pos, CHROMOSOME_END),
                "boundary/after": (after_chrom, 1, after_pos),
            }
    return {}


def _empty_questions(rows: list[tuple[str, int]]) -> dict[str, tuple[str, int, int]]:
    """Between the first two variants of one chromosome with a position free between
    them, and on the first of `PROBED_CHROMOSOMES` the release lacks."""
    asked: dict[str, tuple[str, int, int]] = {}
    for (chrom, pos), (next_chrom, next_pos) in zip(rows, rows[1:], strict=False):
        if chrom == next_chrom and next_pos - pos >= 2:
            asked["empty/between"] = (chrom, pos + 1, next_pos - 1)
            break
    held = {chrom for chrom, _ in rows}
    lacked = next((chrom for chrom in PROBED_CHROMOSOMES if chrom not in held), None)
    if lacked is not None:
        asked["empty/chromosome"] = (lacked, 1, CHROMOSOME_END)
    return asked


def _shared_questions(rows: list[tuple[str, int]]) -> dict[str, tuple[str, int, int]]:
    """At the first position several variants share: the position alone, from the
    position before it on its chromosome, and to the position after it."""
    at = next((i for i in range(len(rows) - 1) if rows[i] == rows[i + 1]), None)
    if at is None:
        return {}
    chrom, pos = rows[at]
    before, after = _neighbouring_positions(rows, at)
    return {
        "shared": (chrom, pos, pos),
        "shared/from_before": (chrom, before, pos),
        "shared/to_after": (chrom, pos, after),
    }


def _neighbouring_positions(rows: list[tuple[str, int]], at: int) -> tuple[int, int]:
    """The positions either side of row `at`'s on its chromosome: the last before it
    (1 if none) and the first after it (`CHROMOSOME_END` if none)."""
    chrom, pos = rows[at]
    same = [p for c, p in rows if c == chrom]
    lower = [p for p in same if p < pos]
    higher = [p for p in same if p > pos]
    return max(lower, default=1), min(higher, default=CHROMOSOME_END)


def refusal_questions(
    q: Any, absent: Sequence[str] = ABSENT_IDENTIFIERS
) -> dict[str, Callable[[], Any]]:
    """The questions the contract answers with an error, by a stable name (module
    docstring). `absent` are the identifiers its lookup names: a projected question set's
    are ALIDs alone (`_posed`)."""
    return {
        "top_hits/unknown_analysis": partial(
            q.top_hits, analysis_id=UNKNOWN_ANALYSIS, threshold=THRESHOLDS[0]
        ),
        "analysis/unknown_analysis": partial(q.analysis, UNKNOWN_ANALYSIS),
        "lookup/unknown_analysis": partial(q.lookup, list(absent), [UNKNOWN_ANALYSIS]),
        "range_phewas/unsupported_chromosome": partial(
            q.range_phewas, UNSUPPORTED_CHROMOSOME, 1, CHROMOSOME_END
        ),
        "variants_in_range/unsupported_chromosome": partial(
            q.variants_in_range, UNSUPPORTED_CHROMOSOME, 1, CHROMOSOME_END
        ),
    }


#: The sections of `release_answers` that `questions` asks into, beside the two tables.
SECTIONS = (
    "shapes", "alid_probes", "variant_reads", "indexed_subsets", "misses", "range_probes",
    "refusals", "rho",
)


@dataclass(frozen=True)
class Question:
    """One question asked of a release: the section of the answers it belongs to, its
    name there, how to ask it, the errors that are its answer rather than a failure, and
    whether its rows are also resolved (`RESOLVED_SHAPES`)."""

    section: str
    name: str
    ask: Callable[[], Any]
    refusals: tuple[type[Exception], ...] = ()
    resolved: bool = False


def questions(
    q: Any,
    variants: Mapping[int, Mapping[str, Any]],
    path: str | Path,
    reference: Reference | None = None,
) -> Iterator[Question]:
    """Every question asked of the release `q` reads, once, in a fixed order: the one
    enumeration both renderings of `release_answers` -- digests and readable rows -- read,
    so a question added here is in both. `variants` is `q.variants_table()`.

    With a `reference` the questions are its own, posed by `analysis_id` and ALID alone, never
    by rsID (`_posed`; so the rsID misses are not asked), and an Analysis of it the release
    does not hold is not asked about by name, as that would refuse the whole question: it is
    asked alone, and the refusal is its answer (``refusals``, ``unheld/<analysis_id>``),
    never an empty answer."""
    asked = reference_of(q, variants) if reference is None else reference
    ids = asked.ids if reference is None else _held(q, asked.ids)
    identifiers, absent = _posed(asked, reference, _is_cpra(variants))
    yield from _shape_questions(q, variants, reference)
    yield from _probe_questions(q, asked.probed, ids)
    yield from _variant_read_questions(q, [*identifiers, *absent], asked.ranges)
    yield from _subset_questions(q, path, ids)
    if reference is None:
        # The misses ask by rsID, which a projected question set never does (`_posed`).
        yield from _miss_questions(q, identifiers, ids, _is_cpra(variants))
    yield from _range_probe_questions(q, asked.ranges)
    yield from _rho_questions(q, ids)
    for name, ask in refusal_questions(q, absent).items():
        yield Question("refusals", name, ask, REFUSAL_ERRORS)
    if reference is not None:
        held = set(ids) | {r["analysis_id"] for r in q.analyses_table().values()}
        for a in sorted(set(asked.analyses) - held):
            yield Question(
                "refusals", f"unheld/{a}", partial(q.analysis, a), (UnknownAnalysisError,)
            )


def _shape_questions(
    q: Any, variants: Mapping[int, Mapping[str, Any]], reference: Reference | None
) -> Iterator[Question]:
    """`query_shapes`, with the refusal a Dense or Hybrid release gives an unstored tier."""
    for name, shape in query_shapes(q, variants, reference).items():
        refused = (UnstoredThresholdError,) if expects_refusal(q, name) else ()
        yield Question("shapes", name, shape, refused, name.startswith(RESOLVED_SHAPES))


def _probe_questions(q: Any, alids: list[str], ids: list[str]) -> Iterator[Question]:
    """Each probed ALID's PheWAS, and one lookup of them all (module docstring)."""
    for alid in alids:
        yield Question("alid_probes", f"phewas/{alid}", partial(q.phewas, alid))
    yield Question("alid_probes", "lookup", partial(q.lookup, alids, ids))


def _variant_read_questions(
    q: Any, identifiers: list[str], asked: dict[str, tuple[str, int, int]]
) -> Iterator[Question]:
    """The variant-only reads (#484): the count, the rows of `identifiers` (the spread and
    the absent ones), and the rows of every range probe."""
    yield Question("variant_reads", "variant_count", q.variant_count)
    yield Question("variant_reads", "variants", partial(q.variants, identifiers))
    for name, (chrom, start, end) in asked.items():
        yield Question(
            "variant_reads", f"variants_in_range/{name}",
            partial(q.variants_in_range, chrom, start, end),
        )


def _miss_questions(
    q: Any, identifiers: list[str], ids: list[str], cpra: bool = False
) -> Iterator[Question]:
    """Each absent rsID's PheWAS, and a lookup of the spread identifiers with them."""
    absent = _ABSENT_RSIDS_CPRA if cpra else ABSENT_RSIDS
    for rsid in absent:
        yield Question("misses", f"phewas/{rsid}", partial(q.phewas, rsid))
    yield Question("misses", "lookup", partial(q.lookup, [*identifiers, *absent], ids))


def _range_probe_questions(
    q: Any, asked: dict[str, tuple[str, int, int]]
) -> Iterator[Question]:
    """Each range probe's `range_phewas`, Observed-Only and not."""
    for name, (chrom, start, end) in asked.items():
        for observed_only, flag in ((False, "all"), (True, "observed_only")):
            yield Question(
                "range_probes", f"range_phewas/{name}/{flag}",
                partial(q.range_phewas, chrom, start, end, observed_only=observed_only),
            )


#: What a Rho question may be refused with, other than as a failure: an Analysis a Hybrid
#: release's Rho Matrix holds no Rho for (#496), and one the release does not hold.
RHO_REFUSALS = (OverflowOnlyAnalysisError, UnknownAnalysisError)


def _rho_questions(q: Any, ids: list[str]) -> Iterator[Question]:
    """The Rho readers (ADR 0025), on a Dense or Hybrid release; a Ragged one has none.

    Each of `ids` is asked `rho_row`, each consecutive pair of them `rho` and
    `rho_matrix` (in the order named, reversed), and the whole `rho_matrix`: on a release
    with no Rho Matrix these answer empty, and on a Hybrid release one of whose Analyses
    is Overflow-only (#496) the questions that name it are refused, and are answered as
    that refusal (`RHO_REFUSALS`). An Analysis no release holds is refused as unknown."""
    if not hasattr(q, "rho_matrix"):
        return
    yield Question("rho", "rho_matrix", q.rho_matrix, RHO_REFUSALS)
    yield Question("rho", "rho_row/unknown_analysis", partial(q.rho_row, UNKNOWN_ANALYSIS),
                   RHO_REFUSALS)
    for a in ids:
        yield Question("rho", f"rho_row/{a}", partial(q.rho_row, a), RHO_REFUSALS)
    for a, b in zip(ids, ids[1:], strict=False):
        yield Question("rho", f"rho/{a}/{b}", partial(q.rho, a, b), RHO_REFUSALS)
        yield Question("rho", f"rho_matrix/{b}/{a}", partial(q.rho_matrix, [b, a]), RHO_REFUSALS)


def _subset_questions(q: Any, path: str | Path, ids: list[str]) -> Iterator[Question]:
    """Each Indexed Variant Subset's answer for the spread Analyses, Observed-Only and
    not (ADR 0061): a subset records its parent release, so a derived release that
    carries it on must answer through it as its source did."""
    for subset in list_indexed_subsets(path):
        for analysis_id in ids:
            for observed_only, flag in ((False, "all"), (True, "observed_only")):
                yield Question(
                    "indexed_subsets", f"{subset}/{analysis_id}/{flag}",
                    partial(
                        q.analysis, analysis_id, observed_only=observed_only,
                        indexed_subset=subset,
                    ),
                )


def _walk(
    q: Any,
    variants: Mapping[int, Mapping[str, Any]],
    path: str | Path,
    reference: Reference | None = None,
    projector: _Projector | None = None,
    workers: int | None = None,
    owned: bool = True,
) -> Iterator[tuple[Question, Any, Any]]:
    """Each question with its answer: what it returned, or the refusal it is expected to
    raise, and, projected (`_Projector`), the answer's rows in the release's own indices
    (None unless `owned`). Any other error is a failure, raised.

    The whole-Analysis questions a hold holds are asked on forked workers, each answer
    projected where it is asked, and taken in question order (`_Answering`).

    Projected, a native facade is asked through its `_answering_only` the Analyses the
    projection maps (`_Projector.analyses`): a row of an Analysis the reference does not map
    is dropped by the projection, and is dropped before anything is derived from it, so its
    Analysis cannot refuse the question (opengwasdb ADR 0112 §8b compares the kept Analyses'
    rows alone). The hook is looked up on the facade's class, never through an instance: a
    caller's `query=` adapter that forwards attributes to a facade behind it would otherwise
    hand back that facade, answering past the adapter. An adapter that defines no hook of its
    own is asked as it is, and its answers are projected as they come."""
    if projector is not None:
        scope = getattr(type(q), "_answering_only", None)
        if scope is not None:
            q = scope(q, projector.analyses >= 0)
    with banded.budget(workers):
        asked = list(questions(q, variants, path, reference))
    whole = [k for k, question in enumerate(asked) if _whole_analysis(question) is not None]
    top = {k for k, question in enumerate(asked) if _top_hit(question)}
    holds = _hold_batches(q, asked, whole, top, workers)
    # Each top-hit tier array read once for every question that asks it (`top_hits.sharing`),
    # and each tier's `n` cells read once for both flags and every slice (`keeping_n`).
    tiers = SharedTiers()
    kept_n = KeptN()
    upcoming = list(holds)
    # Each run of a tier's per-Analysis top hits asked on workers (`_Answering`), forked as
    # its first is asked: the tier's whole-release question before it has read the tier and
    # its `n` here (`sharing`, `keeping_n`), and each worker inherits them.
    slice_runs = [run for run in _runs([k for k, x in enumerate(asked) if _top_hit_slice(x)])
                  if len(run) > 1]
    slicing: _Answering | None = None
    # The exceptions every hold's bands share, read once a walk where it holds more than
    # once (`KeptExceptions`).
    kept_exceptions = _kept_exceptions(q, holds)
    open_holds: list[tuple[_HoldBatch, ExitStack, Any]] = []
    answering: _Answering | None = None
    try:
        with ExitStack() as held:
            for k, question in enumerate(asked):
                # Every read of the question within the walk's worker budget (`banded.budget`)
                # and its shared tiers, set and reset around it: neither is left set while
                # the caller runs.
                kept: AbstractContextManager[None] = (
                    keeping_n(kept_n) if k in top else nullcontext()
                )
                found: tuple[Any, Any] | None = None
                with banded.budget(workers), sharing(tiers), kept:
                    if upcoming and k == upcoming[0].first:
                        batch = upcoming.pop(0)
                        stack = held.enter_context(ExitStack())
                        # The grouped read is the release's, as a question's is: its damage
                        # is `UnreadableRelease`, read here or on workers (`banded._run`).
                        with reading_release(path):
                            holding = stack.enter_context(
                                holding_analyses(
                                    q, batch.ids, workers=workers, exceptions=kept_exceptions
                                )
                            )
                        if holding is not None:
                            answering = _Answering(
                                asked, batch.asked, projector, owned,
                                _answer_workers(q, workers),
                            )
                            stack.callback(answering.close)
                        open_holds.append((batch, stack, holding))
                    if slice_runs and k == slice_runs[0][0]:
                        slicing = _Answering(
                            asked, slice_runs.pop(0), projector, owned,
                            banded.worker_count(workers),
                        )
                    if answering is not None and k in answering:
                        found = answering.take(k)
                    elif slicing is not None and k in slicing:
                        found = slicing.take(k)
                        if slicing.done:
                            slicing.close()
                            slicing = None
                    else:
                        try:
                            answer = question.ask()
                        except question.refusals as refused:
                            answer = refused
                for batch, stack, holding in list(open_holds):
                    if k == batch.last and holding is not None:
                        holding.release_planes()
                    if k == batch.kept_until:
                        stack.close()
                        open_holds.remove((batch, stack, holding))
                        answering = None
                if found is not None:
                    yield question, found[0], found[1]
                    found = None
                elif projector is None:
                    yield question, answer, None
                else:
                    projected, own = projector.apply(question, answer)
                    answer = None
                    yield question, projected, own if owned else None
                    # Let go of this answer before the next is asked: a whole tier's rows are
                    # gigabytes, and the walk holds one answer at a time (opengwasdb#599).
                    projected = own = None
                answer = None
    finally:
        if slicing is not None:
            slicing.close()
        tiers.close()
        kept_n.clear()
        if kept_exceptions is not None:
            kept_exceptions.close()


def _runs(ks: list[int]) -> list[list[int]]:
    """`ks` (ascending) cut into runs of consecutive positions."""
    runs: list[list[int]] = []
    for k in ks:
        if runs and k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    return runs


def _kept_exceptions(q: Any, holds: Sequence[_HoldBatch]) -> KeptExceptions | None:
    """The exceptions of every column `holds` hold, kept for the walk (`KeptExceptions`)
    where it holds more than once; None where one hold reads them all."""
    if len(holds) < 2:
        return None
    cols = {c for batch in holds for c in _columns_of(q, batch.ids).values() if c is not None}
    return KeptExceptions(sorted(cols)) if cols else None


@dataclass(frozen=True)
class _HoldBatch:
    """Whole Analyses `_walk` holds together: from question `first` to `last`, its planes;
    its `n` columns to `kept_until`."""

    first: int
    last: int
    kept_until: int
    ids: list[str]
    #: The whole-Analysis questions it holds for, in order.
    asked: tuple[int, ...] = ()


def _hold_batches(
    q: Any, asked: list[Question], whole: list[int], top: Collection[int], workers: int | None
) -> list[_HoldBatch]:
    """The holds of the whole-Analysis questions `whole` (positions in `asked`).

    Where every Analysis they ask fits one hold (`dense_columns.hold_batch_columns`), they
    are held once, from the first to the last, Observed-Only and not, and their `n` kept
    through the top hits, whose Analyses' slices read it: each chunk read once a walk. Where
    they do not -- the splice's Increment asks 435 Analyses whole, 142 GB decoded a release
    (opengwas/opengwasdb#599) -- each run of consecutive whole questions is held in
    consecutive batches of at most that many Analyses, each batch let go of after its last
    question, and a batch cut, where it can be, where a chunk column group starts."""
    if not whole:
        return []
    ids = [cast(str, _whole_analysis(asked[k])) for k in whole]
    column = _columns_of(q, ids)
    capacity = _hold_capacity(q)
    distinct = {c for c in column.values() if c is not None}
    if capacity is None or len(distinct) <= capacity[0]:
        kept_until = max(whole[-1], max(top)) if top else whole[-1]
        return [
            _HoldBatch(whole[0], whole[-1], kept_until, list(dict.fromkeys(ids)), tuple(whole))
        ]
    most, width = capacity
    batches: list[_HoldBatch] = []
    runs: list[list[int]] = []
    for k in whole:
        if runs and k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    at = dict(zip(whole, ids, strict=True))
    for run in runs:
        current: list[int] = []
        held: set[int] = set()
        for k in run:
            col = column[at[k]]
            if col is not None and col not in held and len(held) == most:
                # Full: the batch ends, before the columns of the next one's chunk group
                # where it holds some and others before them.
                group = col // width
                tail = 0
                while tail < len(current) and _group(column[at[current[-1 - tail]]], width) in (
                    group, None
                ):
                    tail += 1
                cut = len(current) - tail if 0 < tail < len(current) else len(current)
                batches.append(_batch(current[:cut], at))
                current = current[cut:]
                held = {c for c in (column[at[j]] for j in current) if c is not None}
            current.append(k)
            if col is not None:
                held.add(col)
        if current:
            batches.append(_batch(current, at))
    return batches


def _batch(ks: list[int], at: Mapping[int, str]) -> _HoldBatch:
    return _HoldBatch(ks[0], ks[-1], ks[-1], list(dict.fromkeys(at[k] for k in ks)), tuple(ks))


def _group(col: int | None, width: int) -> int | None:
    return None if col is None else col // width


def _columns_of(q: Any, ids: Sequence[str]) -> dict[str, int | None]:
    """Each of `ids`' column in `q`'s Analyses, None for one it does not hold (it refuses
    when asked, and is held by no batch) or a facade that says none."""
    analyses = getattr(q, "_analyses", None)
    out: dict[str, int | None] = {}
    for analysis_id in dict.fromkeys(ids):
        try:
            out[analysis_id] = None if analyses is None else analyses.require_index(analysis_id)
        except UnknownAnalysisError:  # not the release's: asked, and refused
            out[analysis_id] = None
    return out


def _hold_capacity(q: Any) -> tuple[int, int] | None:
    """The most columns one hold of `q`'s Dense grid reads together, and its chunks'
    column width; None where `q` has no Dense grid, and so holds nothing."""
    from ogquery.associations.dense import DenseGridReader

    dense = getattr(q, "_dense", None)
    reader = getattr(dense if dense is not None else q, "_grid", None)
    if not isinstance(reader, DenseGridReader):
        return None
    return hold_batch_columns(reader), int(reader._z.array.chunks[1])


#: Bytes a worker asking and projecting a whole-Analysis answer takes of its own, per row of
#: the Dense grid: on the splice's staged release (24.4 M rows, opengwas/opengwasdb#599),
#: 16 workers took 18.8 GB over their parent's 20.9 GB (proportional set size, the whole
#: process tree 39.7 GB), 48 bytes a row each; rounded up.
ANSWER_ROW_BYTES = 64

#: Bytes the whole-Analysis answers asked at once may take, together: eight holds'
#: (`dense_columns.HELD_BYTES`), which on that release keeps 16 answers asked at once and
#: the walk within 40 GB.
ANSWER_BYTES = 8 * HELD_BYTES


def _answer_workers(q: Any, workers: int | None) -> int:
    """The workers a hold's whole-Analysis questions are asked on (`_Answering`): the walk's
    (`banded.worker_count`), no more than keep the answers being asked at once -- one a
    worker, each up to `ANSWER_ROW_BYTES` a row of `q`'s Dense grid -- within
    `ANSWER_BYTES`. At least one, which asks them here."""
    count = banded.worker_count(workers)
    dense = getattr(q, "_dense", None)
    reader = getattr(dense if dense is not None else q, "_grid", None)
    rows = int(getattr(reader, "n_variants", 0) or 0)
    if rows <= 0:
        return count
    return max(1, min(count, ANSWER_BYTES // (rows * ANSWER_ROW_BYTES)))


class _Answering:
    """A hold's whole-Analysis questions `ks` (positions in `asked`), asked on `workers`
    forked processes while the hold holds their columns (`banded.pooled`): each worker
    inherits the hold, asks its question, projects the answer (`_Projector.apply`) and hands
    it back through a file (`handoff`), never a pipe; the walk takes them in question order.
    At most `banded.window(workers)` are asked and not yet taken. A question's refusal is
    its answer, as asked here; any other error -- `UnreadableRelease` among them -- is
    raised as the walk takes that question. Where the workers cannot fork, each question is
    asked here as it is taken, as the walk asks any other."""

    def __init__(
        self,
        asked: Sequence[Question],
        ks: Sequence[int],
        projector: _Projector | None,
        owned: bool,
        workers: int,
    ) -> None:
        self._ks = list(ks)
        self._asked = frozenset(self._ks)
        self._last = self._ks[-1] if self._ks else -1
        self._directory = tempfile.mkdtemp(prefix="ogquery-answers-")
        parent = os.getpid()
        directory = self._directory

        def answer(band: banded.Band) -> Any:
            question = asked[band[0]]
            try:
                found = question.ask()
            except question.refusals as refused:
                found = refused
            if projector is None:
                pair: tuple[Any, Any] = (found, None)
            else:
                pair = projector.apply(question, found)
            found = None
            if not owned:
                pair = (pair[0], None)
            if os.getpid() == parent:
                return pair
            _derive(pair[0])
            return hand(pair, directory)

        self._results: Iterator[tuple[banded.Band, Any]] | None = banded.pooled(
            answer, [(k, k + 1) for k in self._ks], workers
        )

    def __contains__(self, k: object) -> bool:
        return k in self._asked

    @property
    def done(self) -> bool:
        """Whether every question has been taken."""
        return self._results is None

    def take(self, k: int) -> tuple[Any, Any]:
        """Question `k`'s answer: `(projected, own)`, as the walk yields it."""
        assert self._results is not None
        band, value = next(self._results)
        if band[0] != k:
            raise RuntimeError(f"question {band[0]} was answered where {k} was taken")
        if k == self._last:
            # The last taken: the pool ends as a finished read does (`banded.pooled`).
            if next(self._results, None) is not None:
                raise RuntimeError("a hold's questions were answered past its last")
            self._results = None
        return cast(tuple[Any, Any], taken(value) if isinstance(value, Handed) else value)

    def close(self) -> None:
        """The workers ended, and every answer not taken removed."""
        if self._results is not None:
            close = getattr(self._results, "close", None)
            self._results = None
            if close is not None:
                close()
        shutil.rmtree(self._directory, ignore_errors=True)


#: The columns an answer derives as object arrays of labels: derived where it is taken,
#: as they would cross as a pickled object per row.
_LABELS = frozenset({"association_status", "n_basis"})


def _derive(answer: Any) -> None:
    """Every numeric column `answer` derives -- `beta` and `pval` from `z` and `se`,
    `r2_pred`, `effective_n` -- derived now, and kept on the record, on the worker that
    asked it (`_Answering`): 2 s of a 9.5 M-row answer on the splice's staged release, which
    the walk taking each answer in turn would otherwise spend (opengwas/opengwasdb#599). The
    values are the record's own either way."""
    if isinstance(answer, Associations):
        for key in answer:
            if key not in _LABELS:
                answer[key]


def _top_hit(question: Question) -> bool:
    """Whether a question is a ``shapes`` ``top_hits/...`` one (`_walk` keeps their `n`)."""
    return question.section == "shapes" and question.name.startswith("top_hits/")


def _top_hit_slice(question: Question) -> bool:
    """Whether a question is one Analysis's top hits in a tier --
    ``top_hits/<threshold>/<analysis_id>/<flag>`` -- which `_walk` asks on workers, a run of
    a tier's at a time, once the tier's whole-release question has read it here."""
    return _top_hit(question) and question.name.count("/") == 3


def _whole_analysis(question: Question) -> str | None:
    """The Analysis a question asks for whole -- ``shapes`` ``analysis/<id>/<flag>``, each
    Analysis asked Observed-Only and not -- or None: the questions `_walk` answers from one
    grouped read of their columns (`dense_columns.holding_analyses`, opengwas/ogquery#58)."""
    if question.section != "shapes" or not question.name.startswith("analysis/"):
        return None
    return question.name[len("analysis/") :].rsplit("/", 1)[0]


def _digested(answer: Any) -> dict[str, str]:
    """One answer digested: a refusal's type and message, an association answer's
    arrays, a count, or a variant-only read's rows column by column."""
    if isinstance(answer, Exception):
        return refusal_digest(answer)
    if isinstance(answer, Associations):
        digests = result_digests(dict(answer))
        del digests[PVAL]  # kept as values (`_render`)
        return digests
    if isinstance(answer, int):
        return {"count": digest_array(np.asarray([answer], dtype="int64"))}
    if _is_arrays(answer):
        return {name: digest_array(values) for name, values in sorted(answer.items())}
    return _table_digests(answer)


def _is_arrays(answer: Any) -> bool:
    """Whether `answer` is a Rho reader's: named numpy arrays, not a table's rows."""
    return bool(answer) and all(isinstance(v, np.ndarray) for v in answer.values())


def open_query(path: str | Path) -> Any:
    """The query facade over the release at `path`, opened by the Store Reader alone:
    no Variant Table reader, so a 0.2.x release is refused (`release.open_release`)."""
    from ogquery.facade import query_release
    from ogquery.release import open_release

    return query_release(open_release(Path(path)))


def _open(
    path: str | Path, query: QueryOpener | None, reference_ns: Mapping[str, float] | None = None
) -> Any:
    """The release at `path` opened by `query` (`open_query`), each Analysis `reference_ns`
    names read at the reference N stated for it (`facade.query_release`)."""
    opened = (query if query is not None else open_query)(Path(path))
    return opened if reference_ns is None else opened._stated_reference_ns(reference_ns)


def release_answers(
    path: str | Path,
    *,
    query: QueryOpener | None = None,
    readable: bool = True,
    reference: Reference | None = None,
    workers: int | None = None,
    reference_ns: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Every answer the release at `path` gives, asked once (`questions`) and rendered
    twice: ``digests`` (`release_digests`) and, with `readable`, ``readable``
    (`readable_answer`). `query` opens the release (`open_query` by default; module
    docstring).

    With a `reference` (`reference_of`, of another release) the release is asked the
    reference's questions, and every answer is projected onto the reference's index
    space (`Reference`), before any limit: its tables hold the reference's rows, an
    association answer its rows for the reference's Analyses and variants in the
    reference's numbering and order, and an Analysis the release does not hold is
    refused (``refusals``). Two releases, one spliced from the other, then answer
    comparably. A release asked its own `reference_of` answers as it would unprojected,
    with every answer's rows in `(variant_index, analysis_index)` order.

    **Order.** A projected association answer is in that canonical order by design (ADR
    0109 §8b), not the facade's: the facade lists a Ragged or Hybrid release's hits Analysis by
    Analysis, which an index renumbering would reorder. So `top_hits/limit`, asked without a
    limit, is the unlimited answer in canonical order, cut to `TOP_HITS_LIMIT` rows after the
    projection. Its rows can differ from the same release's unprojected `limit=3`, whose
    selection follows the facade's order. Projected of itself equals the unlimited native
    answer in canonical order, limited. Every digest the projection produces is stamped with
    the reference's index spaces, never the release's own. `workers` and `reference_ns` are
    `projected_answers`'."""
    if workers is not None:
        banded.checked_workers(workers)
    with _open(path, query, reference_ns) as q:
        own_variants = variant_columns(q)
        variants, analyses = own_variants, q.analyses_table()
        asked = reference_of(q, variants) if reference is None else reference
        projector = None
        if reference is not None:
            axis = _own_axis(q)
            packed = None if axis is None else axis.packed_keys()
            projector = _Projector(reference, variants, analyses, packed=packed)
            del packed
            variants, analyses = projector.tables(variants, analyses)
        digests: dict[str, Any] = {
            "adapter": adapter_name(q),
            "variants_table": _table_digests(variants),
            "analyses_table": _table_digests(analyses),
            "resolved": {},
            **{kind: {} for kind in VALUES},
            **{section: {} for section in SECTIONS},
            "unposed_range_questions": unposed_range_questions(asked.ranges),
            **({} if asked.narrowed is None else {"narrowed_range_question": asked.narrowed}),
        }
        shown: dict[str, Any] = {
            "variants_table": _readable_variants(variants, asked.probed),
            "analyses_table": readable_answer(analyses, len(analyses), key="analysis_index"),
            **{section: {} for section in SECTIONS},
        }
        walked = _walk(q, own_variants, path, reference, projector, workers)
        for question, answer, own in walked:
            _render(q, question, answer, digests, shown if readable else None, own)
    return {"digests": digests, "readable": shown} if readable else {"digests": digests}


def _render(
    q: Any,
    question: Question,
    answer: Any,
    digests: dict[str, Any],
    shown: dict[str, Any] | None,
    own: Any = None,
) -> None:
    """Put one answer in both renderings: its digest (and resolved rows, where the question
    asks for them, of `own` -- the answer's rows in the release's own indices -- when it
    was projected), and its readable rows unless `shown` is None."""
    digests[question.section][question.name] = _digested(answer)
    if isinstance(answer, Associations):
        digests[PVAL][f"{question.section}/{question.name}"] = [float(p) for p in answer[PVAL]]
    if question.resolved and not isinstance(answer, Exception):
        rows = answer if own is None else own
        digests["resolved"][question.name], values = _resolved(q, rows)
        digests[LOG10_P][question.name] = values[LOG10_P]
        digests[PVAL][f"resolved/{question.name}"] = values[PVAL]
    if shown is not None:
        shown[question.section][question.name] = _readable(answer)


def release_digests(
    path: str | Path,
    *,
    query: QueryOpener | None = None,
    reference: Reference | None = None,
    workers: int | None = None,
    reference_ns: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Every answer the release at `path` gives, digested; `VALUES` kept as numbers.
    The rewrite's proof (`release_answers`, without the readable rows). `workers` and
    `reference_ns` are `projected_answers`'."""
    digests: dict[str, Any] = release_answers(
        path,
        query=query,
        readable=False,
        reference=reference,
        workers=workers,
        reference_ns=reference_ns,
    )["digests"]
    return digests


def projected_arrays(
    path: str | Path,
    reference: Reference,
    *,
    query: QueryOpener | None = None,
    workers: int | None = None,
    reference_ns: Mapping[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """The decoded, projected answers themselves, before any hashing: the numbers the
    **answer proof** of a splice compares (ADR 0109 §8b, part 2), exactly, or `eaf` within
    the releases' steps (`array_differences`).

    It is not the **cell proof** (§8b, part 1): that reads every cell of every kept and added
    Analysis, in banded reads of both grids and both CSRs, and recomputes the new Rho pairs.
    These are the answers to the question set alone, and opengwasdb#521 owns the cell proof.

    Asked and projected exactly as `release_answers` does with `reference` -- by
    `analysis_id` and ALID, never by rsID -- and returned by section and question:

    - an association answer as its arrays (`variant_index`, `analysis_index`, `z`, `se`,
      `beta`, `pval`, `eaf`, `association_status`, and `n` where it has one), in the
      reference's numbering and canonical order;
    - a Rho answer as its arrays, which `array_differences` compares bitwise;
    - a variant-only read, and the projected ``tables`` (``variants_table``,
      ``analyses_table``), column by column, keyed by the reference's index (the
      ``variant_index`` or ``analysis_index`` column);
    - a count as a one-element array; a refusal as the exception itself, whose type and
      message are its answer.

    **Names apart.** A variant's names, its `rsid` and `source_alid` (`source_cpra` from 0.4.0;
    `_name_columns`), are
    not among a variant table's columns: they are under ``names``, keyed by
    ``<section>/<question>``, so a rename §7 permits fails no numeric comparison and the
    proof can hold each name difference against the list splice made. `release_digests` is
    unchanged and digests the same answers.

    It is `projected_answers`, each answer kept: a caller comparing two releases walks
    both with `projected_answers` in lockstep instead, and holds one answer of each.
    `workers` and `reference_ns` are `projected_answers`'."""
    found: dict[str, dict[str, Any]] = {
        **{section: {} for section in SECTIONS},
        "tables": {},
        "names": {},
    }
    for section, name, answer in projected_answers(
        path, reference, query=query, workers=workers, reference_ns=reference_ns
    ):
        found[section][name] = answer
    return found


class ProjectedAnswer(NamedTuple):
    """One answer of `projected_answers`: where `projected_arrays` puts it, and what it is."""

    section: str
    name: str
    answer: Any


def projected_answers(
    path: str | Path,
    reference: Reference,
    *,
    query: QueryOpener | None = None,
    workers: int | None = None,
    reference_ns: Mapping[str, float] | None = None,
) -> Iterator[ProjectedAnswer]:
    """`projected_arrays`' answers one at a time, in question order, each as
    ``(section, name, answer)`` where `projected_arrays` puts it: the projected
    ``tables`` first -- ``variants_table`` with its names under ``names`` at
    ``tables/variants_table``, then ``analyses_table`` -- then each question's answer, a
    variant-only read's names after it. `projected_arrays` is this, collected.

    Two releases asked the same `reference` yield the same answers in the same order, so a
    proof walks both in lockstep (``zip``), compares each pair (`array_differences` of the
    two as one-answer sections) and drops it: it holds one answer of each release at a time,
    never all of them (opengwas/opengwasdb#599). The release stays open until the walk ends
    or the generator is closed.

    The variant table is read by column (`variant_columns`), and the Analyses the questions
    ask whole are read together, each chunk once (`dense_columns.holding_analyses`).

    **`workers`.** Every banded read of the walk -- the whole Analyses, a wide scatter of
    `n` cells, a whole top-hit tier, the Overflow's pair placement -- runs on at most
    `workers` forked processes (`banded.budget`; `banded.DEFAULT_WORKERS`, at most 16,
    unless given). A caller that already runs several walks at once, on a pool of its own,
    gives each its share: 1 reads in this process, and forks nothing. `workers` is a
    positive int; anything else is refused (`ValueError`) when the walk is asked for, before
    the release is opened. The reads fall back to this process, in band order, by themselves
    where they cannot fork: on a platform without `fork`, and in a daemonic process (a
    `multiprocessing.Pool` worker, which cannot have children). Either way the answers are
    the same, byte for byte (`ogquery.banded`). The default is the module's at the moment
    a read starts.

    **`reference_ns`.** By `analysis_id`, the reference N each named Analysis's completion
    applied, for a release that records none (`facade.query_release`): a release completed
    before `completion_reference_n` was written, whose rule the caller can state. A stated N
    the release contradicts is refused, and no other Analysis is given one."""
    if workers is not None:
        banded.checked_workers(workers)
    return _projected_answers(path, reference, query, workers, reference_ns)


#: Rows of a projected walk's variant table one worker reads at a time (`_in_slices`): its
#: keys mapped onto the reference, or its kept rows' columns read from the sidecars.
TABLE_ROWS = 1 << 20


def _in_slices(read: Callable[[int, int], Any], n: int, workers: int | None) -> Iterator[Any]:
    """``read(lo, hi)`` of each slice of `TABLE_ROWS` of `n` rows, in order: on the walk's
    workers (`banded.pooled`), each handed back through a file (`hand`), or here where the
    workers cannot fork. The parent's thread would otherwise read the whole variant table
    alone: 130 s of the splice's staged release walked on a quiet host, 620 s on a loaded
    one, with every worker idle (opengwas/opengwasdb#599)."""
    bands = banded.bands_of(n, TABLE_ROWS)
    parent = os.getpid()
    directory = tempfile.mkdtemp(prefix="ogquery-table-")

    def work(band: banded.Band) -> Any:
        value = read(*band)
        return value if os.getpid() == parent else hand(value, directory)

    try:
        for _, value in banded.pooled(work, bands, workers):
            yield taken(value) if isinstance(value, Handed) else value
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _looked_up(
    keys: VariantKeys, packed: tuple[np.ndarray, np.ndarray], workers: int | None
) -> np.ndarray:
    """`keys.lookup_packed(*packed)`, a slice of rows at a time (`_in_slices`): the keys'
    index built here, once, and each worker's searches made against it."""
    data, offsets = packed
    n = len(offsets) - 1
    keys.prepare()

    def read(lo: int, hi: int) -> np.ndarray:
        first, stop = int(offsets[lo]), int(offsets[hi])
        return keys.lookup_packed(data[first:stop], offsets[lo : hi + 1] - first)

    out = np.full(max(n, 0), -1, dtype=np.int64)
    at = 0
    for found in _in_slices(read, n, workers):
        out[at : at + len(found)] = found
        at += len(found)
    return out


def _variant_columns_in_slices(
    axis: Any, rows: np.ndarray, space: IndexSpace, workers: int | None
) -> VariantColumns:
    """`axis.variant_columns_of(rows)`, a slice of rows at a time (`_in_slices`), each
    slice's columns put in place as it comes: every row's value is read alone, from the
    sidecars, so the slices joined are the table read whole."""
    if len(rows) == 0:
        return cast(VariantColumns, axis.variant_columns_of(rows, expect_space=space))

    def read(lo: int, hi: int) -> VariantColumns:
        return cast(VariantColumns, axis.variant_columns_of(rows[lo:hi], expect_space=space))

    columns: dict[str, np.ndarray] = {}
    text: frozenset[str] = frozenset()
    at = 0
    for part in _in_slices(read, len(rows), workers):
        if not columns:
            text = part.text
            columns = {
                name: np.empty(len(rows), dtype=values.dtype)
                for name, values in part.columns.items()
            }
        for name, values in part.columns.items():
            columns[name][at : at + len(values)] = values
        at += len(part)
        part = None
    return VariantColumns(rows, columns, text=text)


def _projected_answers(
    path: str | Path,
    reference: Reference,
    query: QueryOpener | None,
    workers: int | None,
    reference_ns: Mapping[str, float] | None,
) -> Iterator[ProjectedAnswer]:
    with _open(path, query, reference_ns) as q:
        own_analyses = q.analyses_table()
        axis = _own_axis(q)
        packed = None if axis is None else axis.packed_keys()
        own_variants: Mapping[int, Mapping[str, Any]]
        if packed is not None:
            # Each row mapped by its packed key, and only the rows the reference keeps read
            # as columns: the variant table is the reference's rows (opengwas/opengwasdb#599).
            projector = _Projector(reference, None, own_analyses, packed=packed, workers=workers)
            del packed
            space = axis.index_space
            kept = _variant_columns_in_slices(
                axis, np.flatnonzero(projector.variants >= 0), space, workers
            )
            variants, analyses = projector.tables(kept, own_analyses)
            del kept
            own_variants = axis.variant_columns_of(
                np.arange(min(1, axis.n_variants)), expect_space=space
            )
        else:
            own_variants = variant_columns(q)
            projector = _Projector(reference, own_variants, own_analyses)
            variants, analyses = projector.tables(own_variants, own_analyses)
        # Asked with a reference, the questions read only whether the table is 0.4.0's
        # (`_is_cpra`): its first row says, and the rest is not held through the walk.
        own_variants = _first_rows(own_variants)
        columns, names = _table_columns(variants, "variant_index", named=True)
        del variants
        yield ProjectedAnswer("tables", "variants_table", columns)
        yield ProjectedAnswer("names", "tables/variants_table", names)
        del columns, names
        columns, _ = _table_columns(analyses, "analysis_index", named=False)
        yield ProjectedAnswer("tables", "analyses_table", columns)
        del columns
        walked = _walk(q, own_variants, path, reference, projector, workers, owned=False)
        for question, answer, own in walked:
            # Each answer let go of before the next is asked (`_walk`): one held at a time.
            del own
            if question.section == "variant_reads" and isinstance(answer, dict):
                columns, names = _table_columns(answer, "variant_index", named=True)
                del answer
                yield ProjectedAnswer(question.section, question.name, columns)
                yield ProjectedAnswer("names", f"{question.section}/{question.name}", names)
                del columns, names
            else:
                arrays = _arrays_of(answer)
                del answer
                yield ProjectedAnswer(question.section, question.name, arrays)
                del arrays


def _first_rows(variants: Mapping[int, Mapping[str, Any]]) -> Mapping[int, Mapping[str, Any]]:
    """A variant table's first row alone (none for an empty one): as `_is_cpra` reads it.
    Copied, never a view: a view would keep every column of the whole table alive through
    the walk (3 GB on OGS-00011)."""
    if isinstance(variants, VariantColumns):
        return VariantColumns(
            variants.index[:1].copy(),
            {name: np.array(values[:1], copy=True) for name, values in variants.columns.items()},
            text=variants.text,
        )
    first = sorted(variants)[:1]
    return {key: variants[key] for key in first}


#: A variant's names: what a splice may change at the variants it lists (ADR 0109 §7), and
#: what `projected_arrays` puts apart from the numbers, under ``names``.
NAME_COLUMNS = ("rsid", "source_alid")


def _name_columns(fields: Collection[str]) -> tuple[str, ...]:
    """`NAME_COLUMNS` of a variant table whose columns are `fields`: a 0.4.0 table (it has a
    `cpra` column) names its source `source_cpra`, and any other table `source_alid`, so a
    0.3 table gains no column."""
    return ("rsid", "source_cpra") if "cpra" in fields else NAME_COLUMNS

#: The `analyses.tsv` columns counted from the Clumps (ADR 0109 §4): a splice re-clumps, so a
#: kept Analysis's may legitimately change, and §8b leaves them to validation's `clumps.*`
#: rules. `array_differences` does not compare them.
RECLUMPED_COLUMNS = ("n_loci_5e8", "n_unclumped_5e8")


def _put(
    found: dict[str, dict[str, Any]],
    section: str,
    name: str,
    table: Mapping[int, Mapping[str, Any]],
    key: str,
    *,
    named: bool,
) -> None:
    """A row table as columns, keyed by `key`: its names (a variant table's) under
    ``names``, everything else in `section`."""
    columns, names = _table_columns(table, key, named=named)
    found[section][name] = columns
    if named:
        found["names"][f"{section}/{name}"] = names


def _table_columns(
    table: Mapping[int, Mapping[str, Any]], key: str, *, named: bool
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """`_put`'s columns and names of a row table, or of a variant table's columns."""
    if isinstance(table, VariantColumns):
        fields = sorted(set(table.names) - {key}) if len(table) else []
        out: dict[str, np.ndarray] = {key: np.asarray(table.index, dtype=np.int64)}
        apart_of: dict[str, np.ndarray] = {}
        apart = _name_columns(fields) if named else ()
        for field in sorted({*fields, *apart}):
            (apart_of if field in apart else out)[field] = table.objects(field)
        return out, apart_of
    keys = sorted(table)
    fields = sorted({field for row in table.values() for field in row} - {key})
    columns: dict[str, np.ndarray] = {key: np.asarray(keys, dtype=np.int64)}
    names: dict[str, np.ndarray] = {}
    apart = _name_columns(fields) if named else ()
    for field in sorted({*fields, *apart}):
        values = np.empty(len(keys), dtype=object)
        values[:] = [table[k].get(field) for k in keys]
        (names if field in apart else columns)[field] = values
    return columns, names


def _arrays_of(answer: Any) -> Any:
    if isinstance(answer, Associations):
        return {name: np.asarray(values) for name, values in answer.items()}
    if isinstance(answer, int):
        return {"count": np.asarray([answer], dtype="int64")}
    return answer


def array_differences(
    reference: Mapping[str, Mapping[str, Any]],
    candidate: Mapping[str, Mapping[str, Any]],
    *,
    eaf_tolerance: float = 0.0,
    eaf_logit_tolerance: float = 0.0,
) -> list[str]:
    """Where two `projected_arrays` disagree, as ``section/question/array``; none if equal.

    Every array is compared as the decoded numbers it holds: exactly, except `eaf`, which
    may differ by `eaf_tolerance` (ADR 0109 §5: the sum of both releases' steps), a finite,
    non-negative number, or the comparison is refused. With `eaf_logit_tolerance` instead
    (ADR 0109 §5 / D2: two releases agree on `eaf` within ``r_a/254 + r_b/254`` **in logit**),
    `eaf` agrees where ``|logit(a) - logit(b)| <= eaf_logit_tolerance``, computed in float64,
    for a pair strictly inside (0, 1); it is as finite and non-negative. Zero turns a
    tolerance off; two non-zero tolerances conflict and are refused. Under it 0 and 1
    (infinite logit) agree only with the same value, and a value outside [0, 1] never agrees,
    not even with itself: nothing is clipped, and a float wider than float64 or a dtype that
    is not floating differs.
    NaN at the same place is equal, and so is the same infinity, anywhere; an infinity is
    never within a tolerance of a finite value. A Rho answer is compared bitwise (§8b): a
    signed zero differs from its opposite. A variant table is compared column by column, and
    its names apart from its numbers: a name that differs is reported as
    ``names/<section>/<question>/<column>`` and fails no number, so the proof can hold the
    name differences against the variants splice listed (§7). A refusal
    is compared by type and message. The sections and questions of the two must be the same.

    **Not compared:** the columns counted from the Clumps, `RECLUMPED_COLUMNS`
    (``n_loci_5e8``, ``n_unclumped_5e8``). ADR 0109 §8b: Clumps are re-clumped, not compared
    with SOURCE's, and validation judges them. The hit counts (``n_hits_*``) are compared."""
    tolerance = float(eaf_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            f"eaf_tolerance {eaf_tolerance!r} is not a finite, non-negative number: no "
            "comparison is made within it"
        )
    logit_tolerance = float(eaf_logit_tolerance)
    if not math.isfinite(logit_tolerance) or logit_tolerance < 0:
        raise ValueError(
            f"eaf_logit_tolerance {eaf_logit_tolerance!r} is not a finite, non-negative "
            "number: no comparison is made within it"
        )
    if tolerance and logit_tolerance:
        raise ValueError(
            f"eaf_tolerance {eaf_tolerance!r} and eaf_logit_tolerance "
            f"{eaf_logit_tolerance!r} are both non-zero: eaf is compared one way, not both"
        )
    out: list[str] = []
    for section in sorted(set(reference) | set(candidate)):
        ours, theirs = reference.get(section, {}), candidate.get(section, {})
        for name in sorted(set(ours) | set(theirs)):
            if name not in ours or name not in theirs:
                out.append(f"{section}/{name}")
                continue
            out += [
                f"{section}/{name}/{field}"
                for field in _array_fields_differing(
                    ours[name],
                    theirs[name],
                    tolerance,
                    logit_tolerance,
                    bitwise=section == "rho",
                )
            ]
    return out


def _array_fields_differing(
    ours: Any, theirs: Any, eaf_tolerance: float, eaf_logit_tolerance: float, *, bitwise: bool
) -> list[str]:
    if isinstance(ours, Exception) or isinstance(theirs, Exception):
        same = (
            isinstance(ours, Exception)
            and isinstance(theirs, Exception)
            and (type(ours), str(ours)) == (type(theirs), str(theirs))
        )
        return [] if same else ["error"]
    if not (_is_arrays(ours) and _is_arrays(theirs)):
        return [] if repr(ours) == repr(theirs) else ["rows"]
    out = []
    for field in sorted(set(ours) | set(theirs)):
        if field in RECLUMPED_COLUMNS:
            continue
        if field not in ours or field not in theirs:
            out.append(field)
            continue
        a, b = np.asarray(ours[field]), np.asarray(theirs[field])
        if bitwise:
            agree = _bits_agree(a, b)
        elif field == "eaf" and eaf_logit_tolerance:
            agree = _logit_agree(a, b, eaf_logit_tolerance)
        else:
            agree = _arrays_agree(a, b, eaf_tolerance if field == "eaf" else 0.0)
        if a.shape != b.shape or not agree:
            out.append(field)
    return out


#: Rows of two arrays `array_differences` compares at a time: each block's masks and float64
#: pairs stay in cache, and nothing a whole array long is allocated.
COMPARED_ROWS = 1 << 16


def _bits_agree(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether `a` and `b` hold the same bytes, as a Rho answer must (ADR 0109 §8b)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        width = f"u{a.dtype.itemsize}"
        bits_a = np.ascontiguousarray(a).view(width)
        return bool(np.array_equal(bits_a, np.ascontiguousarray(b).view(width)))
    return bool(np.array_equal(a, b))


def _finite_pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The finite values of two float arrays, or None where they already disagree.

    The one owner of the special-value rules: shapes equal; NaN at the same places; the same
    infinity at the same places. An infinity is never matched with a finite value."""
    if a.shape != b.shape:
        return None
    nan = np.isnan(a)
    if not np.array_equal(nan, np.isnan(b)):
        return None
    infinite = np.isinf(a)
    if not np.array_equal(infinite, np.isinf(b)) or not np.array_equal(a[infinite], b[infinite]):
        return None
    finite = ~(nan | infinite)
    return a[finite], b[finite]


def _float_blocks(
    a: np.ndarray, b: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray, bool]]:
    """Two float arrays of one shape, flattened, `COMPARED_ROWS` at a time, each block with
    whether its two halves hold the same bytes: one dtype, every value's bits alike."""
    fa, fb = a.reshape(-1), b.reshape(-1)
    width = a.itemsize if a.dtype == b.dtype and a.itemsize in (2, 4, 8) else 0
    for lo in range(0, fa.size, COMPARED_ROWS):
        x, y = fa[lo : lo + COMPARED_ROWS], fb[lo : lo + COMPARED_ROWS]
        same = bool(width) and np.array_equal(x.view(f"u{width}"), y.view(f"u{width}"))
        yield x, y, same


def _logit_agree(a: np.ndarray, b: np.ndarray, tolerance: float) -> bool:
    """Whether frequencies `a` and `b` agree within `tolerance` in logit (ADR 0109 §5 / D2).

    The special-value rules are `_finite_pairs`'; 0 and 1 agree only with the same value; a
    finite value outside [0, 1] agrees with nothing, tested in the array's own dtype before
    any widening, so a value just above 1 cannot round onto it. A float wider than float64
    is never compared (it differs), and neither is a dtype that is not floating.

    Compared a block at a time (`_float_blocks`): a block whose bytes are alike agrees but
    for a finite value outside [0, 1]; in any other, a pair of equal values is 0 apart in
    logit, so only the pairs that differ are taken to logit."""
    if a.dtype.kind != "f" or b.dtype.kind != "f" or max(a.itemsize, b.itemsize) > 8:
        return False
    if a.shape != b.shape:
        return False
    for x, y, same in _float_blocks(a, b):
        if same:
            if np.any(((x < 0) | (x > 1)) & np.isfinite(x)):
                return False
            continue
        pairs = _finite_pairs(x, y)
        if pairs is None:
            return False
        u, v = pairs
        if np.any((u < 0) | (u > 1) | (v < 0) | (v > 1)):
            return False
        u, v = u.astype("float64"), v.astype("float64")
        inside = (u > 0) & (u < 1) & (v > 0) & (v < 1)
        if not np.array_equal(u[~inside], v[~inside]):
            return False
        apart = inside & (u != v)
        gap = np.abs(codec.logit(u[apart]) - codec.logit(v[apart]))
        if not np.all(gap <= tolerance):
            return False
    return True


def _arrays_agree(a: np.ndarray, b: np.ndarray, tolerance: float) -> bool:
    """Whether `a` and `b` agree (`array_differences`): compared a block of `COMPARED_ROWS`
    at a time, in numpy, so nothing a whole array long is made."""
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        for x, y, same in _float_blocks(a, b):
            if same:
                continue
            pairs = _finite_pairs(x, y)
            if pairs is None:
                return False
            if not np.all(np.abs(pairs[0].astype("float64") - pairs[1]) <= tolerance):
                return False
        return True
    if a.dtype.kind == "O" or b.dtype.kind == "O":
        texts = _texts_agree(a, b)
        if texts is not None:
            return texts
        return all(_values_equal(x, y) for x, y in zip(a.ravel(), b.ravel(), strict=True))
    fa, fb = a.reshape(-1), b.reshape(-1)
    return all(
        np.array_equal(fa[lo : lo + COMPARED_ROWS], fb[lo : lo + COMPARED_ROWS])
        for lo in range(0, fa.size, COMPARED_ROWS)
    )


#: The types `_texts_agree` compares as whole arrays.
_TEXT_TYPES = frozenset({str, type(None)})

#: The distinct objects `_TextObjects` checks one by one before it checks every element.
_DISTINCT_TEXTS = 64

#: The distinct objects `_TextObjects.codes` codes a pass each over the pointers asked, rather
#: than by a search: an answer's labels are two to five.
_CODED_BY_PASSES = 8


def _object_pointers(values: np.ndarray) -> np.ndarray:
    """The address of each element of a C-contiguous 1-D object array, as an integer: a view
    of the array's own buffer, valid while `values` is alive. Two equal addresses are one
    object."""
    if values.size == 0:
        return np.empty(0, dtype=np.uintp)
    buffer = (ctypes.c_char * values.nbytes).from_address(values.ctypes.data)
    return np.frombuffer(buffer, dtype=np.uintp)


class _TextObjects:
    """Whether blocks of an object array hold `str` and None alone, and a code for each
    element's value. An answer's labels are a few objects repeated (`STATUS_LABELS`), so each
    distinct object is checked once, by its address, and given the code of its value in
    `codes` (shared by the two arrays compared: equal values, one code). An array of more
    distinct objects than `_DISTINCT_TEXTS` -- a variant table's names -- has every
    element's type checked, and gives no codes."""

    def __init__(self, codes: dict[Any, int]) -> None:
        self._known = np.empty(0, dtype=np.uintp)
        self._codes = np.empty(0, dtype=np.int64)
        self._of = codes
        self._every = False

    def hold_text(self, values: np.ndarray, pointers: np.ndarray, lo: int, hi: int) -> bool:
        if self._every:
            return set(map(type, values[lo:hi].tolist())) <= _TEXT_TYPES
        block = pointers[lo:hi]
        unseen = np.ones(len(block), dtype=bool)
        for known in self._known.tolist():  # at most `_DISTINCT_TEXTS`, a pass each
            unseen &= block != known
        unknown = np.flatnonzero(unseen)
        if not len(unknown):
            return True
        found, first = np.unique(block[unknown], return_index=True)
        if len(found) + len(self._known) > _DISTINCT_TEXTS:
            self._every = True
            return self.hold_text(values, pointers, lo, hi)
        objects = values[lo + unknown[first]].tolist()
        if not set(map(type, objects)) <= _TEXT_TYPES:
            return False
        codes = np.asarray([self._of.setdefault(o, len(self._of)) for o in objects], np.int64)
        merged = np.concatenate([self._known, found])
        order = np.argsort(merged, kind="stable")
        self._known, self._codes = merged[order], np.concatenate([self._codes, codes])[order]
        return True

    def codes(self, pointers: np.ndarray) -> np.ndarray | None:
        """The code of each of `pointers`' values (each checked by `hold_text`), or None
        where this array's elements are checked one by one."""
        if self._every:
            return None
        if len(self._known) > _CODED_BY_PASSES:
            return self._codes[np.searchsorted(self._known, pointers)]
        out = np.empty(len(pointers), dtype=np.int64)
        for known, code in zip(self._known.tolist(), self._codes.tolist(), strict=True):
            out[pointers == known] = code
        return out


def _texts_agree(a: np.ndarray, b: np.ndarray) -> bool | None:
    """`_values_equal` of every pair, for two object arrays of `str` and None alone -- a
    variant table's names, an answer's labels -- in numpy, a block of `COMPARED_ROWS` at a
    time, rather than a Python call a pair (215 s of a splice proof's walk,
    opengwas/opengwasdb#599). None where either holds anything else -- `np.str_`, bytes, a
    number, NaN -- which `_values_equal` compares pair by pair. The rule is the same: of two
    such values, equal ones are of one type (None is equal to None alone), and neither is
    NaN. A pair of one object is equal; any other pair is compared by its values' codes
    (`_TextObjects`), or as values."""
    if a.dtype.kind != "O" or b.dtype.kind != "O" or a.shape != b.shape:
        return None
    fa, fb = np.ascontiguousarray(a).reshape(-1), np.ascontiguousarray(b).reshape(-1)
    pa, pb = _object_pointers(fa), _object_pointers(fb)
    codes: dict[Any, int] = {}
    texts_a, texts_b = _TextObjects(codes), _TextObjects(codes)
    for lo in range(0, fa.size, COMPARED_ROWS):
        hi = lo + COMPARED_ROWS
        if not (texts_a.hold_text(fa, pa, lo, hi) and texts_b.hold_text(fb, pb, lo, hi)):
            return None
        block_a, block_b = pa[lo:hi], pb[lo:hi]
        if np.array_equal(block_a, block_b):
            continue
        code_a, code_b = texts_a.codes(block_a), texts_b.codes(block_b)
        if code_a is None or code_b is None:
            apart = lo + np.flatnonzero(block_a != block_b)
            agree = bool(np.all(fa[apart] == fb[apart]))
        else:
            agree = bool(np.array_equal(code_a, code_b))
        if not agree:
            # A pair of texts that differ: `_values_equal` finds it too, whatever follows.
            return False
    return True


def _values_equal(a: Any, b: Any) -> bool:
    """One value of an object column against another: NaN at the same place is equal."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(type(a) is type(b) and a == b)


#: How many of each answer's first rows `readable_answer` spells out.
READABLE_ROWS = 2


def readable_value(value: Any) -> Any:
    """`value` as JSON can hold it exactly: a float as itself, NaN as ``"NaN"`` and an
    infinity as ``"Infinity"`` or ``"-Infinity"`` (JSON has neither), a numpy scalar as
    the Python value it holds."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value in (float("inf"), float("-inf")):
            return "Infinity" if value > 0 else "-Infinity"
    return value


def _readable_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {name: readable_value(v) for name, v in sorted(row.items())}


def readable_answer(
    answer: Any, rows: int = READABLE_ROWS, *, key: str = "variant_index"
) -> dict[str, Any]:
    """How many rows `answer` holds and its first `rows`, spelt out: an association
    answer's arrays row by row, or a table's rows (a variant-only read's, keyed by
    `variant_index`; `analyses_table()`'s, by `analysis_index`) with their `key`.

    An association answer also spells out, under ``by_status``, the first row of each
    `association_status` it holds -- observed, imputed, missing -- with its place in the
    answer (``at``), so each status is read in every answer that holds it, not only where
    it falls among the first rows."""
    if isinstance(answer, Associations):
        names = sorted(answer)
        n = len(answer["z"])

        def row(i: int) -> dict[str, Any]:
            return _readable_row({name: answer[name][i] for name in names})

        statuses = answer["association_status"]
        firsts = {str(s): int(np.flatnonzero(statuses == s)[0]) for s in np.unique(statuses)}
        return {
            "rows": n,
            "head": [row(i) for i in range(min(n, rows))],
            "by_status": {status: {"at": i, **row(i)} for status, i in sorted(firsts.items())},
        }
    keys = sorted(answer)
    return {"rows": len(keys), "head": [_readable_row({key: k, **answer[k]}) for k in keys[:rows]]}


def readable_arrays(answer: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """A Rho reader's answer as a port compares it: each array's shape and its values, NaN
    spelt as `readable_value` spells it. A Rho Matrix is small by construction, so every
    value is spelt out, none only digested."""
    return {
        name: {"shape": list(values.shape), "values": _nested(values.tolist())}
        for name, values in sorted(answer.items())
    }


def _nested(values: Any) -> Any:
    if isinstance(values, list):
        return [_nested(v) for v in values]
    return readable_value(values)


def _readable_refusal(refused: Exception) -> dict[str, Any]:
    """A refusal as a port compares it: its type and its named fields (`fields`); the
    message is for people."""
    fields = getattr(refused, "fields", {})
    return {
        "error": type(refused).__name__,
        "fields": {name: readable_value(v) for name, v in sorted(fields.items())},
        "message": str(refused),
    }


def _readable(answer: Any) -> Any:
    if isinstance(answer, Exception):
        return _readable_refusal(answer)
    if isinstance(answer, int):
        return {"count": answer}
    if not isinstance(answer, Associations) and _is_arrays(answer):
        return readable_arrays(answer)
    return readable_answer(answer)


def _readable_variants(
    variants: Mapping[int, Mapping[str, Any]], alids: list[str]
) -> dict[str, Any]:
    """The Variant Table's first rows and the rows of the probed ALIDs `alids` that it holds."""
    if isinstance(variants, VariantColumns):
        wanted = set(alids)
        by_alid = {
            alid: int(variants.index[at])
            for at, alid in enumerate(_key_column(variants).tolist())
            if alid in wanted
        }
    else:
        by_alid = {_variant_key(row): key for key, row in variants.items()}
    probed = {by_alid[alid]: variants[by_alid[alid]] for alid in alids if alid in by_alid}
    first = {key: variants[key] for key in sorted(variants)[:READABLE_ROWS]}
    return {
        "rows": len(variants),
        "head": readable_answer(first)["head"],
        "probed": readable_answer(probed, len(probed))["head"],
    }


def differences(
    reference: dict[str, Any], candidate: dict[str, Any], *, rtol: float = 0.0
) -> list[str]:
    """Every place two `release_digests` disagree, by section, question and array; none if equal.

    `VALUES` -- `log10_p` and `pval` -- are compared as values, by one rule, NaN at the same
    place counting as equal (`values_agree`). By default exactly: both sides are read by
    this build, so a difference is a difference in what was stored. Answers read on
    another machine pass `rtol=CROSS_MACHINE_RTOL` (module docstring).
    """
    found: list[str] = []
    if reference["adapter"] != candidate["adapter"]:
        found.append(f"adapter: {reference['adapter']} != {candidate['adapter']}")
    for section in ("variants_table", "analyses_table"):
        found += [f"{section}/{n}" for n in _differing(reference[section], candidate[section])]
    for section in (
        "shapes", "resolved", "alid_probes", "range_probes", "misses", "variant_reads", "refusals",
        "rho",
    ):
        found += _shape_differences(section, reference[section], candidate[section])
    found += _shape_differences(
        "indexed_subsets",
        reference.get("indexed_subsets", {}),
        candidate.get("indexed_subsets", {}),
    )
    for kind in VALUES:
        found += _value_differences(kind, reference[kind], candidate[kind], rtol)
    return found


def _shape_differences(
    section: str, ours: dict[str, dict[str, str]], theirs: dict[str, dict[str, str]]
) -> list[str]:
    return [
        f"{section}/{shape}/{name}"
        for shape in sorted(set(ours) | set(theirs))
        for name in _differing(ours.get(shape, {}), theirs.get(shape, {}))
    ]


def _value_differences(
    kind: str, ours: dict[str, list[Any]], theirs: dict[str, list[Any]], rtol: float
) -> list[str]:
    return [
        f"{kind}/{shape}"
        for shape in sorted(set(ours) | set(theirs))
        if not values_agree(ours.get(shape, []), theirs.get(shape, []), rtol=rtol)
    ]


def values_agree(ours: Sequence[Any], theirs: Sequence[Any], *, rtol: float = 0.0) -> bool:
    """Whether two runs of floats agree: as many, NaN at the same places, and each other
    value equal or, with `rtol`, within `rtol` of the larger in magnitude. A value may be
    spelt as `readable_value` spells it (``"NaN"``). With `rtol` 0 the comparison is of
    the bytes (`digest_array`), so 0.0 and -0.0 differ."""
    a = np.asarray([float(v) for v in ours], dtype=np.float64)
    b = np.asarray([float(v) for v in theirs], dtype=np.float64)
    if rtol == 0.0:
        return digest_array(a) == digest_array(b)
    if a.shape != b.shape:
        return False
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.array_equal(a[~finite], b[~finite], equal_nan=True):
        return False  # an infinity against a finite value, or against the other infinity
    a, b = a[finite], b[finite]
    return bool(np.all(np.abs(a - b) <= rtol * np.maximum(np.abs(a), np.abs(b))))


def readable_differences(
    reference: dict[str, Any], candidate: dict[str, Any], *, rtol: float = 0.0
) -> list[str]:
    """Every readable answer two `release_answers` disagree on, as
    ``readable/<section>/<question>``; none if equal. Every value is compared exactly
    but a row's `VALUES` field, which is compared as `differences` compares it."""
    found = []
    for section in sorted(set(reference) | set(candidate)):
        ours, theirs = reference.get(section), candidate.get(section)
        if not (isinstance(ours, dict) and isinstance(theirs, dict)):
            if not _readable_agree(ours, theirs, rtol):
                found.append(f"readable/{section}/(whole section)")
            continue
        found += [
            f"readable/{section}/{name}"
            for name in sorted(set(ours) | set(theirs))
            if not _readable_agree(ours.get(name), theirs.get(name), rtol)
        ]
    return found


def _readable_agree(ours: Any, theirs: Any, rtol: float, key: str | None = None) -> bool:
    """Whether two readable values agree, a `VALUES` field by `values_agree`."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        return _readable_rows_agree(ours, theirs, rtol)
    if isinstance(ours, list) and isinstance(theirs, list):
        return _readable_lists_agree(ours, theirs, rtol, key)
    if key in VALUES and _is_float(ours) and _is_float(theirs):
        return values_agree([ours], [theirs], rtol=rtol)
    return bool(ours == theirs)


def _readable_lists_agree(ours: list[Any], theirs: list[Any], rtol: float, key: str | None) -> bool:
    if len(ours) != len(theirs):
        return False
    return all(_readable_agree(a, b, rtol, key) for a, b in zip(ours, theirs, strict=True))


def _readable_rows_agree(ours: dict[str, Any], theirs: dict[str, Any], rtol: float) -> bool:
    if set(ours) != set(theirs):
        return False
    return all(_readable_agree(ours[k], theirs[k], rtol, k) for k in ours)


def _is_float(value: Any) -> bool:
    """A float as `readable_value` spells one: itself, or one of JSON's missing names."""
    return isinstance(value, float) or value in ("NaN", "Infinity", "-Infinity")


def _differing(reference: Mapping[str, str], candidate: Mapping[str, str]) -> list[str]:
    names = sorted(set(reference) | set(candidate))
    return [name for name in names if reference.get(name) != candidate.get(name)]


__all__ = [
    "CROSS_MACHINE_RTOL",
    "IncompleteResultError",
    "QueryOpener",
    "RANGE_QUESTIONS",
    "RESULT_ARRAY_NAMES",
    "differences",
    "digest_array",
    "query_shapes",
    "narrowed_range_question",
    "range_questions",
    "Question",
    "SECTIONS",
    "questions",
    "readable_answer",
    "readable_differences",
    "readable_value",
    "refusal_questions",
    "release_answers",
    "Reference",
    "reference_of",
    "array_differences",
    "projected_arrays",
    "release_digests",
    "result_digests",
    "unposed_range_questions",
    "values_agree",
    "VALUES",
]
