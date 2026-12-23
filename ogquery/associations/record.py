"""The association record every reader returns, and the presence rule (spec §15).

A cell is present exactly when neither its Z nor its SE carries its plane's
missing marker. Finiteness plays no part: an SE above a `float16` plane's range
is stored as `+inf` beside a finite Z, and that cell is an association like any
other (issues #337, #338). The rule is `states()`, here and nowhere else; every
reader, `validate` and `check-observed-view` classify through it (ADR 0070).

A decoded plane reads NaN exactly where it holds its marker -- a float plane's
marker is NaN, and an integer plane's codec decodes its sentinel to NaN -- so
`classify()` applies the rule to decoded values, and `states()` to markers read
straight from the stored codes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np

from ogquery.encoding.plan import (
    IMPUTED_ARRAY,
    R2_NONE,
    SCORE_ARRAY,
    decode_r2,
    effective_n_of,
    expected_mask_array,
    imputed_cells,
    mask_array_name,
)
from ogquery.error_pickling import reduce_error
from ogquery.format import carries_cpra
from ogquery.guard import IndexSpace
from ogquery.sorting import lexical_order
from ogquery.stats import AssociationStatistics, association_statistics

if TYPE_CHECKING:
    from ogquery.cpra_query import RsidAlias, VariantMiss
    from ogquery.format import CpraNormalForm


class Status(IntEnum):
    """Association Status (spec §15), as a record's int8 `status` holds it."""

    MISSING = 0
    OBSERVED = 1
    IMPUTED = 2


#: The `association_status` labels, indexed by `Status`.
STATUS_LABELS = np.array(["missing", "observed", "imputed"], dtype=object)


class NBasis(IntEnum):
    """Where a Dense or Hybrid row's `n` came from (ADR 0006): the cell's stored N, its
    Analysis's `sample_size` because the Analysis keeps no per-variant N, or its Analysis's
    `sample_size` because the Analysis keeps them but none is stored for this cell."""

    STORED = 0
    ANALYSIS_LEVEL = 1
    FALLBACK = 2


#: `NBasis` as the labels the `n_basis` column carries, indexed by code.
N_BASIS_LABELS = np.array(["stored", "analysis_level", "fallback"], dtype=object)


class State(IntEnum):
    """A cell under spec §15: one of the three Statuses, or an invalid state.

    The first three equal their `Status`, so a valid cell's state is its status.
    """

    MISSING = 0
    OBSERVED = 1
    IMPUTED = 2
    #: One of Z and SE carries its missing marker and the other does not.
    PARTIAL = 3
    #: The imputed mask holds a value other than 0 and 1; a score plane holds code 0 (a fill
    #: with no score is dropped, never stored).
    FLAG_INVALID = 4
    #: The imputed mask says imputed, and both Z and SE are missing.
    IMPUTED_MISSING = 5
    #: A float plane's marker is a NaN other than the canonical one.
    NON_CANONICAL = 6


_INVALID_STATES = (
    State.PARTIAL,
    State.FLAG_INVALID,
    State.IMPUTED_MISSING,
    State.NON_CANONICAL,
)

#: The one NaN a float plane's missing marker is written as: numpy's `np.nan`
#: in that dtype. A decoded `float16` plane is `float32` with its payload kept,
#: so `0x7e00` arrives as `0x7fc00000` and any other NaN as something else.
_CANONICAL_NAN = {2: 0x7E00, 4: 0x7FC00000, 8: 0x7FF8000000000000}
_BITS = {2: np.uint16, 4: np.uint32, 8: np.uint64}


def non_canonical(values: np.ndarray, missing: np.ndarray | None = None) -> np.ndarray:
    """Which cells hold a NaN whose bits are not the canonical marker (spec §15).

    An integer plane's marker is a sentinel, so nothing there can be
    non-canonical. `missing` is `isnan(values)` when the caller has it already.
    """
    values = np.asarray(values)
    if values.dtype.kind != "f":
        return np.zeros(values.shape, dtype=bool)
    nan = np.isnan(values) if missing is None else missing
    size = values.dtype.itemsize
    odd: np.ndarray = nan & (values.view(_BITS[size]) != _CANONICAL_NAN[size])
    return odd

#: Cells `Tally.of` counts at a time (4 MiB of int8 states).
_TALLY_WINDOW = 1 << 22


def states(
    z_missing: np.ndarray,
    se_missing: np.ndarray,
    flags: np.ndarray | None = None,
    odd_marker: np.ndarray | None = None,
    *,
    scored: bool = False,
) -> np.ndarray:
    """Each cell's `State` (int8) from its markers and its imputed flag.

    `flags` is the imputed mask as stored; None means the component holds none,
    so every present cell is observed. With `scored`, `flags` is instead a 0.4.0
    component's `r2_pred` codes: a cell is imputed when its code is not `R2_NONE`,
    and code 0 is invalid. A cell whose markers disagree is
    `PARTIAL` whatever its flag says, and one whose marker is a non-canonical NaN
    (`odd_marker`, from `non_canonical`) is `NON_CANONICAL` whatever else it is.
    """
    z_missing = np.asarray(z_missing, dtype=bool)
    se_missing = np.asarray(se_missing, dtype=bool)
    out = np.where(z_missing, np.int8(State.MISSING), np.int8(State.OBSERVED)).astype(np.int8)
    if flags is not None:
        flags = np.asarray(flags)
        one = imputed_cells(flags, scored)
        out[one & ~z_missing] = State.IMPUTED
        out[one & z_missing] = State.IMPUTED_MISSING
        out[(flags == 0) if scored else ((flags != 0) & ~one)] = State.FLAG_INVALID
    out[z_missing != se_missing] = State.PARTIAL
    if odd_marker is not None:
        out[np.asarray(odd_marker, dtype=bool)] = State.NON_CANONICAL
    return out


def present(z: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Which decoded cells are present: neither Z nor SE is missing, whatever the flag."""
    found: np.ndarray = states(np.isnan(z), np.isnan(se)) == State.OBSERVED
    return found


def classify(
    z: np.ndarray, se: np.ndarray, flags: np.ndarray | None = None, *, scored: bool = False
) -> np.ndarray:
    """Each decoded cell's `State`: a decoded plane reads NaN exactly at its marker.
    `scored` says `flags` holds `r2_pred` codes (`states`)."""
    z_missing, se_missing = np.isnan(z), np.isnan(se)
    return states(
        z_missing, se_missing, flags, _odd_markers(z, se, z_missing, se_missing), scored=scored
    )


def _odd_markers(
    z: np.ndarray, se: np.ndarray, z_missing: np.ndarray, se_missing: np.ndarray
) -> np.ndarray:
    odd: np.ndarray = non_canonical(z, z_missing) | non_canonical(se, se_missing)
    return odd


def mask_required(stated: bool | None, completion_state: object, source: str) -> bool:
    """Whether a component must carry an imputed mask, as its reader decides it.

    A caller that knows says so: a Hybrid's Ragged Overflow is observed by
    construction (ADR 0026) whatever its release is. Otherwise the component's
    own record of its completion state settles it, and a component that records
    none is refused rather than read as observed (spec §15).
    """
    if stated is not None:
        return stated
    if completion_state is None:
        raise ValueError(
            f"{source}: cannot tell whether this component is Reference-Completed, and so "
            "whether an imputed mask must say which associations are imputed; it records "
            "no completion state, so the caller must say (requires_mask)"
        )
    return str(completion_state) == "reference_completed"


def require_mask(required: bool, present: bool, source: str) -> None:
    """Refuse a Reference-Completed component that carries no imputed mask.

    Its mask is what says which associations are imputed; read without one,
    every present cell would pass for observed (spec §15).
    """
    if required and not present:
        raise ValueError(
            f"{source}: a Reference-Completed component carries no imputed mask, so "
            "which associations are imputed cannot be read (spec §15)"
        )


def scores_expected(required: bool, format_version: str | None) -> bool:
    """Whether a component stores `r2_pred` scores, not an imputed mask: a Reference-Completed
    component of a format that carries CPRAs (0.4.0 on). The format version itself is what
    it was (ruling 6); the gate is the format, the completion state and the arrays' presence."""
    return expected_mask_array(required, format_version) == SCORE_ARRAY


def resolve_mask(
    group: Any, *, required: bool, format_version: str | None, source: str, may_lack: bool = False
) -> tuple[str | None, bool]:
    """`(array, scored)`: the name of the array that says which of a component's cells are
    imputed (None where a component that need not carry one carries none), and whether it is
    0.4.0's `r2_pred` score plane. The one place the arrays a component may hold are judged,
    at opening (`open_release`, and each reader).

    - A 0.4.0 Reference-Completed component (`scores_expected`) holds `r2_pred` and not `imputed`.
    - An Observed-Only 0.4.0 component holds neither array.
    - Any other (0.3.x, or a format not known) holds no `r2_pred`, and a Reference-Completed
      one holds `imputed` (`require_mask`).
    Each refusal names the array, never reading one for the other. `may_lack`: a Top-Hit tier of
    an older index holds no mask and is read from the plane it indexes, so a scored component's
    tier may hold none, but it may not hold the wrong one.
    """
    name = mask_array_name(group, source)
    scored = scores_expected(required, format_version)
    if not scored and format_version is not None and carries_cpra(format_version):
        if name is not None:
            raise ValueError(
                f"{source}: an Observed-Only 0.4.0 component holds neither an "
                f"{IMPUTED_ARRAY!r} nor an {SCORE_ARRAY!r} array, but this one carries {name!r}"
            )
        return None, False
    if scored:
        if name == IMPUTED_ARRAY:
            raise ValueError(
                f"{source}: a 0.4.0 Reference-Completed component carries an {IMPUTED_ARRAY!r} "
                f"mask; 0.4.0 stores {SCORE_ARRAY!r} in its place, so it is refused"
            )
        if name is None and may_lack:
            return None, True
        if name is None:
            raise ValueError(
                f"{source}: a 0.4.0 Reference-Completed component carries no {SCORE_ARRAY!r} "
                "score plane, so which associations are imputed cannot be read (spec §15)"
            )
        return name, True
    if name == SCORE_ARRAY:
        raise ValueError(
            f"{source}: carries an {SCORE_ARRAY!r} score plane but is not a 0.4.0 "
            "Reference-Completed component, so its scores would be read as nothing"
        )
    require_mask(required, name is not None, source)
    return name, False


@dataclass(frozen=True)
class Tally:
    """How many cells fall in each `State`, and the overlaps §15's rules name.

    `states()` gives one state per cell, so a partial cell flagged imputed is
    counted as `PARTIAL`; the four overlap counts keep what that hides, because
    `validate` reports each one by its own message.
    """

    by_state: tuple[int, ...] = (0,) * len(State)
    #: Z carries its marker and SE does not.
    z_only_missing: int = 0
    #: SE carries its marker and Z does not.
    se_only_missing: int = 0
    #: Flagged imputed where Z is missing.
    imputed_z_missing: int = 0
    #: Flagged imputed where SE is missing.
    imputed_se_missing: int = 0
    #: Flags other than 0 and 1, whatever the cell's markers; on a scored component (`r2_pred`
    #: codes, whose every value but 0 is a score) the cells holding code 0, which §15 forbids.
    flags_not_binary: int = 0

    @classmethod
    def of_decoded(
        cls, z: np.ndarray, se: np.ndarray, flags: np.ndarray | None = None, *, scored: bool = False
    ) -> Tally:
        """The counts over decoded cells, their markers' payloads included."""
        z_missing, se_missing = np.isnan(z), np.isnan(se)
        return cls.of(
            z_missing, se_missing, flags, _odd_markers(z, se, z_missing, se_missing), scored=scored
        )

    @classmethod
    def of(
        cls,
        z_missing: np.ndarray,
        se_missing: np.ndarray,
        flags: np.ndarray | None = None,
        odd_marker: np.ndarray | None = None,
        *,
        scored: bool = False,
    ) -> Tally:
        """The counts over every cell, taken a window at a time. With `scored`, `flags` holds
        `r2_pred` codes, and `flags_not_binary` counts the code-0 cells (`states`).

        A window bounds the working set -- the per-cell states and the counting
        copy -- whatever the length: `validate` tallies a whole Ragged sequence
        at once, 127 million rows on OGS-00027.
        """
        z_missing = np.asarray(z_missing, dtype=bool).ravel()
        se_missing = np.asarray(se_missing, dtype=bool).ravel()
        raw = None if flags is None else np.asarray(flags).ravel()
        odd = None if odd_marker is None else np.asarray(odd_marker, dtype=bool).ravel()
        total = cls()
        for lo in range(0, len(z_missing), _TALLY_WINDOW):
            hi = lo + _TALLY_WINDOW
            total = total + cls._of_window(
                z_missing[lo:hi],
                se_missing[lo:hi],
                None if raw is None else raw[lo:hi],
                None if odd is None else odd[lo:hi],
                scored,
            )
        return total

    @classmethod
    def _of_window(
        cls,
        z_missing: np.ndarray,
        se_missing: np.ndarray,
        flags: np.ndarray | None,
        odd_marker: np.ndarray | None,
        scored: bool,
    ) -> Tally:
        counts = np.bincount(
            states(z_missing, se_missing, flags, odd_marker, scored=scored), minlength=len(State)
        )
        imputed: np.ndarray | None = None
        not_binary = 0
        if flags is not None:
            imputed = imputed_cells(flags, scored)
            not_binary = int(
                np.count_nonzero(flags == 0 if scored else ~imputed & (flags != 0))
            )
        return cls(
            by_state=tuple(int(c) for c in counts),
            z_only_missing=int(np.count_nonzero(z_missing & ~se_missing)),
            se_only_missing=int(np.count_nonzero(se_missing & ~z_missing)),
            imputed_z_missing=0 if imputed is None else int(np.count_nonzero(imputed & z_missing)),
            imputed_se_missing=(
                0 if imputed is None else int(np.count_nonzero(imputed & se_missing))
            ),
            flags_not_binary=not_binary,
        )

    def __add__(self, other: Tally) -> Tally:
        return Tally(
            by_state=tuple(a + b for a, b in zip(self.by_state, other.by_state, strict=True)),
            z_only_missing=self.z_only_missing + other.z_only_missing,
            se_only_missing=self.se_only_missing + other.se_only_missing,
            imputed_z_missing=self.imputed_z_missing + other.imputed_z_missing,
            imputed_se_missing=self.imputed_se_missing + other.imputed_se_missing,
            flags_not_binary=self.flags_not_binary + other.flags_not_binary,
        )

    def count(self, state: State) -> int:
        return self.by_state[state]

    @property
    def invalid(self) -> int:
        """Cells in a state spec §15 forbids."""
        return sum(self.by_state[s] for s in _INVALID_STATES)


class MissingSampleSize(ValueError):
    """An imputed row's Analysis records no positive reference N (its
    `completion_reference_n`, or, in a release without that column, its `sample_size` where
    both reference-N rules give it: `AnalysesIndex.reference_ns`), or one whose `effective_n`
    at the row's score is past a float64, so its `effective_n` cannot be stated. Completion
    refuses such an Analysis, so a Store holding one is damaged; the read stops rather than
    return NaN or infinity where a number was owed, or a reference N the completion did not
    apply (opengwasdb#556, #579).

    `analysis_ids` is every such Analysis, in the release's Analysis order (ascending
    `analysis_index`), complete (the message abbreviates; this does not);
    `fields` is what a reader of the contract compares."""

    def __init__(self, message: str, analysis_ids: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.analysis_ids = tuple(analysis_ids)

    @property
    def fields(self) -> dict[str, object]:
        return {"analysis_ids": list(self.analysis_ids)}


class InvalidAssociations(ValueError):
    """A read met cells spec §15 forbids. Admission refuses them at build time
    (#357), so a Store holding one is damaged; the read stops rather than drop
    or relabel them.
    """

    def __init__(
        self, source: str, variant_index: np.ndarray, analysis_index: np.ndarray, state: np.ndarray
    ) -> None:
        state = np.asarray(state)
        bad = np.flatnonzero(np.isin(state, _INVALID_STATES))
        counts = ", ".join(
            f"{s.name.lower()} {n:,}"
            for s in _INVALID_STATES
            if (n := int(np.count_nonzero(state[bad] == s)))
        )
        first = ", ".join(
            f"(variant {int(variant_index[i])}, analysis {int(analysis_index[i])}: "
            f"{State(int(state[i])).name.lower()})"
            for i in bad[:5]
        )
        self.count = len(bad)
        super().__init__(
            f"{source}: {len(bad):,} association cell(s) violate spec §15 ({counts}); "
            f"first: {first}"
        )


#: The keys a record derives from its z and SE rather than reading (ADR 0104).

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuilt from its args and attributes, not its __init__'s (`ogquery.error_pickling`).
        return reduce_error(self)
_DERIVED = ("beta", "pval")


def statistics_of(result: Mapping[str, np.ndarray]) -> AssociationStatistics:
    """A query result's `beta`, `pval` and `log10_p` (ADR 0104).

    A record's own, derived once and kept; for a plain mapping of z and SE --
    a caller's hand-built result -- the same function's, computed here.
    """
    if isinstance(result, Associations):
        return result.statistics
    return association_statistics(result["z"], result["se"])


def _index_column(values: Any, length: int) -> np.ndarray:
    if np.ndim(values) == 0:
        return np.full(length, values, dtype=np.int32)
    return np.asarray(values, dtype=np.int32)


@dataclass(frozen=True, eq=False)
class Associations(Mapping[str, np.ndarray]):
    """Decoded associations as parallel arrays, one row each.

    Read as a mapping it is the query result contract (ADR 0020, ADR 0070):
    ``variant_index``, ``analysis_index``, ``z``, ``se``, ``beta``, ``pval``,
    ``eaf``, ``n`` when the component carries the plane, and
    ``association_status`` as labels. ``beta`` and ``pval`` are float64, derived
    from ``z`` and ``se`` by `association_statistics` when first read (ADR 0104).

    Every row is valid under spec §15: a constructor that is handed an invalid
    cell raises `InvalidAssociations`. `z` and `se` are NaN exactly where
    `status` is `MISSING`; `±inf` is a value. `eaf` is NaN where there is no
    frequency, and the panel's on an imputed cell of a release carrying one.
    """

    variant_index: np.ndarray
    analysis_index: np.ndarray
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    status: np.ndarray
    n: np.ndarray | None = None
    #: What the two index columns are scoped to (`ogquery.guard`): the Store, release and
    #: axis their numbers belong to. Not keys of the mapping view: no digest sees them. The
    #: query facade stamps every answer; None on a record built by hand, which `resolve`
    #: refuses.
    variant_space: IndexSpace | None = None
    analysis_space: IndexSpace | None = None
    #: The release's `CpraNormalForm`, so a tool joining two answers can call
    #: `require_joinable` (spec §19, §21.2); the query facade stamps it, None on a record
    #: built by hand. Not a key of the mapping view.
    cpra_normal_form: CpraNormalForm | None = None
    #: The diagnostics of the identifiers asked that gave no row and are never bare (spec
    #: §4.0, `VariantMiss`), in the order asked; empty when there are none. Not a key of
    #: the mapping view.
    misses: tuple[VariantMiss, ...] = ()
    #: The merged rsids asked that were answered by their current rsid (spec §4.0,
    #: `RsidAlias`), in the order asked; empty when there are none. Not a key of the mapping view.
    aliases: tuple[RsidAlias, ...] = ()
    #: A scored component's `r2_pred` codes as stored, one per row (`R2_NONE`, 255, on an
    #: observed or missing row); None on a component that carries no score plane (0.3.x, or
    #: observed by construction). The `r2_pred` column decodes it. Not a key of the mapping view.
    r2_code: np.ndarray | None = None
    #: Each Analysis's **reference N**, indexed by `analysis_index`: the N its imputed rows'
    #: `effective_n` is scaled from (`AnalysesIndex.reference_ns`: its recorded
    #: `completion_reference_n`, or its `sample_size` only where that is the reference N; NaN
    #: where there is no evidence of one). The name is older than the distinction and is kept,
    #: as opengwasdb reads it; it is never the observed `n`'s fallback, which `with_n` is given
    #: apart. Set by `with_sample_sizes`. Not a key of the mapping view.
    sample_sizes: np.ndarray | None = None
    #: Whether a `limit` left out rows the answer would otherwise hold: `top_hits` sets it (#59),
    #: and a read with no limit is never truncated. Not a key of the mapping view.
    truncated: bool = False
    #: Each row's `NBasis` code, beside the `n` a Dense or Hybrid release's answer carries
    #: (`with_n`, ADR 0006); None on every other record, a Ragged one's included. Read as the
    #: `n_basis` key, in labels.
    n_basis: np.ndarray | None = None

    def __post_init__(self) -> None:
        fields = {
            "variant_index": np.int32,
            "analysis_index": np.int32,
            "z": np.float32,
            "se": np.float32,
            "eaf": np.float32,
            "status": np.int8,
        }
        for name, dtype in fields.items():
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=dtype))
        if self.n is not None:
            object.__setattr__(self, "n", np.asarray(self.n, dtype=np.float64))
        if self.r2_code is not None:
            object.__setattr__(self, "r2_code", np.asarray(self.r2_code, dtype=np.uint8))
        if self.n_basis is not None:
            if self.n is None:
                raise ValueError("an n_basis column needs the n it describes")
            object.__setattr__(self, "n_basis", np.asarray(self.n_basis, dtype=np.int8))
        lengths = {len(getattr(self, k)) for k in self._column_names()}
        if len(lengths) > 1:
            raise ValueError(f"association columns differ in length: {sorted(lengths)}")

    # ── construction ────────────────────────────────────────────────────────

    @classmethod
    def empty(cls, *, with_n: bool = False) -> Associations:
        none = np.empty(0)
        return cls(none, none, none, none, none, none, none if with_n else None)

    @classmethod
    def from_decoded(
        cls,
        variant_index: Any,
        analysis_index: Any,
        z: np.ndarray,
        se: np.ndarray,
        eaf: np.ndarray | None = None,
        imputed: np.ndarray | None = None,
        n: np.ndarray | None = None,
        *,
        source: str = "associations",
        scored: bool = False,
    ) -> Associations:
        """A record from columns already decoded, every row kept.

        Classifies each row by the presence rule and raises `InvalidAssociations`
        for any row spec §15 forbids. A scalar index is repeated down the column.
        `eaf` None means no frequency anywhere; `imputed` None, no imputed mask. With
        `scored`, `imputed` is a 0.4.0 component's `r2_pred` codes, kept as the record's
        `r2_code`.
        """
        z = np.asarray(z, dtype=np.float32)
        se = np.asarray(se, dtype=np.float32)
        vi = _index_column(variant_index, len(z))
        ai = _index_column(analysis_index, len(z))
        state = classify(z, se, imputed, scored=scored)
        if np.any(state > State.IMPUTED):
            raise InvalidAssociations(source, vi, ai, state)
        if eaf is None:
            eaf = np.full(len(z), np.nan, dtype=np.float32)
        codes = None
        if scored:
            if imputed is None:
                raise ValueError(f"{source}: a scored record needs its r2_pred codes")
            codes = np.asarray(imputed, dtype=np.uint8)
        return cls(vi, ai, z, se, eaf, state, n, r2_code=codes)

    # ── the mapping view ────────────────────────────────────────────────────

    def _column_names(self) -> tuple[str, ...]:
        n: tuple[str, ...] = ("n",) if self.n is not None else ()
        n = (*n, "n_basis") if self.n_basis is not None else n
        r2 = ("r2_code",) if self.r2_code is not None else ()
        return ("variant_index", "analysis_index", "z", "se", "eaf", *n, *r2, "status")

    def _keys(self) -> tuple[str, ...]:
        n: tuple[str, ...] = ("n",) if self.n is not None else ()
        n = (*n, "n_basis") if self.n_basis is not None else n
        score = ("r2_pred",) if self.r2_code is not None else ()
        effective = (
            ("effective_n",) if self.r2_code is not None and self.sample_sizes is not None else ()
        )
        return (
            "variant_index",
            "analysis_index",
            "z",
            "se",
            *_DERIVED,
            "eaf",
            *n,
            *score,
            *effective,
            "association_status",
        )

    @property
    def release_id(self) -> str | None:
        """The release the variant index is scoped to, or None where unstamped."""
        return None if self.variant_space is None else self.variant_space.release_id

    @cached_property
    def labels(self) -> np.ndarray:
        """`status` as the object array of labels a result carries."""
        out: np.ndarray = STATUS_LABELS[self.status]
        return out

    @cached_property
    def statistics(self) -> AssociationStatistics:
        """`beta`, `pval` and `log10_p` from `z` and `se`, derived once (ADR 0104)."""
        return association_statistics(self.z, self.se)

    @cached_property
    def r2_pred(self) -> np.ndarray:
        """The decoded score on imputed rows, NaN elsewhere (float64). Needs a scored record."""
        if self.r2_code is None:
            raise KeyError("r2_pred")
        decoded = decode_r2(self.r2_code)
        decoded[self.status != Status.IMPUTED] = np.nan
        return decoded

    @cached_property
    def effective_n(self) -> np.ndarray:
        """`reference N x r2_pred` on imputed rows, NaN elsewhere (float64). Needs each
        Analysis's reference N (`sample_sizes`, set by `with_sample_sizes`); observed rows keep
        `n` as it is."""
        if self.r2_code is None or self.sample_sizes is None:
            raise KeyError("effective_n")
        out = effective_n_of(self.sample_sizes[self.analysis_index.astype(np.int64)], self.r2_code)
        out[self.status != Status.IMPUTED] = np.nan
        return out

    def unscored_as_observed(self) -> Associations:
        """A record without a score plane, read from a component observed by construction (a
        Hybrid's Ragged Overflow), as one of a scored release: every row carries `R2_NONE`.

        Refuses a row that is imputed, which such a component cannot hold."""
        if self.r2_code is not None:
            return self
        if np.any(self.status == Status.IMPUTED):
            raise ValueError("an imputed row has no r2_pred score to carry (spec §15)")
        return replace(self, r2_code=np.full(self.count, R2_NONE, dtype=np.uint8))

    def with_sample_sizes(
        self,
        sample_sizes: np.ndarray,
        analysis_id: Callable[[int], str] | None = None,
        analysis_name: Callable[[int], str] | None = None,
    ) -> Associations:
        """The same rows with each Analysis's reference N (indexed by `analysis_index`, NaN
        where it records none positive; `AnalysesIndex.reference_ns`), so `effective_n` can be
        read. `analysis_id` describes an Analysis in a refusal's message; `analysis_name` gives
        its bare id for `MissingSampleSize.analysis_ids`, listed in the release's Analysis order
        (its index, as text, where absent).

        Refuses, by name, an imputed row whose Analysis has no positive reference N, or whose
        `effective_n` at the row's own score (`effective_n_of`) is past a float64: never
        infinity. Judged on the rows returned, so a row of an Analysis the answer does not
        return refuses nothing. A record without a score plane is returned as it is.
        """
        if self.r2_code is None:
            return self
        sizes = np.asarray(sample_sizes, dtype=np.float64)
        imputed = self.status == Status.IMPUTED
        usable = sizes[self.analysis_index[imputed].astype(np.int64)]
        with np.errstate(over="ignore"):
            stated = effective_n_of(usable, self.r2_code[imputed])
        bad = ~(usable > 0) | np.isinf(stated)
        if np.any(bad):
            which = sorted({int(a) for a in self.analysis_index[imputed][bad]})
            named = ", ".join(
                f"{a} ({analysis_id(a)})" if analysis_id is not None else str(a)
                for a in which[:5]
            )
            raise MissingSampleSize(
                f"{len(which)} Analysis(es) with imputed associations record no positive "
                "reference N (completion_reference_n where the release records that column, "
                "else sample_size), or one whose effective_n at a returned row's score is past "
                f"a float64, so their effective_n cannot be stated (analysis_index "
                f"(analysis_id): {named}); a Reference-Completed Store never completes such "
                "an Analysis",
                tuple(analysis_name(a) if analysis_name is not None else str(a) for a in which),
            )
        return replace(self, sample_sizes=sizes)

    def with_n(
        self, stored: np.ndarray, *, variant_level: np.ndarray, sample_sizes: np.ndarray
    ) -> Associations:
        """The same rows with `n` and `n_basis`, by one rule (ADR 0006): a row of a
        `variant_level` Analysis (`variant_level`, by `analysis_index`) has its `stored` N, or,
        where that is NaN, its Analysis's `sample_size` (`FALLBACK`); a row of any other
        Analysis has its Analysis's `sample_size` (`ANALYSIS_LEVEL`). The `sample_sizes`
        argument is each Analysis's recorded `sample_size` (`AnalysesIndex.sample_sizes`), not
        the reference N the record's own `sample_sizes` holds; NaN where an Analysis records
        none, and so is the `n` it gives: never a value invented.

        `stored` is per row, NaN on a row of an Analysis that is not `variant_level` (no N
        array is read for one). `effective_n` is untouched (spec §12.2). A record that already
        carries `n` is refused: a Dense or Hybrid read carries none until this is applied."""
        if self.n is not None:
            raise ValueError("this record already carries n; it is applied once, to an answer")
        stored = np.asarray(stored, dtype=np.float64)
        if len(stored) != self.count:
            raise ValueError(f"{len(stored)} stored N for {self.count} rows")
        analyses = self.analysis_index.astype(np.int64)
        flagged = np.asarray(variant_level, dtype=bool)[analyses]
        kept = flagged & ~np.isnan(stored)
        sizes = np.asarray(sample_sizes, dtype=np.float64)[analyses]
        basis = np.full(self.count, NBasis.ANALYSIS_LEVEL, dtype=np.int8)
        basis[flagged] = NBasis.FALLBACK
        basis[kept] = NBasis.STORED
        return replace(self, n=np.where(kept, stored, sizes), n_basis=basis)

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "association_status":
            return self.labels
        if key == "n_basis" and self.n_basis is not None:
            basis: np.ndarray = N_BASIS_LABELS[self.n_basis]
            return basis
        if key in ("r2_pred", "effective_n") and key in self._keys():
            score: np.ndarray = getattr(self, key)
            return score
        if key in _DERIVED:
            derived: np.ndarray = getattr(self.statistics, key)
            return derived
        if key in ("variant_index", "analysis_index", "z", "se", "eaf") or (
            key == "n" and self.n is not None
        ):
            value: np.ndarray = getattr(self, key)
            return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys())

    def __contains__(self, key: object) -> bool:
        # Mapping's default reads the value, which would derive beta and pval.
        return key in self._keys()

    def __len__(self) -> int:
        return len(self._keys())

    @property
    def count(self) -> int:
        """How many associations the record holds."""
        return len(self.z)

    # ── derived records ─────────────────────────────────────────────────────

    def take(self, index: Any) -> Associations:
        """The rows `index` selects -- a boolean mask, an order, or a slice."""
        return Associations(
            self.variant_index[index],
            self.analysis_index[index],
            self.z[index],
            self.se[index],
            self.eaf[index],
            self.status[index],
            None if self.n is None else self.n[index],
            self.variant_space,
            self.analysis_space,
            self.cpra_normal_form,
            self.misses,
            self.aliases,
            None if self.r2_code is None else self.r2_code[index],
            self.sample_sizes,
            self.truncated,
            None if self.n_basis is None else self.n_basis[index],
        )

    def where(self, keep: np.ndarray) -> Associations:
        return self.take(np.asarray(keep, dtype=bool))

    def head(self, limit: int | None) -> Associations:
        return self if limit is None else self.take(slice(0, limit))

    def observed_only(self, apply: bool = True) -> Associations:
        """Without the imputed rows (Observed-Only mode, spec §19); missing rows stay."""
        return self.where(self.status != Status.IMPUTED) if apply else self

    def present(self) -> Associations:
        """Without the missing rows."""
        return self.where(self.status != Status.MISSING)

    def remap_variants(
        self, to_shared: np.ndarray, *, variant_space: IndexSpace | None
    ) -> Associations:
        """The same rows with `variant_index` translated through `to_shared`, into the
        numbering `variant_space` names (None for an unstamped record): the rows have left the
        one they were stamped with."""
        if not self.count:
            return replace(self, variant_space=variant_space)
        vi = np.asarray(to_shared)[self.variant_index.astype(np.int64)]
        return Associations(
            vi, self.analysis_index, self.z, self.se, self.eaf, self.status, self.n,
            variant_space,
            self.analysis_space,
            self.cpra_normal_form,
            self.misses,
            self.aliases,
            self.r2_code,
            self.sample_sizes,
            self.truncated,
            self.n_basis,
        )

    def in_genomic_order(self) -> Associations:
        """Sorted by `(analysis_index, variant_index)`, ties in their current order."""
        return self.take(lexical_order(self.analysis_index, self.variant_index))

    @staticmethod
    def concat(parts: Sequence[Associations], *, with_n: bool = False) -> Associations:
        """The parts' rows in order. `with_n` says whether the result carries `n`;
        a part without it cannot join a result that does. Parts read from different
        releases cannot be joined; the result carries the release the stamped ones share."""
        if with_n and any(p.n is None for p in parts):
            raise ValueError("a record without n cannot join a result carrying n")
        # `n_basis` says where each row's `n` came from: it joins only beside `n`, and only
        # when every part says it.
        based = with_n and bool(parts) and all(p.n_basis is not None for p in parts)
        if with_n and not based and any(p.n_basis is not None for p in parts):
            raise ValueError("a record without n_basis cannot join a result carrying it")
        # Whether an answer is scored is its own property (`r2_code`, an empty array on an empty
        # answer), so a join is scored when any part is. An empty part with no score holds no row
        # that could lack one and joins either; a part with rows cannot.
        scored = any(p.r2_code is not None for p in parts)
        if scored and any(p.r2_code is None and p.count for p in parts):
            raise ValueError("a record without an r2_pred score cannot join one carrying it")
        sizes = [p.sample_sizes for p in parts if p.sample_sizes is not None]
        if any(not np.array_equal(sizes[0], other, equal_nan=True) for other in sizes[1:]):
            raise ValueError("records whose Analyses' sample_size differ cannot be joined")
        if not parts:
            return Associations.empty(with_n=with_n)
        # An empty part holds no index to mis-scope, so it joins any space.
        spaces = {(p.variant_space, p.analysis_space) for p in parts if p.count} or {
            (parts[0].variant_space, parts[0].analysis_space)
        }
        if len(spaces) > 1:
            raise ValueError(
                "records whose indices are scoped to different spaces, or to none, cannot be "
                f"joined: {sorted(map(str, spaces))}"
            )
        variant_space, analysis_space = next(iter(spaces))
        forms = {p.cpra_normal_form for p in parts if p.cpra_normal_form is not None}
        if len(forms) > 1:
            raise ValueError(
                "records of releases whose cpra_normal_form differs cannot be joined: "
                f"{sorted(form.describe() for form in forms)}"
            )
        return Associations(
            variant_index=_cat(parts, "variant_index"),
            analysis_index=_cat(parts, "analysis_index"),
            z=_cat(parts, "z"),
            se=_cat(parts, "se"),
            eaf=_cat(parts, "eaf"),
            status=_cat(parts, "status"),
            n=_cat(parts, "n") if with_n else None,
            variant_space=variant_space,
            analysis_space=analysis_space,
            cpra_normal_form=next(iter(forms), None),
            misses=tuple(chain.from_iterable(p.misses for p in parts)),
            aliases=tuple(chain.from_iterable(p.aliases for p in parts)),
            r2_code=(
                np.concatenate(
                    [np.empty(0, np.uint8) if p.r2_code is None else p.r2_code for p in parts]
                )
                if scored
                else None
            ),
            sample_sizes=sizes[0] if sizes else None,
            truncated=any(p.truncated for p in parts),
            n_basis=_cat(parts, "n_basis") if based else None,
        )


@dataclass(frozen=True, eq=False)
class Inspection:
    """Every cell of a region, decoded, with its `State`; invalid cells included.

    For the checks that count what a read would refuse -- `validate` and
    `check-observed-view`. `flags` is the imputed mask as stored, or None when
    the component holds none.
    """

    variant_index: np.ndarray
    analysis_index: np.ndarray
    state: np.ndarray
    flags: np.ndarray | None
    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    n: np.ndarray | None = None
    #: `flags` holds a 0.4.0 component's `r2_pred` codes, not the 0.3.x imputed mask.
    scored: bool = False

    @classmethod
    def of(
        cls,
        variant_index: Any,
        analysis_index: Any,
        z: np.ndarray,
        se: np.ndarray,
        eaf: np.ndarray,
        flags: np.ndarray | None,
        n: np.ndarray | None = None,
        *,
        scored: bool = False,
    ) -> Inspection:
        z = np.asarray(z, dtype=np.float32)
        return cls(
            variant_index=_index_column(variant_index, len(z)),
            analysis_index=_index_column(analysis_index, len(z)),
            state=classify(z, se, flags, scored=scored),
            flags=None if flags is None else np.asarray(flags),
            z=z,
            se=np.asarray(se, dtype=np.float32),
            eaf=np.asarray(eaf, dtype=np.float32),
            n=n,
            scored=scored,
        )

    def take(self, index: Any) -> Inspection:
        """The cells `index` selects, every column with them."""

        def pick(values: np.ndarray | None) -> np.ndarray | None:
            return None if values is None else values[index]

        return Inspection(
            variant_index=self.variant_index[index],
            analysis_index=self.analysis_index[index],
            state=self.state[index],
            flags=pick(self.flags),
            z=self.z[index],
            se=self.se[index],
            eaf=self.eaf[index],
            n=pick(self.n),
            scored=self.scored,
        )

    @staticmethod
    def concat(
        parts: Sequence[Inspection], *, with_n: bool, scored: bool = False
    ) -> Inspection:
        """The parts' cells in order; a part without a mask contributes zeros (`R2_NONE`
        when `scored`, which an empty result is, as its component is)."""
        if not parts:
            none = np.empty(0)
            return Inspection.of(
                none, none, none, none, none, None, none if with_n else None, scored=scored
            )
        if {p.scored for p in parts} != {scored}:
            raise ValueError("a mask of imputed flags cannot join a score plane's r2_pred codes")
        return Inspection(
            variant_index=_cat(parts, "variant_index"),
            analysis_index=_cat(parts, "analysis_index"),
            state=_cat(parts, "state"),
            flags=_joined_flags(parts),
            z=_cat(parts, "z"),
            se=_cat(parts, "se"),
            eaf=_cat(parts, "eaf"),
            n=_cat(parts, "n") if with_n else None,
            scored=parts[0].scored,
        )

    def tally(self) -> Tally:
        return Tally.of_decoded(self.z, self.se, self.flags, scored=self.scored)

    @property
    def present(self) -> np.ndarray:
        """Which cells are present: neither marker set, whatever the flag says."""
        mask: np.ndarray = ~(np.isnan(self.z) | np.isnan(self.se))
        return mask

    def associations(self, source: str) -> Associations:
        """Every cell as a record; raises `InvalidAssociations` if any is invalid."""
        if np.any(self.state > State.IMPUTED):
            raise InvalidAssociations(source, self.variant_index, self.analysis_index, self.state)
        return Associations(
            self.variant_index, self.analysis_index, self.z, self.se, self.eaf, self.state, self.n,
            r2_code=self.flags if self.scored else None,
        )


def _cat(parts: Sequence[Associations] | Sequence[Inspection], name: str) -> np.ndarray:
    """One column of every part, end to end."""
    joined: np.ndarray = np.concatenate([getattr(p, name) for p in parts])
    return joined


def _joined_flags(parts: Sequence[Inspection]) -> np.ndarray | None:
    """The parts' imputed masks end to end; None when no part has one. A part without a
    mask is observed throughout: zeros for flags, `R2_NONE` for scores."""
    if all(p.flags is None for p in parts):
        return None
    joined: np.ndarray = np.concatenate(
        [
            np.full(len(p.z), R2_NONE if p.scored else 0, np.uint8) if p.flags is None else p.flags
            for p in parts
        ]
    )
    return joined
