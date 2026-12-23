"""The LD operations as the Data API applies them: matrix, clump, proxies and reflookup
(ogquery#80; ADR 0002, amended).

Each request goes through three stages, each public, so a caller can run them in different
processes, as the Data API does, or in one call, as a Local Source does:

    request = validate("clump", {"variants": [...], "scores": [...]})  # InputError: a 400
    limits = describe(store, name="hgdp1kgp-v2-EUR-k10")            # an open store, once
    resolved = resolve(request, limits)                               # Refusal: a 422
    result = answer(store, resolved)                                  # Refusal: a failed job

and `matrix`, `clump`, `proxies` and `reflookup` are the three composed. `Request`, `Limits` and
`Resolved` are frozen dataclasses of plain values: each crosses a process by pickle or by JSON
(`type(value)(**json.loads(...))`), and no stage repeats the one before it: a variant is
validated once, in `validate` (the reader still parses a key it does not hold, to refuse a
swapped one), and `resolve` needs no open store.

`validate` judges the request alone: its variants canonical, distinct CPRAs (`chr1` is `1`, and
alleles are upper-cased), a `fill` that is finite, and each operation's own fields. `resolve`
judges it against a store's `Limits`, in the Data API's order: the chromosomes it names (none held,
or a variant spelt on Y inside one of Y's pseudoautosomal regions), then the store's thresholds,
then a clump's scores, then each chromosome the store reads from a restricted sample mask. It
sets the defaults: a clump's window min(8,000 kb, far_bp) (top hits' `CLUMPS_KB`) and proxies'
min(10,000 kb, far_bp), each exact to the bp when far_bp caps it; a clump's unset `r2` each
chromosome's own t_far, and proxies' 0.8. A `kb` given past far_bp is refused, never clipped.
`answer` reads the store, a clump in one pass at any number of thresholds, and turns the reader's
own refusal of a key (`InputError`, `VariantNormalisationError`) into `Refusal` `invalid`,
chained.

An `Answer` holds its columns as numpy arrays, NaN where the store holds no pair, and its metadata
as the Data API reports it, omitting what the API omits. The API's load limits (variant counts, the
clump maximum, a variant's length) are the API's, not here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from ogquery.cpra import format_cpra
from ogquery.cpra_query import NotNormalCpra, is_rsid, parse_cpra
from ogquery.format import CpraNormalFormMismatch
from ogquery.identity import VariantNormalisationError
from ogquery.ld.format import SORTED_FORM, InputError, Refusal, RefusalReason
from ogquery.ld.query import clumping
from ogquery.ld.query import proxies as proxies_query
from ogquery.ld.query.ldstore import PROXIES_KB, LDStore
from ogquery.ld.query.requests import Limits, Window, judge_chromosomes, limits_of, window_of
from ogquery.ld.store.tables import CpraVariants
from ogquery.top_hits import CLUMPS_KB

#: The four operations, and the fields each takes.
FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "matrix": ("variants", "fill"),
    "reflookup": ("variants",),
    "proxies": ("variants", "r2", "kb"),
    "clump": ("variants", "scores", "r2", "kb"),
}
#: Proxies' r2 when a request leaves it out (ogld's).
PROXIES_R2: Final = 0.8
#: GRCh38's pseudoautosomal regions of Y, [start, end]: their variants are held on X
#: (opengwasdb's `variants.ploidy.Y_PARS`).
Y_PARS: Final = ((10_001, 2_781_479), (56_887_903, 57_217_415))


@dataclass(frozen=True)
class Request:
    """A validated request: `variants` canonical, distinct CPRAs, `chromosomes` the ones they
    name (sorted), and the operation's fields, None where it takes none or a clump's is unset."""

    operation: str
    variants: tuple[str, ...]
    chromosomes: tuple[str, ...]
    scores: tuple[float, ...] | None = None
    r2: float | None = None
    kb: float | None = None
    fill: float | None = None

    def __post_init__(self) -> None:
        _held_as_tuples(self, "variants", "chromosomes", "scores")


@dataclass(frozen=True)
class Resolved:
    """A request judged against a store's `Limits`, with its defaults set: what `answer` reads.

    `r2` is the threshold the answer reports: a clump's unset `r2` is each chromosome's own t_far,
    listed in `r2_by_chromosome`, and reported as the one they share, or None. `kb` is the
    window's kb and `window_bp` its width; `kb_source` and `r2_source` say whether each was the
    request's (`user`) or the default."""

    operation: str
    variants: tuple[str, ...]
    chromosomes_not_held: tuple[str, ...]
    scores: tuple[float, ...] | None = None
    r2: float | None = None
    r2_source: str | None = None
    r2_by_chromosome: Mapping[str, float] | None = None
    kb: float | None = None
    kb_source: str | None = None
    window_bp: float | None = None
    fill: float | None = None

    def __post_init__(self) -> None:
        _held_as_tuples(self, "variants", "chromosomes_not_held", "scores")
        if self.r2_by_chromosome is not None:
            object.__setattr__(self, "r2_by_chromosome", dict(self.r2_by_chromosome))


@dataclass(frozen=True)
class Answer:
    """An operation's answer: its rows as columns, and its metadata as the Data API reports it.

    `matrix`: `cpra`, `chromosome`, `position`, `ref`, `alt` and `r`, the signed-r matrix in
    request order; `reflookup`: `cpra` and `present`; `proxies`: `query`, `proxy`, `r`, `r2` and
    `distance`; `clump`: `cpra`, `chromosome`, `position`, `score`, `lead` and `r`."""

    operation: str
    columns: Mapping[str, npt.NDArray[Any]]
    metadata: Mapping[str, Any]


def _held_as_tuples(value: object, *names: str) -> None:
    """Hold each sequence field as a tuple, as JSON gives one back as a list."""
    for name in names:
        held = getattr(value, name)
        if held is not None and not isinstance(held, tuple):
            object.__setattr__(value, name, tuple(held))


# -- validate ---------------------------------------------------------------------------------


def validate(operation: str, request: Mapping[str, Any]) -> Request:
    """The request alone, judged: an `InputError` naming the first thing wrong, else the
    `Request` with its variants canonical CPRAs. `request` holds the operation's fields
    (`FIELDS`), as the Data API's body does, less the store choice."""
    if operation not in FIELDS:
        raise InputError(f"an LD operation is one of {', '.join(FIELDS)}, not {operation!r}")
    unknown = sorted(set(request) - set(FIELDS[operation]))
    if unknown:
        raise InputError(
            f"{operation} takes {', '.join(FIELDS[operation])}; not {', '.join(unknown)}"
        )
    values = request.get("variants")
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise InputError("variants: a list of CPRAs")
    if not values:
        raise InputError("variants: give at least one variant")
    scores = _scores(request.get("scores")) if operation == "clump" else None
    r2 = _number(request, "r2")
    if operation == "proxies":
        if "r2" not in request:
            r2 = PROXIES_R2
        elif r2 is None:
            raise InputError(f"r2: proxies takes a number, {PROXIES_R2} when left out; not None")
    kb, fill = _number(request, "kb"), _number(request, "fill")
    if fill is not None and not math.isfinite(fill):
        raise InputError("fill must be a finite number")
    variants, chromosomes = _cpras(values)
    return Request(operation, variants, chromosomes, scores, r2, kb, fill)


def _number(request: Mapping[str, Any], name: str) -> float | None:
    value = request.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise InputError(f"{name}: a number, not {value!r}")
    return float(value)


def _scores(values: Any) -> tuple[float, ...]:
    """A clump's scores as floats, each a number: None, text and a bool are refused here, as the
    Data API refuses them. Whether there is one finite score ≥ 0 per variant is judged with the
    store's limits (`resolve`), as the Data API judges it, so a float NaN or infinity passes.

    The dtype numpy infers says whether every score is a number: an integer or a float, never
    an object (a None among them), a string or a bool. A bool among floats is coerced, so a list
    is also searched for one."""
    refused = "scores: a list of numbers, one per variant"
    if isinstance(values, str) or not isinstance(values, Sequence | np.ndarray) or not len(values):
        raise InputError(refused)
    try:
        scores = np.asarray(values)
    except (TypeError, ValueError):
        raise InputError(refused) from None
    if scores.ndim != 1 or scores.dtype.kind not in "iuf":
        raise InputError(refused)
    if not isinstance(values, np.ndarray) and any(isinstance(v, bool | np.bool_) for v in values):
        raise InputError(refused)
    return tuple(scores.astype(np.float64).tolist())


def _cpras(values: Sequence[Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Canonical, distinct CPRAs (`parse_cpra`, once each), and the chromosomes they name."""
    cleaned: list[str] = []
    chromosomes: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise InputError(f"variants: CPRAs are strings, not {value!r}")
        shown = value if len(value) <= 64 else value[:61] + "..."
        if is_rsid(value):
            raise InputError(
                f"{shown!r} is an rsID: LD Stores are keyed by CPRA; ask for its CPRAs"
            )
        try:
            parsed = parse_cpra(value)
        except NotNormalCpra as exc:
            raise InputError(
                f"{shown!r} is not a normal CPRA: the normal form is {exc.trimmed!r}"
            ) from None
        except VariantNormalisationError:
            raise InputError(
                f"{shown!r} is not a CPRA (chromosome:position:REF:ALT on GRCh38)"
            ) from None
        cleaned.append(format_cpra(parsed.chromosome, parsed.position, parsed.ref, parsed.alt))
        chromosomes.add(parsed.chromosome)
    if len(set(cleaned)) != len(cleaned):
        seen: set[str] = set()
        for cpra in cleaned:
            if cpra in seen:
                # Named as canonicalised: `chr1:5:g:a` and `1:5:G:A` are one variant.
                raise InputError(f"variants must be distinct CPRAs: {cpra} is given more than once")
            seen.add(cpra)
    return tuple(cleaned), tuple(sorted(chromosomes))


# -- describe ---------------------------------------------------------------------------------


def describe(store: LDStore, name: str | None = None) -> Limits:
    """The `Limits` an open store's requests are judged by; `name` is what a refusal calls it,
    where it was opened from by default. A store whose keys are not CPRAs signed for ALT, on a
    recorded sequence, is refused (`CpraNormalFormMismatch`): the operations take CPRAs."""
    _require_cpra(store)
    return limits_of(store._reader, name)


def _require_cpra(store: LDStore) -> None:
    form = store.cpra_normal_form
    if form == SORTED_FORM or not (
        form.alleles == "ref_alt" and form.signed_for == "alt" and form.sequence is not None
    ):
        raise CpraNormalFormMismatch(
            f"{store.release_id}: its keys take a form the LD operations do not read "
            f"({form.describe()}); they read a CPRA LD Store or Genotype Store, keyed "
            "chromosome:position:REF:ALT with r signed for ALT"
        )


# -- resolve ----------------------------------------------------------------------------------


def resolve(request: Request, limits: Limits) -> Resolved:
    """`request` judged against `limits`, with its defaults set, or the `Refusal` it is given.

    In the Data API's order: the chromosomes it names, then (clump and proxies) the store's
    thresholds, a clump's scores, and each chromosome read from a restricted sample mask."""
    named = set(request.chromosomes)
    held = set(limits.chromosomes)
    _judge_coverage(request, limits, named & held)
    not_held = tuple(sorted(named - held))
    operation = request.operation
    if operation in ("matrix", "reflookup"):
        return Resolved(operation, request.variants, not_held, fill=request.fill)
    if request.kb is None:
        kb, bp = _default_window(CLUMPS_KB if operation == "clump" else PROXIES_KB, limits.far_bp)
        window, kb_source = Window(kb, bp), "default"
    else:
        window, kb_source = Window(request.kb), "user"
    window_bp = window_of(
        limits, r2=limits.t_far if request.r2 is None else request.r2, window=window
    )
    if operation == "clump":
        _judge_scores(request)
    judge_chromosomes(limits, named, r2=request.r2, window=window)
    r2, r2_by_chromosome = request.r2, None
    if r2 is None:
        r2_by_chromosome = {chrom: float(limits.t_far_of(chrom)) for chrom in sorted(named & held)}
        shared = set(r2_by_chromosome.values()) | ({float(limits.t_far)} if not_held else set())
        r2 = shared.pop() if len(shared) == 1 else None
    return Resolved(
        operation,
        request.variants,
        not_held,
        scores=request.scores,
        r2=r2,
        r2_source=None if operation == "proxies" else ("default" if request.r2 is None else "user"),
        r2_by_chromosome=r2_by_chromosome,
        kb=window.kb,
        kb_source=kb_source,
        window_bp=window_bp,
    )


def _judge_coverage(request: Request, limits: Limits, held: set[str]) -> None:
    """Refuse a variant spelt on Y inside a PAR, and a request none of whose chromosomes the
    store holds: never an empty answer. One that names some held is answered for them."""
    if "Y" in request.chromosomes:
        for variant in request.variants:
            if variant.startswith("Y:"):
                position = int(variant.split(":", 2)[1])
                if any(start <= position <= end for start, end in Y_PARS):
                    raise Refusal(
                        RefusalReason.PAR_VARIANT_ON_Y,
                        f"{variant} lies in a pseudoautosomal region of Y, whose variants are held "
                        "on X: name it by its X position (PAR1 shares its coordinates; PAR2 is at "
                        "X 155,701,383-156,030,895)",
                    )
    if not held:
        raise Refusal(
            RefusalReason.CHROMOSOME_NOT_HELD,
            f"LD resource {limits.name} holds none of the chromosomes the request names "
            f"({', '.join(request.chromosomes)}); it holds {', '.join(limits.chromosomes)}",
        )


def _judge_scores(request: Request) -> None:
    """One finite score ≥ 0 per variant (ogld spec §9), as the Data API judges a clump's."""
    scores = request.scores or ()
    if len(scores) != len(request.variants):
        raise Refusal(
            RefusalReason.INVALID,
            f"a score is one number per variant: {len(request.variants)} variants, "
            f"{len(scores)} scores",
        )
    values = np.asarray(scores, dtype=np.float64)
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise Refusal(RefusalReason.INVALID, "a score must be finite and ≥ 0 (|z| or −log10 p)")


def _default_window(wanted_kb: float, far_bp: int) -> tuple[float, float]:
    """A default window, (kb, bp): `wanted_kb`, or the store's reach where that is less. The
    reach is far_bp to the bp, and its kb the nearest float at or below far_bp / 1,000, which is
    what the Data API reports (owner, 13 Dec 2026: a default is capped, a given kb refused)."""
    if float(wanted_kb) * 1000 <= far_bp:
        return float(wanted_kb), float(wanted_kb) * 1000
    kb = far_bp / 1000
    while kb * 1000 > far_bp:
        kb = math.nextafter(kb, 0.0)
    return kb, float(far_bp)


# -- answer -----------------------------------------------------------------------------------


def answer(store: LDStore, resolved: Resolved) -> Answer:
    """Read `resolved` from `store`. The reader's own refusal of a key (`InputError`,
    `VariantNormalisationError`, a swapped CPRA among them) is `Refusal` `invalid`, chained.
    A store that is not CPRA-keyed is refused, as `describe` refuses it."""
    _require_cpra(store)
    try:
        return _answer(store, resolved)
    except (InputError, VariantNormalisationError) as exc:
        raise Refusal(RefusalReason.INVALID, str(exc)) from exc


def _answer(store: LDStore, resolved: Resolved) -> Answer:
    variants = list(resolved.variants)
    not_held = (
        {"chromosomes_not_held": list(resolved.chromosomes_not_held)}
        if resolved.chromosomes_not_held
        else {}
    )
    operation = resolved.operation
    if operation == "matrix":
        result = store.matrix(variants, fill=resolved.fill)
        rows = result.variants
        assert isinstance(rows, CpraVariants), "a CPRA store's rows (`_require_cpra`)"
        columns = {"cpra": rows.cpra, "chromosome": rows.chrom, "position": rows.position,
                   "ref": rows.ref, "alt": rows.alt, "r": result.r}
        metadata: dict[str, Any] = {"absent": list(result.absent), "fill": result.fill,
                    "variants": len(rows.position), **not_held}
        return Answer(operation, columns, metadata)
    if operation == "reflookup":
        present = store.has(variants)
        return Answer(
            operation,
            {"cpra": np.array(variants, dtype=np.str_), "present": present},
            {"absent": [v for v, ok in zip(variants, present.tolist(), strict=True) if not ok],
             "variants": int(present.sum()), **not_held},
        )
    assert resolved.kb is not None and resolved.window_bp is not None
    reader = store._reader
    if operation == "proxies":
        assert resolved.r2 is not None
        with reader.request():
            found = proxies_query.proxies(
                reader, variants, r2=resolved.r2, kb=resolved.kb, window_bp=resolved.window_bp
            )
        return Answer(
            operation,
            {"query": found.query, "proxy": found.proxy, "r": found.r, "r2": found.r2,
             "distance": found.distance},
            {"absent": list(found.absent), "r2": float(resolved.r2), "kb": resolved.kb,
             "kb_source": resolved.kb_source, "window_bp": float(found.window_bp),
             "variants": len(variants) - len(found.absent), **not_held},
        )
    with reader.request():
        clumps = clumping.clump(
            reader,
            variants,
            np.asarray(resolved.scores, dtype=np.float64),
            r2=resolved.r2 if resolved.r2_source == "user" else None,
            kb=resolved.kb,
            window_bp=resolved.window_bp,
        )
    metadata = {
        "absent": list(clumps.absent), "r2": resolved.r2, "r2_source": resolved.r2_source,
        "kb": resolved.kb, "kb_source": resolved.kb_source, "window_bp": float(clumps.window_bp),
        "leads": int(np.count_nonzero(clumps.lead == clumps.alid)), "variants": len(clumps.alid),
        **not_held,
    }
    if resolved.r2_by_chromosome is not None:
        metadata["r2_by_chromosome"] = dict(resolved.r2_by_chromosome)
    return Answer(
        operation,
        {"cpra": clumps.alid, "chromosome": clumps.chrom, "position": clumps.position,
         "score": clumps.score, "lead": clumps.lead, "r": clumps.r},
        metadata,
    )


# -- composed ---------------------------------------------------------------------------------


def _composed(store: LDStore, operation: str, request: dict[str, Any], name: str | None) -> Answer:
    return answer(store, resolve(validate(operation, request), describe(store, name)))


def matrix(
    store: LDStore, variants: Sequence[str], *, fill: float | None = None, name: str | None = None
) -> Answer:
    """The signed-r matrix of `variants`, as the Data API answers it: `validate`, `resolve` and
    `answer` composed. `name` is what a refusal calls the store (`describe`)."""
    return _composed(store, "matrix", {"variants": variants, "fill": fill}, name)


def reflookup(store: LDStore, variants: Sequence[str], *, name: str | None = None) -> Answer:
    """Whether the store holds each of `variants`, as the Data API answers it."""
    return _composed(store, "reflookup", {"variants": variants}, name)


def proxies(
    store: LDStore,
    variants: Sequence[str],
    *,
    r2: float = PROXIES_R2,
    kb: float | None = None,
    name: str | None = None,
) -> Answer:
    """Each variant's proxies at r² ≥ `r2` within `kb` × 1,000 bp (the store's reach, at most
    10,000 kb, unset), as the Data API answers them."""
    return _composed(store, "proxies", {"variants": variants, "r2": r2, "kb": kb}, name)


def clump(
    store: LDStore,
    variants: Sequence[str],
    scores: Sequence[float] | npt.ArrayLike,
    *,
    r2: float | None = None,
    kb: float | None = None,
    name: str | None = None,
) -> Answer:
    """`variants` clumped by `scores` (|z| or −log10 p), as the Data API clumps them: at r² >
    `r2` (each chromosome's own t_far, unset) within `kb` × 1,000 bp (min(8,000 kb, far_bp),
    unset)."""
    request = {"variants": variants, "scores": scores, "r2": r2, "kb": kb}
    return _composed(store, "clump", request, name)


__all__ = [
    "FIELDS",
    "PROXIES_R2",
    "Y_PARS",
    "Answer",
    "Limits",
    "Request",
    "Resolved",
    "answer",
    "clump",
    "describe",
    "matrix",
    "proxies",
    "reflookup",
    "resolve",
    "validate",
]
