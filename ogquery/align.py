"""The alignment tool's table-level owner: a user's table of variants spelt as a Store spells
them (opengwasdb #518, ADR 0108 §7).

`align` takes arrays of chromosome, position, ``a1`` (the user's effect allele), ``a2`` and,
optionally, which allele the table declares the reference, and returns arrays of ``cpra``,
``ref``, ``alt``, ``effect_is_alt`` and ``status``, GRCh38 and exactly as a Store holds
them: every CPRA is formed by `ogquery.cpra` (`to_cpra_snvs` for the bulk of SNVs, `to_cpra`
for every other row), so the CPRA this prints is the CPRA a Store's row is keyed by.

It never guesses and never complements. A row it cannot align gets an `AlignStatus` and no
CPRA, ``ref``, ``alt`` or ``effect_is_alt`` (None, not False: a missing answer must not read
as "A1 is not ALT"). A user's table is not the caller's bug, so a malformed allele or a
contig no primary assembly holds is a status here, where `to_cpra` raises: `invalid_allele`
and `contig_not_primary`, and a missing position is `position_missing`. A primary contig
the genome itself lacks, and a sequence that answers short, are the genome's fault, not the
table's, and still raise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from ogquery.cpra import (
    DECLARED_REF_CODES,
    CpraStatus,
    ReferenceSequence,
    SnvGenome,
    to_cpra,
    to_cpra_snvs,
)
from ogquery.identity import (
    VALID_BASES,
    VariantNormalisationError,
    is_primary_contig,
    normalise_allele,
    normalise_chromosome,
)


class AlignStatus(StrEnum):
    """Whether `align` aligned a row, and if not, why. `CpraStatus`' five, and three of a
    table's own."""

    OK = CpraStatus.OK.value
    REF_MISMATCH = CpraStatus.REF_MISMATCH.value
    ALLELE_NOT_REFERENCE = CpraStatus.ALLELE_NOT_REFERENCE.value
    INDEL_UNRESOLVED = CpraStatus.INDEL_UNRESOLVED.value
    OFF_SEQUENCE = CpraStatus.OFF_SEQUENCE.value
    #: The contig is not a primary one the genome holds (an alt, a random contig, a label no
    #: ALID spells, a missing chromosome): the Admission reason of the same name.
    CONTIG_NOT_PRIMARY = "contig_not_primary"
    #: An allele is empty or not A/C/G/T, the two alleles are alike (ignoring case), or the
    #: declared reference is neither of them.
    INVALID_ALLELE = "invalid_allele"
    #: The row's position is missing (NaN, masked or None): nothing about it can be judged.
    POSITION_MISSING = "position_missing"


class AlignGenome(ReferenceSequence, SnvGenome, Protocol):
    """What `align` reads: `ogquery.genome.ByteGenome`."""


@dataclass(frozen=True, slots=True)
class Alignment:
    """`align`'s answer: row ``i`` is the table's ``i``-th row, aligned.

    ``status`` holds each row's `AlignStatus`. Where it is OK, ``cpra`` is
    ``chrom:pos:REF:ALT``, ``ref`` and ``alt`` are its alleles and ``effect_is_alt`` says
    whether the row's ``a1`` is ALT (so its statistics are signed for ALT as they stand);
    elsewhere all four are None."""

    cpra: npt.NDArray[np.object_]
    ref: npt.NDArray[np.object_]
    alt: npt.NDArray[np.object_]
    effect_is_alt: npt.NDArray[np.object_]
    status: npt.NDArray[np.object_]

    def __len__(self) -> int:
        return len(self.status)

    def counts(self) -> dict[str, int]:
        """How many rows hold each status, every `AlignStatus` named (0 where none)."""
        held = self.status.tolist()
        return {status.value: held.count(status) for status in AlignStatus}


#: ``declared_ref``'s per-row values: which of ``a1`` and ``a2`` the table declares the
#: reference, or None. (`align` takes the declaration as the allele itself.)
Declared = Literal["a1", "a2"] | None


def align(
    genome: AlignGenome,
    chrom: Sequence[str] | npt.NDArray[np.object_],
    pos: npt.ArrayLike | Sequence[int | None],
    a1: Sequence[str] | npt.NDArray[np.object_],
    a2: Sequence[str] | npt.NDArray[np.object_],
    ref: Sequence[str | None] | npt.NDArray[np.object_] | None = None,
) -> Alignment:
    """Align a table of variants to ``genome`` (GRCh38): one `Alignment` row per input row.

    ``chrom`` holds each row's chromosome as spelt (``chr1``, ``1``, ``23``, ``MT``),
    ``pos`` its 1-based position (integers; or whole-number floats, a masked array or ints and None,
    where a missing one is `POSITION_MISSING`; anything else is a `TypeError`: a column of the wrong
    type is the caller's bug), ``a1`` its effect allele and ``a2`` its other allele.
    ``ref`` is the table's own REF column, or None where it has none: each row's entry is the
    allele the table declares the reference (upper- or lower-case), and None or the empty
    string where that row declares none. An entry that equals neither ``a1`` nor ``a2`` is
    `AlignStatus.INVALID_ALLELE`.

    Each row has `ogquery.cpra.to_cpra`'s answer, row for row (SNVs on one primary contig
    through `to_cpra_snvs`), with these additions: a contig that is not a primary one is
    `CONTIG_NOT_PRIMARY` and an allele `to_cpra` refuses is `INVALID_ALLELE`, neither a
    raise. A primary contig ``genome`` does not hold raises `ContigNotHeld`.
    """
    n = len(chrom)
    positions, missing = _positions(pos)
    columns = {"pos": positions, "a1": a1, "a2": a2}
    if ref is not None:
        columns["ref"] = ref  # type: ignore[assignment]
    for name, column in columns.items():
        if len(column) != n:
            raise ValueError(f"{name} holds {len(column)} rows and chrom {n}: one row each")
    out = _Rows(n)
    labels = _labels(chrom)
    primary = np.asarray([label is not None for label in labels], dtype=bool)
    out.fail(~primary, AlignStatus.CONTIG_NOT_PRIMARY)
    out.fail(missing, AlignStatus.POSITION_MISSING)  # wins: no site, no judging the alleles
    primary &= ~missing
    first, second, declared = _alleles(a1, a2, ref, n)
    clean = _clean_snvs(first, second, declared)
    fast = primary & clean
    for label in sorted({label for label in labels[fast] if label is not None}):
        at = np.flatnonzero(fast & (labels == label))
        answer = to_cpra_snvs(
            label, positions[at], _ascii(first[at]), _ascii(second[at]), declared[at],
            genome=genome,
        )
        out.snvs(at, answer.status, answer.cpra, answer.ref, answer.alt, answer.a1_is_alt)
    for i in np.flatnonzero(primary & ~clean).tolist():
        out.one(i, _align_one(genome, str(labels[i]), int(positions[i]),
                              str(a1[i]), str(a2[i]), None if ref is None else ref[i]))
    return out.alignment()


def _positions(
    pos: npt.ArrayLike | Sequence[int | None],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """``pos`` as int64 and a mask of the rows whose position is missing (0 stands in there).
    Integers; floats that are whole or NaN; a masked array; ints and None. Else `TypeError`."""
    masked: npt.NDArray[np.bool_] | None = None
    if isinstance(pos, np.ma.MaskedArray):
        masked = np.ma.getmaskarray(pos)
        pos = pos.data
    values = np.asarray(pos)
    kind = values.dtype.kind
    if kind in "iu":
        missing = np.zeros(len(values), dtype=bool)
    elif kind == "f":
        missing = np.isnan(values)
        held = values[~missing]
        if not (np.isfinite(held).all() and (held == np.floor(held)).all()):
            raise TypeError("pos must be whole numbers (or NaN for missing), not fractions")
        values = np.where(missing, 0, values)
    elif kind == "O":
        missing = np.asarray(values == None, dtype=bool)  # noqa: E711 (elementwise)
        held = np.asarray(values[~missing].tolist())  # one conversion, in C
        if held.dtype.kind not in "iu" and held.size:
            raise TypeError("pos must hold integers or None")
        values = np.zeros(len(values), dtype=np.int64)
        values[~missing] = held
    else:
        raise TypeError(f"pos must be integers, not {values.dtype}")
    if masked is not None:
        missing = missing | masked
    return values.astype(np.int64), missing


def _ascii(alleles: npt.NDArray[np.str_]) -> npt.NDArray[np.uint8]:
    """One-base alleles as their ASCII bytes (`_clean_snvs` has held each to A/C/G/T)."""
    return alleles.astype("U1").view(np.uint32).astype(np.uint8)


def _labels(chrom: Sequence[str] | npt.NDArray[np.object_]) -> npt.NDArray[np.object_]:
    """Each row's canonical primary contig label, or None for a row on any other contig;
    each distinct spelling is judged once."""
    spelt = np.asarray([str(c) for c in chrom], dtype=object)
    labels = np.full(len(spelt), None, dtype=object)
    for spelling in set(spelt.tolist()):
        if is_primary_contig(spelling):
            labels[spelt == spelling] = normalise_chromosome(spelling)
    return labels


def _alleles(
    a1: Sequence[str] | npt.NDArray[np.object_],
    a2: Sequence[str] | npt.NDArray[np.object_],
    ref: Sequence[str | None] | npt.NDArray[np.object_] | None,
    n: int,
) -> tuple[npt.NDArray[np.str_], npt.NDArray[np.str_], npt.NDArray[np.uint8]]:
    """The two alleles upper-cased and stripped (`normalise_allele`'s spelling, without its
    refusals), and each row's `DECLARED_REF_CODES` code, 255 where the declaration is
    neither allele."""
    first = np.char.upper(np.char.strip(np.asarray([str(a) for a in a1], dtype=np.str_)))
    second = np.char.upper(np.char.strip(np.asarray([str(a) for a in a2], dtype=np.str_)))
    declared = np.full(n, DECLARED_REF_CODES[None], dtype=np.uint8)
    if ref is not None:
        given = np.char.upper(np.char.strip(np.asarray(
            ["" if r is None else str(r) for r in ref], dtype=np.str_)))
        declared[given == first] = DECLARED_REF_CODES["a1"]
        declared[(given == second) & (given != first)] = DECLARED_REF_CODES["a2"]
        declared[(given != "") & (given != first) & (given != second)] = _CONTRADICTED
    return first, second, declared


#: A declared reference that is neither of the row's alleles (never a `DECLARED_REF_CODES`).
_CONTRADICTED = 255


def _clean_snvs(
    first: npt.NDArray[np.str_], second: npt.NDArray[np.str_], declared: npt.NDArray[np.uint8]
) -> npt.NDArray[np.bool_]:
    """The rows `to_cpra_snvs` can take: two different one-base A/C/G/T alleles and a
    declaration that names one of them or none."""
    one_base = (np.char.str_len(first) == 1) & (np.char.str_len(second) == 1)
    bases = np.isin(first, list(VALID_BASES)) & np.isin(second, list(VALID_BASES))
    named: npt.NDArray[np.bool_] = declared != _CONTRADICTED
    clean: npt.NDArray[np.bool_] = one_base & bases & (first != second) & named
    return clean


def _align_one(
    genome: AlignGenome, label: str, pos: int, a1: str, a2: str, ref: str | None
) -> tuple[AlignStatus, str | None, str | None, str | None, bool | None]:
    """One row through `to_cpra`: ``(status, cpra, ref, alt, effect_is_alt)``."""
    try:
        first, second = normalise_allele(a1), normalise_allele(a2)
        declared = declared_reference(first, second, ref)
        result = to_cpra(label, pos, first, second, sequence=genome, declared_ref=declared)
    except VariantNormalisationError:
        return AlignStatus.INVALID_ALLELE, None, None, None, None
    if result.status is not CpraStatus.OK:
        return AlignStatus(result.status.value), None, None, None, None
    return AlignStatus.OK, result.cpra, result.ref, result.alt, result.a1_is_alt


def declared_reference(first: str, second: str, ref: str | None) -> Declared:
    """Which of the (normalised) alleles ``ref`` declares the reference: ``"a1"``, ``"a2"``, or
    None where it declares none (None or empty). A REF that is neither raises
    `VariantNormalisationError`, which `align` reports as `INVALID_ALLELE`."""
    given = "" if ref is None else ref.strip().upper()
    if not given:
        return None
    if given == first:
        return "a1"
    if given == second:
        return "a2"
    raise VariantNormalisationError(f"declared reference {given!r} is neither allele")


class _Rows:
    """The answer arrays, filled in as rows are settled."""

    def __init__(self, n: int) -> None:
        self._cpra = np.full(n, None, dtype=object)
        self._ref = np.full(n, None, dtype=object)
        self._alt = np.full(n, None, dtype=object)
        self._effect_is_alt = np.full(n, None, dtype=object)
        self._status = np.full(n, None, dtype=object)

    def fail(self, rows: npt.NDArray[np.bool_], status: AlignStatus) -> None:
        self._status[rows] = status

    def one(
        self, i: int, row: tuple[AlignStatus, str | None, str | None, str | None, bool | None]
    ) -> None:
        self._status[i], self._cpra[i], self._ref[i], self._alt[i], self._effect_is_alt[i] = row

    def snvs(
        self,
        at: npt.NDArray[np.intp],
        status: npt.NDArray[np.object_],
        cpra: npt.NDArray[np.object_],
        ref: npt.NDArray[np.uint8],
        alt: npt.NDArray[np.uint8],
        a1_is_alt: npt.NDArray[np.bool_],
    ) -> None:
        named = {s: AlignStatus(CpraStatus(s).value) for s in set(status.tolist())}
        self._status[at] = [named[s] for s in status.tolist()]
        ok = np.flatnonzero(status == CpraStatus.OK)
        formed = at[ok]
        self._cpra[formed] = cpra[ok]
        self._ref[formed] = list(ref[ok].tobytes().decode("ascii"))
        self._alt[formed] = list(alt[ok].tobytes().decode("ascii"))
        self._effect_is_alt[formed] = a1_is_alt[ok].tolist()

    def alignment(self) -> Alignment:
        if any(s is None for s in self._status.tolist()):
            raise AssertionError("a row was left unsettled")
        return Alignment(self._cpra, self._ref, self._alt, self._effect_is_alt, self._status)
