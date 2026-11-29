"""`to_cpra_snvs`: many SNVs' CPRAs at once, each exactly `to_cpra`'s answer; and
`format_cpra`, the one place a CPRA string is spelt (opengwas/ogquery#14; opengwasdb
ADR 0108 §7, #517's review: a build forms no CPRA of its own).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest

from ogquery.cpra import (
    DECLARED_REF_CODES,
    ContigNotHeld,
    CpraStatus,
    format_cpra,
    to_cpra,
    to_cpra_snvs,
)
from ogquery.genome import ByteGenome, write_byte_genome
from ogquery.identity import InvalidAllele, MissingChromosome, VariantNormalisationError

#: Contig 1: every base, an `N` and a lower-case run (written lower-case, held upper-case).
#:   1 A  2 C  3 G  4 T  5 N  6 a  7 c  8 g  9 t
CONTIG_1 = "ACGTNacgt"
#: Contig 2, so a call names one contig of several.
CONTIG_2 = "TTGCA"

Declared = Literal["a1", "a2"] | None


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ByteGenome]:
    path = write_byte_genome(
        tmp_path_factory.mktemp("genome") / "t.bytes",
        [("1", [CONTIG_1]), ("2", [CONTIG_2])],
        assembly="test",
        provenance={"source": "test_to_cpra_snvs"},
    )
    with ByteGenome.open(path) as held:
        yield held


def _codes(declared: list[Declared]) -> npt.NDArray[np.uint8]:
    return np.array([DECLARED_REF_CODES[d] for d in declared], dtype=np.uint8)


def _alleles(alleles: list[str]) -> npt.NDArray[np.uint8]:
    return np.frombuffer("".join(alleles).encode("ascii"), dtype=np.uint8)


def _planted() -> list[tuple[int, str, str, Declared]]:
    """Every position on contig 1 and either side of it, every ordered pair of two bases
    (upper- and lower-case), and each declaration: every SNV outcome `to_cpra` has."""
    positions = [-1, 0, *range(1, len(CONTIG_1) + 1), len(CONTIG_1) + 1, 10**9]
    pairs = [(a, b) for a, b in itertools.permutations("ACGT", 2)] + [("a", "G"), ("t", "c")]
    declared: list[Declared] = [None, "a1", "a2"]
    return [
        (pos, a1, a2, d) for pos in positions for a1, a2 in pairs for d in declared
    ]


def test_every_row_is_to_cpras_answer(genome: ByteGenome) -> None:
    planted = _planted()
    expected = [
        to_cpra("chr1", pos, a1, a2, sequence=genome, declared_ref=d)
        for pos, a1, a2, d in planted
    ]
    # The fixture reaches every SNV outcome, both orientations of OK included.
    statuses = {r.status for r in expected}
    assert statuses == {
        CpraStatus.OK, CpraStatus.REF_MISMATCH, CpraStatus.ALLELE_NOT_REFERENCE,
        CpraStatus.OFF_SEQUENCE,
    }
    assert {r.a1_is_alt for r in expected if r.status is CpraStatus.OK} == {True, False}

    pos, a1, a2, declared = zip(*planted, strict=True)
    got = to_cpra_snvs(
        "chr1",
        np.array(pos, dtype=np.int64),
        _alleles(list(a1)),
        _alleles(list(a2)),
        _codes(list(declared)),
        genome=genome,
    )
    assert len(got) == len(planted)
    assert [got.result(i) for i in range(len(got))] == expected
    ok = got.status == CpraStatus.OK
    assert got.cpra.tolist() == [r.cpra for r in expected]
    assert got.ref[ok].tobytes().decode() == "".join(str(r.ref) for r in expected if r.ref)
    assert got.alt[ok].tobytes().decode() == "".join(str(r.alt) for r in expected if r.alt)
    assert not got.ref[~ok].any() and not got.alt[~ok].any() and not got.a1_is_alt[~ok].any()


def test_worked_rows(genome: ByteGenome) -> None:
    got = to_cpra_snvs(
        "2",
        np.array([1, 3, 3, 4, 6], dtype=np.int64),
        _alleles(["C", "A", "G", "C", "A"]),
        _alleles(["T", "G", "T", "A", "C"]),
        _codes([None, None, "a1", "a2", None]),
        genome=genome,
    )
    # 2:1 is T: `C`/`T` undeclared takes REF T, so a1 is ALT. 2:3 is G: `A`/`G` gives
    # REF G, a1 ALT; `G` declared REF is G, a1 not ALT. 2:4 is C: `A` declared REF is a
    # mismatch. 2:6 is past the contig's end.
    assert got.cpra.tolist() == ["2:1:T:C", "2:3:G:A", "2:3:G:T", None, None]
    assert got.a1_is_alt.tolist() == [True, True, False, False, False]
    assert got.status.tolist() == [
        CpraStatus.OK, CpraStatus.OK, CpraStatus.OK, CpraStatus.REF_MISMATCH,
        CpraStatus.OFF_SEQUENCE,
    ]


class _Counting:
    """A genome that records the positions each gather asks for."""

    def __init__(self, genome: ByteGenome) -> None:
        self._genome = genome
        self.gathered: list[list[int]] = []

    def length(self, chrom: str) -> int:
        return self._genome.length(chrom)

    def bases(self, chrom: str, positions: npt.ArrayLike) -> npt.NDArray[np.uint8]:
        self.gathered.append(np.asarray(positions).tolist())
        return self._genome.bases(chrom, positions)


def test_each_distinct_position_is_gathered_once(genome: ByteGenome) -> None:
    counting = _Counting(genome)
    to_cpra_snvs(
        "1",
        np.array([3, 1, 3, 3, 0, 99], dtype=np.int64),
        _alleles(["G", "A", "A", "C", "A", "A"]),
        _alleles(["A", "C", "G", "G", "C", "C"]),
        _codes([None] * 6),
        genome=counting,
    )
    assert counting.gathered == [[1, 3]]


def test_no_rows(genome: ByteGenome) -> None:
    empty = np.empty(0, dtype=np.uint8)
    got = to_cpra_snvs(
        "1", np.empty(0, dtype=np.int64), empty, empty, empty, genome=genome
    )
    assert len(got) == 0 and got.cpra.tolist() == []


@pytest.mark.parametrize(
    ("a1", "a2", "error"),
    [
        (["N"], ["A"], InvalidAllele),
        (["A"], ["-"], InvalidAllele),
        (["A"], ["a"], VariantNormalisationError),
    ],
)
def test_malformed_alleles_raise_as_to_cpra_does(
    genome: ByteGenome, a1: list[str], a2: list[str], error: type[Exception]
) -> None:
    with pytest.raises(error):
        to_cpra("1", 1, a1[0], a2[0], sequence=genome)
    with pytest.raises(error):
        to_cpra_snvs(
            "1", np.array([1]), _alleles(a1), _alleles(a2), _codes([None]), genome=genome
        )


def test_a_contig_the_genome_does_not_hold_raises(genome: ByteGenome) -> None:
    one = _alleles(["A"]), _alleles(["C"]), _codes([None])
    with pytest.raises(ContigNotHeld):
        to_cpra_snvs("3", np.array([1]), *one, genome=genome)
    with pytest.raises(MissingChromosome):
        to_cpra_snvs("", np.array([1]), *one, genome=genome)


def test_inputs_are_checked(genome: ByteGenome) -> None:
    one = _alleles(["A"])
    with pytest.raises(ValueError, match="declared_ref"):
        to_cpra_snvs("1", np.array([1]), one, _alleles(["C"]), np.array([3], np.uint8),
                     genome=genome)
    with pytest.raises(ValueError, match="one row each"):
        to_cpra_snvs("1", np.array([1, 2]), one, _alleles(["C"]), _codes([None]),
                     genome=genome)
    with pytest.raises(TypeError, match="integers"):
        to_cpra_snvs("1", np.array([1.0]), one, _alleles(["C"]), _codes([None]),
                     genome=genome)


def test_format_cpra_spells_what_to_cpra_forms(genome: ByteGenome) -> None:
    assert format_cpra("1", 3, "G", "A") == "1:3:G:A"
    assert to_cpra("1", 3, "A", "G", sequence=genome).cpra == format_cpra("1", 3, "G", "A")
