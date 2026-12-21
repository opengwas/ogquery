"""`align`: a table of variants spelt as a Store spells them (opengwasdb #518).

One test per status, each expectation worked by hand from the fixture sequence below;
and the whole table row by row against `to_cpra`, never against `align` itself.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import pytest

from ogquery.align import Alignment, AlignStatus, align
from ogquery.cpra import ContigNotHeld, CpraStatus, to_cpra
from ogquery.genome import ByteGenome, write_byte_genome

#: Contig 1, by 1-based position (as in test_to_cpra.py):
#:   1 G  2 A  3 T  4 C  5 A  6 A  7 A  8 A  9 G 10 T 11 C 12 A 13 C 14 A
#:  15 C 16 A 17 G 18 G 19 T 20 T 21 A 22 C 23 G 24 T 25 A 26 C 27 G 28 T
CONTIG_1 = "GATCAAAAGTCACACAGGTTACGTACGT"
#: Contig 3: `CC` at 3-4, a gap of `N` at 7-10.
CONTIG_3 = "TTCCGANNNNAT"


@pytest.fixture(scope="module")
def genome(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ByteGenome]:
    path = write_byte_genome(
        tmp_path_factory.mktemp("genome") / "t.bytes",
        [("1", [CONTIG_1]), ("3", [CONTIG_3])],
        assembly="test",
        provenance={"source": "test_align"},
    )
    with ByteGenome.open(path) as held:
        yield held


def _one(
    genome: ByteGenome, chrom: str, pos: int, a1: str, a2: str, ref: str | None = None
) -> tuple[str, str | None, str | None, str | None, bool | None]:
    got = align(genome, [chrom], [pos], [a1], [a2], None if ref is None else [ref])
    return (
        str(got.status[0]), got.cpra[0], got.ref[0], got.alt[0], got.effect_is_alt[0]
    )


def _none(status: str) -> tuple[str, None, None, None, None]:
    return (status, None, None, None, None)


def test_ok_an_snv_takes_ref_from_the_genome(genome: ByteGenome) -> None:
    assert _one(genome, "1", 1, "G", "A") == ("ok", "1:1:G:A", "G", "A", False)
    assert _one(genome, "1", 1, "A", "G") == ("ok", "1:1:G:A", "G", "A", True)
    assert _one(genome, "chr1", 1, "a", "g") == ("ok", "1:1:G:A", "G", "A", True)


def test_ok_a_declared_indel_is_left_shifted(genome: ByteGenome) -> None:
    # `AA/A` at 1:7 declaring AA is `CA/C` at 1:4; the effect allele AA is REF.
    assert _one(genome, "1", 7, "AA", "A", "AA") == ("ok", "1:4:CA:C", "CA", "C", False)
    # An insertion whose effect allele is ALT: `A/AA` at 1:8 declaring A is `C/CA` at 1:4.
    assert _one(genome, "1", 8, "AA", "A", "A") == ("ok", "1:4:C:CA", "C", "CA", True)


def test_ok_a_substitution_is_trimmed(genome: ByteGenome) -> None:
    assert _one(genome, "3", 3, "TC", "CC") == ("ok", "3:3:C:T", "C", "T", True)


def test_ref_mismatch(genome: ByteGenome) -> None:
    assert _one(genome, "1", 1, "A", "C", "A") == _none("ref_mismatch")  # A declared at a G
    assert _one(genome, "1", 4, "GA", "G", "GA") == _none("ref_mismatch")  # an indel


def test_allele_not_reference(genome: ByteGenome) -> None:
    # C's complement is the genome's G, and it is never tried.
    assert _one(genome, "1", 1, "C", "T") == _none("allele_not_reference")
    assert _one(genome, "1", 1, "A", "T") == _none("allele_not_reference")


def test_indel_unresolved(genome: ByteGenome) -> None:
    assert _one(genome, "1", 7, "AA", "A") == _none("indel_unresolved")


def test_off_sequence(genome: ByteGenome) -> None:
    assert _one(genome, "3", 7, "A", "C") == _none("off_sequence")  # an N
    assert _one(genome, "1", 29, "A", "C") == _none("off_sequence")  # past the contig
    assert _one(genome, "1", 0, "A", "C") == _none("off_sequence")  # 1-based
    assert _one(genome, "3", 10, "AA", "A", "AA") == _none("off_sequence")  # a span on the gap


@pytest.mark.parametrize("chrom", ["", ".", "NA", "chrUn_gl000220", "HLA-A", "27", "GL000195.1"])
def test_contig_not_primary(genome: ByteGenome, chrom: str) -> None:
    assert _one(genome, chrom, 1, "G", "A") == _none("contig_not_primary")


@pytest.mark.parametrize(
    ("a1", "a2", "ref"),
    [
        ("", "A", None),  # an empty allele
        ("G", "-", None),  # not a base
        ("G", "AN", None),
        ("G", "G", None),  # two alleles alike
        ("g", "G", None),  # ... ignoring case
        ("G", "A", "T"),  # a declared reference that is neither allele
        ("GA", "G", "C"),  # ... on an indel
    ],
)
def test_invalid_allele(genome: ByteGenome, a1: str, a2: str, ref: str | None) -> None:
    assert _one(genome, "1", 1, a1, a2, ref) == _none("invalid_allele")


def test_a_primary_contig_the_genome_lacks_raises(genome: ByteGenome) -> None:
    # The genome is incomplete, which is not the table's fault: never a status.
    with pytest.raises(ContigNotHeld):
        align(genome, ["22"], [1], ["G"], ["A"])


def test_a_malformed_table_raises(genome: ByteGenome) -> None:
    with pytest.raises(TypeError):
        align(genome, ["1"], ["1"], ["G"], ["A"])  # a position that is text
    with pytest.raises(TypeError):
        align(genome, ["1"], [1.5], ["G"], ["A"])  # a non-whole float is the caller's bug
    with pytest.raises(ValueError, match="one row each"):
        align(genome, ["1", "1"], [1, 2], ["G"], ["A", "C"])
    with pytest.raises(ValueError, match="one row each"):
        align(genome, ["1"], [1], ["G"], ["A"], ["G", "A"])


def test_an_empty_table_is_an_empty_alignment(genome: ByteGenome) -> None:
    got = align(genome, [], np.array([], dtype=np.int64), [], [])
    assert len(got) == 0
    assert got.counts() == {status.value: 0 for status in AlignStatus}


def _planted() -> list[tuple[str, int, str, str, str | None]]:
    """A table that reaches every status, SNVs and others interleaved, on both contigs."""
    rows: list[tuple[str, int, str, str, str | None]] = []
    for chrom, pos in itertools.product(["1", "chr3", "3"], [0, 1, 3, 4, 7, 10, 11, 28, 29]):
        for a1, a2 in [("A", "C"), ("G", "T"), ("C", "A"), ("a", "t"), ("AA", "A"), ("CC", "TC"),
                       ("GA", "G"), ("G", "G"), ("N", "A")]:
            for ref in (None, a1, a2, "T"):
                rows.append((chrom, pos, a1, a2, ref))
    rows += [("chrUn", 5, "A", "C", None), ("", 1, "A", "C", "A"), ("MT", 1, "A", "C", None)]
    return [r for r in rows if r[0] != "MT"]


def _expected(genome: ByteGenome, row: tuple[str, int, str, str, str | None]) -> tuple[object, ...]:
    """The row by `to_cpra` itself, with a status for what `align` does not raise on."""
    chrom, pos, a1, a2, ref = row
    if chrom in ("chrUn", ""):
        return ("contig_not_primary", None, None, None, None)
    declared = None
    if ref is not None:
        if ref.upper() not in (a1.upper(), a2.upper()):
            return ("invalid_allele", None, None, None, None)
        declared = "a1" if ref.upper() == a1.upper() else "a2"
    try:
        r = to_cpra(chrom, pos, a1, a2, sequence=genome, declared_ref=declared)  # type: ignore[arg-type]
    except ValueError as error:
        if isinstance(error, ContigNotHeld):
            raise
        return ("invalid_allele", None, None, None, None)
    return (r.status.value, r.cpra, r.ref, r.alt, r.a1_is_alt)


def test_every_row_is_to_cpras_answer(genome: ByteGenome) -> None:
    table = _planted()
    got = align(
        genome,
        [r[0] for r in table],
        np.array([r[1] for r in table]),
        [r[2] for r in table],
        [r[3] for r in table],
        [r[4] for r in table],
    )
    expected = [_expected(genome, r) for r in table]
    actual = list(zip(got.status.tolist(), got.cpra.tolist(), got.ref.tolist(),
                      got.alt.tolist(), got.effect_is_alt.tolist(), strict=True))
    assert actual == expected
    # The table reached every status, and both orientations of an OK.
    # (position_missing is not a row of this table: it has its own tests below.)
    assert {a[0] for a in actual} == {s.value for s in AlignStatus} - {"position_missing"}
    assert {a[4] for a in actual if a[0] == "ok"} == {True, False}
    # ... both ways: an SNV-only table (the bulk path) agrees, row for row.
    snvs = [(i, r) for i, r in enumerate(table)
            if len(r[2]) == 1 and len(r[3]) == 1 and r[2].upper() in "ACGT"]
    only = align(
        genome,
        [r[0] for _, r in snvs],
        np.array([r[1] for _, r in snvs]),
        [r[2] for _, r in snvs],
        [r[3] for _, r in snvs],
        [r[4] for _, r in snvs],
    )
    assert only.status.tolist() == [got.status[i] for i, _ in snvs]
    assert only.cpra.tolist() == [got.cpra[i] for i, _ in snvs]


def test_counts_and_types(genome: ByteGenome) -> None:
    got: Alignment = align(genome, ["1", "1", "chrX2"], [1, 1, 1], ["G", "C", "G"], ["A", "T", "A"])
    assert got.status.tolist() == ["ok", "allele_not_reference", "contig_not_primary"]
    assert got.counts()["ok"] == 1 and got.counts()["contig_not_primary"] == 1
    assert sum(got.counts().values()) == 3
    # Statuses are the strings a manifest spells, and CpraStatus' five are among them.
    assert {s.value for s in CpraStatus} < {s.value for s in AlignStatus}


_TABLE = (["1", "1", "1", "1"], ["G", "A", "T", "C"], ["A", "G", "C", "T"])


def _check_missing_at_1(genome: ByteGenome, pos: object) -> None:
    chrom, a1, a2 = _TABLE
    got = align(genome, chrom, pos, a1, a2)  # type: ignore[arg-type]
    assert got.status.tolist()[1] == AlignStatus.POSITION_MISSING
    assert (got.cpra[1], got.ref[1], got.alt[1], got.effect_is_alt[1]) == (None,) * 4
    rest = [0, 2, 3]
    want = align(genome, [chrom[i] for i in rest], [1, 3, 4], [a1[i] for i in rest],
                 [a2[i] for i in rest])
    for name in ("cpra", "ref", "alt", "effect_is_alt", "status"):
        assert getattr(got, name)[rest].tolist() == getattr(want, name).tolist()
    assert got.counts()["position_missing"] == 1


def test_a_nan_in_a_float_position_is_position_missing(genome: ByteGenome) -> None:
    _check_missing_at_1(genome, np.array([1.0, np.nan, 3.0, 4.0]))


def test_a_masked_or_none_position_is_position_missing(genome: ByteGenome) -> None:
    _check_missing_at_1(genome, np.ma.masked_array([1, 0, 3, 4], mask=[0, 1, 0, 0]))
    _check_missing_at_1(genome, [1, None, 3, 4])
    _check_missing_at_1(genome, np.array([1, None, 3, 4], dtype=object))


def test_a_missing_position_wins_over_a_bad_allele(genome: ByteGenome) -> None:
    got = align(genome, ["1", "1"], [None, 1], ["X", "G"], ["A", "A"])
    assert got.status.tolist() == [AlignStatus.POSITION_MISSING, AlignStatus.OK]
    got = align(genome, ["chrUn", "1"], [np.nan, 1.0], ["G", "G"], ["A", "A"])
    assert got.status[0] == AlignStatus.POSITION_MISSING


def test_a_non_whole_position_is_a_type_error(genome: ByteGenome) -> None:
    bad = ([1.5, np.nan], [1, "2"], [True, None], [1, "2", None], [1, 2.0, None],
           np.array([1.0, np.inf]))
    for pos in bad:
        with pytest.raises(TypeError):
            align(genome, ["1", "1"], pos, ["G", "G"], ["A", "A"])
    assert _one(genome, "1", 1, "G", "A") == ("ok", "1:1:G:A", "G", "A", False)
