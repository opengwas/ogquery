"""A byte genome written from a FASTA, without pysam (opengwas/ogquery#62, ADR 0003, amended)."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

import ogquery.genome
from ogquery.genome import (
    GRCH38_LENGTHS,
    ByteGenome,
    RefusedFasta,
    sidecar_path,
    write_byte_genome_from_fasta,
)

CONTRACT = Path(__file__).resolve().parents[1] / "contract" / "0.4.0" / "genome" / "grch38.bytes"
#: `test_genome.py`'s: contig `1` = `GATCAAAA` and `MT` = `ACGT`, computed by the shell.
DIGEST_1_MT = "9290091f6ee828a6013296a1b5c2bb577dcd7aae644c5cfec11677449b97b55f"
#: The same two contigs as a source spells them: soft-masked, wrapped, out of the variant order,
#: with Windows line ends on one, a blank line, and a contig off the primary assembly.
FASTA = (
    b">chrM description > with a bracket\nAC\nGT\n"
    b">chr1_KI270706v1_random\nTTTT\n"
    b">chr1  AC:CM000663.2\r\ngatc\r\naA\r\nAA\r\n\r\n"
)


def _files(tree: Path) -> set[str]:
    return {path.name for path in tree.iterdir()}


def _bgzipped(data: bytes) -> bytes:
    """`data` as bgzip lays it out: many gzip members, one after another, and an empty last."""
    return b"".join(gzip.compress(data[i : i + 7]) for i in range(0, len(data), 7)) + (
        gzip.compress(b"")
    )


@pytest.mark.parametrize("block", [1, 5, 1 << 24])  # every split of a header, a line, a CRLF
@pytest.mark.parametrize("packed", [bytes, gzip.compress, _bgzipped])
def test_a_fasta_s_primary_contigs_are_written_in_the_variant_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packed, block: int
) -> None:
    monkeypatch.setattr(ogquery.genome, "_HASH_CHUNK", block)
    fasta = tmp_path / "source.fa"  # read by its bytes, whatever its name says
    fasta.write_bytes(packed(FASTA))
    path = write_byte_genome_from_fasta(fasta, tmp_path / "g.bytes", check_assembly=False)
    assert path == tmp_path / "g.bytes"
    with ByteGenome.open(path) as genome:
        genome.verify()
        assert genome.contigs == ("1", "MT")
        assert (genome.fetch("1", 0, 8), genome.fetch("MT", 0, 4)) == ("GATCAAAA", "ACGT")
        assert genome.digest() == DIGEST_1_MT
        assert genome.assembly == "GRCh38"
        source = genome.provenance["source"]
        assert source["path"] == str(fasta.resolve())
        assert source["sha256"] == hashlib.sha256(fasta.read_bytes()).hexdigest()
        assert genome.provenance["assembly_checked"] is False
        assert genome.provenance["derived_by"]["package"] == "ogquery"
    assert _files(tmp_path) == {"source.fa", "g.bytes", "g.bytes.json"}


def test_a_fasta_of_the_contract_genome_gives_its_digest(tmp_path: Path) -> None:
    fasta = tmp_path / "grch38.fa.gz"
    with ByteGenome.open(CONTRACT) as expected, gzip.open(
        fasta, "wt", encoding="ascii"
    ) as stream:
        for label in reversed(expected.contigs):
            stream.write(f">chr{label}\n{expected.fetch(label, 0, expected.length(label))}\n")
        digest = expected.digest()
    path = write_byte_genome_from_fasta(fasta, tmp_path / "g.bytes", check_assembly=False)
    with ByteGenome.open(path) as genome:
        assert genome.digest() == digest
    assert path.read_bytes() == CONTRACT.read_bytes()


def _small_grch38(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """GRCh38's lengths, stood in for by ones a test can write."""
    lengths = {label: 3 + i for i, label in enumerate(GRCH38_LENGTHS)}
    monkeypatch.setattr(ogquery.genome, "GRCH38_LENGTHS", lengths)
    return lengths


def _fasta(tree: Path, lengths: dict[str, int]) -> Path:
    path = tree / "source.fa"
    records = "".join(f">chr{label}\n{'A' * n}\n" for label, n in lengths.items())
    path.write_text(records, encoding="ascii")
    return path


def test_a_complete_grch38_passes_the_check_every_caller_gets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fasta = _fasta(tmp_path, _small_grch38(monkeypatch))
    with ByteGenome.open(write_byte_genome_from_fasta(fasta, tmp_path / "g.bytes")) as genome:
        assert len(genome.contigs) == 25
        assert genome.provenance["assembly_checked"] is True


@pytest.mark.parametrize(
    ("change", "reason", "names"),
    [
        ({"2": 5}, "not_grch38", r"contig 2 is 5 bases.*GRCh38's is 4"),
        ({"X": None, "MT": None}, "missing_contigs", r"lacks X, MT"),
    ],
)
def test_a_fasta_that_is_not_all_of_grch38_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change, reason: str, names: str
) -> None:
    lengths = {k: v for k, v in (_small_grch38(monkeypatch) | change).items() if v}
    fasta = _fasta(tmp_path, lengths)
    with pytest.raises(RefusedFasta, match=names) as refused:
        write_byte_genome_from_fasta(fasta, tmp_path / "g.bytes")
    assert refused.value.reason == reason
    assert "GRCh38" in str(refused.value)
    assert refused.value.fields == {"path": str(fasta), "reason": reason}
    assert _files(tmp_path) == {"source.fa"}


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"", "not_fasta"),
        (b"ACGT\n", "not_fasta"),
        (b">1\nAC>GT\n", "not_fasta"),
        (b">1\nAC-T\n", "not_fasta"),
        (gzip.compress(FASTA)[:-12], "not_fasta"),  # cut short
        (b">1\n>2\nAC\n", "not_fasta"),  # a record of no sequence
        (b">scaffold_1\nACGT\n", "missing_contigs"),
        (b">chr1\nAC\n>1\nAC\n", "repeated_contig"),
    ],
)
def test_what_is_not_a_genome_s_fasta_is_refused_unchecked_too(
    tmp_path: Path, data: bytes, reason: str
) -> None:
    fasta = tmp_path / "source.fa"
    fasta.write_bytes(data)
    with pytest.raises(RefusedFasta) as refused:
        write_byte_genome_from_fasta(fasta, tmp_path / "g.bytes", check_assembly=False)
    assert refused.value.reason == reason
    assert _files(tmp_path) == {"source.fa"}


@pytest.mark.parametrize("sidecar", [False, True])
def test_an_existing_file_is_refused_before_the_fasta_is_read(
    tmp_path: Path, sidecar: bool
) -> None:
    path = tmp_path / "g.bytes"
    (sidecar_path(path) if sidecar else path).write_text("kept", encoding="ascii")
    with pytest.raises(FileExistsError, match="never overwritten"):
        write_byte_genome_from_fasta(tmp_path / "no-such.fa", path)


def test_the_lengths_are_grch38_s() -> None:
    # The byte genome's size and MT's offset, as ADR 0003 measured them on the real file.
    assert len(GRCH38_LENGTHS) == 25
    assert sum(GRCH38_LENGTHS.values()) == 3_088_286_401
    assert sum(GRCH38_LENGTHS.values()) - GRCH38_LENGTHS["MT"] == 3_088_269_832
