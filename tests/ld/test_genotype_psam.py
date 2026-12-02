"""A psam's columns and its samples' sexes, read through ogquery's one owner of them
(opengwas/opengwasdb#538): opengwasdb's build takes its sexes from `known_sexes`, and its
validation holds a Genotype Store's Y mask to the same psams' males."""

from __future__ import annotations

from pathlib import Path

import pytest

from ogquery.ld.format import InputError
from ogquery.ld.genotypes.layout import FEMALE, MALE, known_sexes, psam_column


def _psam(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_a_psam_column_is_read_by_iid_under_either_header(tmp_path: Path) -> None:
    fid = _psam(tmp_path / "a.psam", "#FID\tIID\tSEX\nf1\ts1\t1\nf2\ts2\t2\n")
    iid = _psam(tmp_path / "b.psam", "#IID\tSEX\ns3\tNA\n")
    assert psam_column(fid, "SEX") == {"s1": MALE, "s2": FEMALE}
    assert psam_column(iid, "SEX") == {"s3": "NA"}
    assert psam_column(iid, "PHENO1") is None


def test_a_psam_row_of_the_wrong_width_is_refused(tmp_path: Path) -> None:
    psam = _psam(tmp_path / "a.psam", "#IID\tSEX\ns1\t1\ns2\n")
    with pytest.raises(InputError, match=r"panel p: a\.psam has a row of 1 fields"):
        psam_column(psam, "SEX", panel="p")


def test_known_sexes_merge_every_psam_and_leave_unknown_codes_out(tmp_path: Path) -> None:
    """One psam gives s1 and s2, another s2 again and s3 as unknown (0): s3 has no known sex."""
    a = _psam(tmp_path / "a.psam", "#IID\tSEX\ns1\t1\ns2\t2\n")
    b = _psam(tmp_path / "b.psam", "#IID\tSEX\ns2\t2\ns3\t0\n")
    c = _psam(tmp_path / "c.psam", "#IID\ns4\n")
    assert known_sexes([a, b, c]) == {"s1": MALE, "s2": FEMALE}


def test_a_sample_two_psams_sex_differently_is_refused(tmp_path: Path) -> None:
    a = _psam(tmp_path / "a.psam", "#IID\tSEX\ns1\t1\n")
    b = _psam(tmp_path / "b.psam", "#IID\tSEX\ns1\t2\n")
    with pytest.raises(InputError, match=r"sample s1 is SEX 1 in one psam and 2 in b\.psam"):
        known_sexes([a, b])
