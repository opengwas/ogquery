"""Reading a list of variants or Analyses from a file or stdin: `--variants-from FILE`,
`--analyses-from FILE`, `-` for stdin, and `--column` (ADR 0005, decision 13; opengwas/ogquery#48).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from ogquery.cli.common import Refused
from ogquery.cli.inputs import ANALYSIS_HEADERS, VARIANT_HEADERS, parse_region, read_identifiers


def _file(tmp_path: Path, text: str) -> str:
    path = tmp_path / "ids"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_one_id_per_line_skipping_blank_lines(tmp_path: Path) -> None:
    source = _file(tmp_path, "rs1\n1:100:A:G\n\nrs3\n")
    assert read_identifiers(source, VARIANT_HEADERS) == ["rs1", "1:100:A:G", "rs3"]


def test_one_id_per_line_under_a_recognised_header(tmp_path: Path) -> None:
    source = _file(tmp_path, "rsid\nrs1\nrs2\n")
    assert read_identifiers(source, VARIANT_HEADERS) == ["rs1", "rs2"]


def test_a_tsv_s_column_is_found_from_its_header_variant_cpra_rsid_snp_in_that_order(
    tmp_path: Path,
) -> None:
    source = _file(tmp_path, "store_id\tanalysis_id\trsid\tcpra\tp\n"
                             "OGS-1\ta\trs1\t1:100:A:G\t1e-9\n"
                             "OGS-1\tb\tNA\t1:200:C:T\t1e-8\n")  # fmt: skip
    assert read_identifiers(source, VARIANT_HEADERS) == ["1:100:A:G", "1:200:C:T"]
    assert read_identifiers(source, ANALYSIS_HEADERS) == ["a", "b"]


def test_a_csv_s_column_is_found_from_its_header(tmp_path: Path) -> None:
    source = _file(tmp_path, "beta,snp\n0.1,rs1\n0.2,rs2\n")
    assert read_identifiers(source, VARIANT_HEADERS) == ["rs1", "rs2"]


def test_column_names_any_other_header(tmp_path: Path) -> None:
    source = _file(tmp_path, "id,rsid\nX1,rs1\nX2,rs2\n")
    assert read_identifiers(source, VARIANT_HEADERS, column="id") == ["X1", "X2"]


def test_a_table_with_no_recognised_header_is_refused_naming_column(tmp_path: Path) -> None:
    source = _file(tmp_path, "id\tbeta\nrs1\t0.1\n")
    with pytest.raises(Refused, match="--column") as refused:
        read_identifiers(source, VARIANT_HEADERS)
    assert "variant, cpra, rsid or snp" in str(refused.value)


def test_a_column_the_header_lacks_is_refused_naming_the_header(tmp_path: Path) -> None:
    source = _file(tmp_path, "id\tbeta\nrs1\t0.1\n")
    with pytest.raises(Refused, match="no column 'name'.*id, beta"):
        read_identifiers(source, VARIANT_HEADERS, column="name")


def test_a_short_row_is_refused_naming_its_line(tmp_path: Path) -> None:
    source = _file(tmp_path, "beta\tcpra\n0.1\t1:100:A:G\n0.2\n")
    with pytest.raises(Refused, match="line 3"):
        read_identifiers(source, VARIANT_HEADERS)


def test_a_missing_file_is_refused_naming_it(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="none.txt"):
        read_identifiers(str(tmp_path / "none.txt"), VARIANT_HEADERS)


def test_dash_reads_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("analysis_id\tcpra\nukb-b-1\t1:1:A:G\n"))
    assert read_identifiers("-", ANALYSIS_HEADERS) == ["ukb-b-1"]


@pytest.mark.parametrize(
    ("text", "region"),
    [
        ("1:100-200", ("1", 100, 200)),
        ("chr7:1,000,000-1,250,000", ("7", 1_000_000, 1_250_000)),
        ("23:5-5", ("X", 5, 5)),
        ("chrX:1-10", ("X", 1, 10)),
    ],
)
def test_a_region_is_chr_start_end_one_based_inclusive(
    text: str, region: tuple[str, int, int]
) -> None:
    assert parse_region(text) == region


@pytest.mark.parametrize(
    "text", ["1:100", "1-100-200", "1:200-100", "1:0-10", "1:a-10", ":1-10", "1:1,0-10", "1:-5-10"]
)
def test_a_malformed_region_is_refused_naming_the_form(text: str) -> None:
    with pytest.raises(Refused, match="CHR:START-END"):
        parse_region(text)
