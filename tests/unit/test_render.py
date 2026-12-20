"""The renderer every verb prints through, and opengwasdb's `query-*` commands call (ADR 0005,
decisions 16-18, 20 and 30; opengwas/ogquery#48).

Rows, a format and whether the output is a terminal go in; text comes out. Every expected value
is a literal.
"""

from __future__ import annotations

import io
import json
import math

import pytest

from ogquery.render import (
    ASSOCIATION_COLUMNS,
    INTERNAL_ERROR,
    NA,
    RowStream,
    render_record,
    render_rows,
    write_diagnostics,
    write_error,
)
from ogquery.stats import p_text_from_log10

HEADER = (
    "store_id\tanalysis_id\tanalysis_label\trsid\tchromosome\tposition\tcpra\tref\talt\tz\tse\t"
    "beta\tp\tlog10_p\teaf\tn\tn_basis\tr2_pred\teffective_n\tassociation_status"
)


def _rendered(rows: list[dict[str, object]], fmt: str | None, *, terminal: bool,
              columns: tuple[str, ...] = ASSOCIATION_COLUMNS) -> str:
    out = io.StringIO()
    render_rows(out, columns, rows, format=fmt, terminal=terminal)
    return out.getvalue()


@pytest.mark.parametrize(
    ("log10_p", "text"),
    [
        (-411.49485, "3.2e-412"),
        (-7.30103, "5e-08"),
        (-7.29929628285498, "5.02e-08"),  # log10(5.02e-8): it does not read as 5e-8
        (-7.301020441290477, "5.00011e-08"),  # log10(5.00011e-8): six significant digits
        (-1.0, "1e-01"),
        (0.0, "1e+00"),
        (-2.0000001, "1e-02"),  # 9.9999977e-03 rounds up into the next decade
        (-1000.0, "1e-1000"),
        (-math.inf, "0e+00"),
    ],
)
def test_p_is_written_exactly_from_log10(log10_p: float, text: str) -> None:
    assert p_text_from_log10(log10_p) == text


def test_p_text_from_log10_refuses_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        p_text_from_log10(math.nan)


def test_the_association_header_is_pinned_and_every_column_is_present() -> None:
    text = _rendered([{"cpra": "1:100:A:G", "z": 2.5}], "tsv", terminal=False)
    header, row = text.splitlines()
    assert header == HEADER
    assert row.split("\t") == [
        "NA", "NA", "NA", "NA", "NA", "NA", "1:100:A:G", "NA", "NA", "2.5", "NA",
        "NA", "NA", "NA", "NA", "NA", "NA", "NA", "NA", "NA",
    ]  # fmt: skip


def test_p_is_printed_from_log10_p_beside_it_even_below_a_double() -> None:
    row = {"cpra": "1:100:A:G", "p": 0.0, "log10_p": -411.49485, "r2_pred": math.nan}
    fields = dict(zip(HEADER.split("\t"), _rendered([row], "tsv", terminal=False)
                      .splitlines()[1].split("\t"), strict=True))
    assert fields["p"] == "3.2e-412"
    assert fields["log10_p"] == "-411.49485"
    assert fields["r2_pred"] == "NA"


def test_json_lines_one_object_per_row_with_null_for_na_and_p_as_text() -> None:
    rows = [{"cpra": "1:100:A:G", "log10_p": -411.49485, "n": 1000},
            {"cpra": "1:200:C:T", "log10_p": math.nan}]
    lines = _rendered(rows, "json", terminal=True).splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert list(first) == HEADER.split("\t")
    assert first["p"] == "3.2e-412" and first["log10_p"] == -411.49485 and first["n"] == 1000
    assert first["z"] is None and first["store_id"] is None
    second = json.loads(lines[1])
    assert second["p"] is None and second["log10_p"] is None


def test_a_terminal_gets_an_aligned_table_of_50_rows_and_a_count_line() -> None:
    rows = [{"a": str(i), "bb": "x" * (i % 3) or None} for i in range(120)]
    lines = _rendered(rows, None, terminal=True, columns=("a", "bb")).splitlines()
    assert lines[0] == "a   bb"  # aligned to the 50 rows shown: "49" is the widest a
    assert lines[1] == "0   NA"
    assert lines[3] == "2   xx"
    assert lines[50] == "49  x"
    assert len(lines) == 52
    assert lines[51] == (
        "120 rows; the first 50 shown. To see them all: --format tsv, or pipe the output."
    )


def test_a_short_table_on_a_terminal_still_counts_its_rows() -> None:
    lines = _rendered([{"a": "1"}], None, terminal=True, columns=("a",)).splitlines()
    assert lines == ["a", "1", "1 row"]


def test_rows_written_in_parts_are_one_table_with_one_50_row_cap() -> None:
    out = io.StringIO()
    stream = RowStream(out, ("a",), format=None, terminal=True)
    stream.write({"a": str(i)} for i in range(30))
    stream.write([])
    stream.write({"a": str(i)} for i in range(30, 60))
    assert stream.close() == 60
    lines = out.getvalue().splitlines()
    assert lines == [
        "a", *(str(i) for i in range(50)),
        "60 rows; the first 50 shown. To see them all: --format tsv, or pipe the output.",
    ]  # fmt: skip
    # one aligned table, however wide a later part's values
    out = io.StringIO()
    stream = RowStream(out, ("a", "b"), format=None, terminal=True)
    stream.write([{"a": "1", "b": "x"}])
    stream.write([{"a": "22222", "b": "y"}])
    stream.close()
    assert out.getvalue().splitlines() == ["a      b", "1      x", "22222  y", "2 rows"]
    piped = io.StringIO()
    stream = RowStream(piped, ("a",), format=None, terminal=False)
    stream.write([{"a": "1"}])
    assert piped.getvalue() == "a\n1\n"  # through a pipe, a part prints as it is written
    stream.write([{"a": "2"}])
    assert stream.close() == 2 and piped.getvalue() == "a\n1\n2\n"
    empty = io.StringIO()
    assert RowStream(empty, ("a",), format="tsv", terminal=False).close() == 0
    assert empty.getvalue() == "a\n"


def test_through_a_pipe_every_row_is_tsv() -> None:
    rows = [{"a": str(i)} for i in range(120)]
    lines = _rendered(rows, None, terminal=False, columns=("a",)).splitlines()
    assert lines == ["a", *(str(i) for i in range(120))]


def test_format_overrides_the_terminal_check() -> None:
    rows = [{"a": str(i)} for i in range(60)]
    assert _rendered(rows, "tsv", terminal=True, columns=("a",)).splitlines()[-1] == "59"
    table = _rendered(rows, "table", terminal=False, columns=("a",)).splitlines()
    assert len(table) == 61 and table[-1] == "59"


def test_a_record_prints_one_field_per_line_or_one_json_object() -> None:
    record = {"kind": "gwas", "tiers": [5e-08, 0.0005], "rho": False, "clumps": None,
              "form": {"alleles": "ref_alt"}}
    out = io.StringIO()
    render_record(out, record, format="tsv", terminal=False)
    assert out.getvalue().splitlines() == [
        "kind\tgwas", "tiers\t5e-08 0.0005", "rho\tfalse", "clumps\tNA",
        'form\t{"alleles": "ref_alt"}',
    ]
    out = io.StringIO()
    render_record(out, record, format=None, terminal=True)
    assert out.getvalue().splitlines()[1] == "tiers   5e-08 0.0005"
    out = io.StringIO()
    render_record(out, {**record, "t": math.nan}, format="json", terminal=True)
    assert out.getvalue().count("\n") == 1
    assert json.loads(out.getvalue()) == {**record, "t": None}


def test_misses_and_aliases_go_to_stderr_as_lines_or_as_json() -> None:
    from ogquery.cpra_query import RsidAlias, VariantMiss
    from ogquery.format import CpraNormalForm

    form = CpraNormalForm(alleles="ref_alt", signed_for="alt", indels="left_aligned",
                          sequence=None)
    miss = VariantMiss("1:100:G:A", "OGS-00009", "swapped_alleles", "1:100:A:G", 7, form)
    alias = RsidAlias("rs10", "rs20", "OGS-00009")
    err = io.StringIO()
    write_diagnostics(err, [miss], [alias], format="tsv")
    assert err.getvalue().splitlines() == [
        "ogquery: miss: identifier=1:100:G:A release_id=OGS-00009 reason=swapped_alleles "
        "cpra=1:100:A:G variant_index=7 cpra_normal_form=(alleles=ref_alt, signed_for=alt, "
        "indels=left_aligned, no recorded sequence)",
        "ogquery: rsid merged: identifier=rs10 rsid=rs20 release_id=OGS-00009",
    ]
    err = io.StringIO()
    write_diagnostics(err, [miss], [alias], format="json")
    assert [json.loads(line) for line in err.getvalue().splitlines()] == [
        {"diagnostic": "miss", "identifier": "1:100:G:A", "release_id": "OGS-00009",
         "reason": "swapped_alleles", "cpra": "1:100:A:G", "variant_index": 7},
        {"diagnostic": "rsid_alias", "identifier": "rs10", "rsid": "rs20",
         "release_id": "OGS-00009"},
    ]


def test_na_is_the_literal_na() -> None:
    assert NA == "NA"


def test_a_p_without_log10_p_is_refused_not_printed_as_a_float() -> None:
    with pytest.raises(ValueError, match="no log10_p"):
        _rendered([{"cpra": "1:100:A:G", "p": 0.0}], "tsv", terminal=False)


@pytest.mark.parametrize("log10_p", [None, math.nan])
def test_a_p_whose_log10_p_is_absent_is_refused_not_printed_na(log10_p: float | None) -> None:
    with pytest.raises(ValueError, match="no log10_p"):
        _rendered([{"cpra": "1:100:A:G", "p": 0.03, "log10_p": log10_p}], "tsv", terminal=False)


def test_an_infinite_z_s_row_is_json_with_the_text_the_table_prints() -> None:
    row = {"cpra": "1:100:A:G", "z": math.inf, "beta": -math.inf, "log10_p": -math.inf}
    tsv = dict(zip(HEADER.split("\t"),
                   _rendered([row], "tsv", terminal=False).splitlines()[1].split("\t"),
                   strict=True))  # fmt: skip
    assert (tsv["z"], tsv["beta"], tsv["p"], tsv["log10_p"]) == ("inf", "-inf", "0e+00", "-inf")
    found = json.loads(_rendered([row], "json", terminal=False))
    assert (found["z"], found["beta"], found["p"], found["log10_p"]) == (
        "inf", "-inf", "0e+00", "-inf"
    )


def test_a_bug_under_json_is_one_json_object() -> None:
    err = io.StringIO()
    write_error(err, "a bug: KeyError", format="json", error="bug")
    assert json.loads(err.getvalue()) == {"error": "bug", "message": "a bug: KeyError"}
    assert INTERNAL_ERROR == 70
