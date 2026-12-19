"""`ogquery clump -s STORE FILE`: a list of hits clumped against an LD Store (opengwas/ogquery#43,
#49; ADR 0005, decision 24).

Every expectation is `LDStore.clump`'s answer for the same keys, read in the same test: the command
line derives nothing of its own. Its one declared step is reading the input: a chromosome
normalised (`normalise_chromosome`), alleles upper-cased, and an allele order the store refuses as
the other spelling of a variant it spells (`ReversedSnv`, `ReferenceFirstIndel`) replaced by the
spelling the refusal names. Each change is recorded on the hit's row.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import test_cpra_store
from spelling import sorted_identity
from store_copies import TEST_STORE
from support import alids, panel_data, passing_rows
from test_cpra_store import cpra_store

import ogquery.ld
from ogquery.cli import main
from ogquery.cli.ldinputs import parse_window
from ogquery.render import ASSOCIATION_COLUMNS
from ogquery.stats import p_values_from_z

R2, KB = 0.01, 3000
#: p1 = p2 = 1 lets every hit with a p below 1 lead and join: the clumping is then compared on
#: what the store answers, not on which hits are significant.
OPEN = ("--p1", "1", "--p2", "1")
#: The signs the clumping is compared at: p1 lets the strongest hits lead, p2 lets more join.
P1, P2 = 1e-3, 1e-2
#: `clump`'s header, for a sorted store.
HEADER = [
    "alid", "input_key", "p", "score", "status", "lead", "r_with_lead", "signed_for",
    "lead_signed_for", "reason", "normalised",
]  # fmt: skip


def _hits(n: int | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The Test Store's variants' sorted ALIDs, z and p, in Test Panel order (the first `n`)."""
    rows = passing_rows()[:n]
    z = panel_data().gwas().z[rows]
    return alids(rows), z, p_values_from_z(z)


def _write(path: Path, header: list[str], rows: Sequence[Sequence[object]]) -> Path:
    lines = ["\t".join(header), *("\t".join(str(v) for v in row) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _input(path: Path, keys: list[str], z: np.ndarray, p: np.ndarray, column: str = "alid") -> Path:
    rows = [[k, repr(float(zi)), repr(float(pi))] for k, zi, pi in zip(keys, z, p, strict=True)]
    return _write(path, [column, "z", "p"], rows)


def _clump(
    capsys: pytest.CaptureFixture[str], store: Path, hits: Path | str, *extra: str
) -> tuple[int, list[dict[str, str]], str]:
    """The exit code, the rows printed (through a pipe, so TSV) and stderr."""
    status = main(["clump", "-s", str(store), str(hits), "--r2", str(R2), "--window", f"{KB}kb",
                   *extra])  # fmt: skip
    out = capsys.readouterr()
    return status, list(csv.DictReader(io.StringIO(out.out), delimiter="\t")), out.err


def _assert_equal_to_library(
    rows: list[dict[str, str]], got: ogquery.ld.Clumps, signed_for: int = 2, key: str = "alid"
) -> None:
    """The rows say what `got` says, hit for hit: the leads, each clumped hit's lead and r, and
    the allele each r is signed for. The key column is named by the store's form."""
    held = [row for row in rows if row["status"] in ("lead", "clumped")]
    assert sorted(row[key] for row in held) == sorted(got.alid.tolist())
    by_key = {row[key]: row for row in held}
    for alid, lead, r, score in zip(got.alid, got.lead, got.r, got.score, strict=True):
        row = by_key[alid]
        assert row["lead"] == lead
        assert float(row["r_with_lead"]) == r
        assert float(row["score"]) == score
        assert row["status"] == ("lead" if alid == lead else "clumped")
        assert row["signed_for"] == str(alid).split(":")[signed_for]
        assert row["lead_signed_for"] == str(lead).split(":")[signed_for]
    assert {row[key] for row in rows if row["status"] == "lead"} == set(got.leads().tolist())


def test_the_rows_are_ldstore_clump_s_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits()
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    status, rows, err = _clump(capsys, TEST_STORE, hits, *OPEN)
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, np.abs(z), r2=R2, kb=KB, p=p, p1=1, p2=1)
    _assert_equal_to_library(rows, got)
    assert [row["input_key"] for row in rows] == keys, "one row per hit, in input order"
    assert {row["status"] for row in rows} == {"lead", "clumped"}
    assert all(row["reason"] == "NA" and row["normalised"] == "NA" for row in rows)
    n_leads = len(got.leads())
    assert err.strip().splitlines() == [
        f"ogquery clump: {n_leads} leads, {len(got) - n_leads} clumped, 0 below_p2, 0 unled, "
        "0 absent; 0 keys normalised"
    ]


def test_the_header_is_pinned(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert main(["clump", "-s", str(TEST_STORE), str(hits), "--r2", "0.03", *OPEN]) == 0
    assert capsys.readouterr().out.splitlines()[0].split("\t") == HEADER


def test_without_z_minus_log10_p_ranks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys, _, p = _hits()
    hits = _write(
        tmp_path / "hits.tsv",
        ["alid", "p"],
        [[k, repr(float(v))] for k, v in zip(keys, p, strict=True)],
    )
    status, rows, _ = _clump(capsys, TEST_STORE, hits, *OPEN)
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, [-math.log10(v) for v in p], r2=R2, kb=KB, p=p, p1=1, p2=1)
    _assert_equal_to_library(rows, got)


def test_log10_p_alone_ranks_and_p_is_written_from_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A p below a double's range reads as 0, and would be refused as unrankable: log10_p ranks."""
    keys, _, p = _hits()
    log10_p = np.log10(p)
    log10_p[0] = -412.5  # 10**-412.5 is 0.0 as a double
    hits = _write(tmp_path / "hits.tsv", ["alid", "log10_p"],
                  [[k, repr(float(v))] for k, v in zip(keys, log10_p, strict=True)])  # fmt: skip
    status, rows, _ = _clump(capsys, TEST_STORE, hits, *OPEN)
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, -log10_p, r2=R2, kb=KB, p=10.0**log10_p, p1=1, p2=1)
    _assert_equal_to_library(rows, got)
    assert rows[0]["p"] == "3.16228e-413"


def test_a_top_hits_table_is_read_from_stdin_as_it_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows in the association schema, as `top-hits --unclumped` prints them, with a cpra column:
    z ranks, and the columns after it are never read."""
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, z, p = _hits()
    cpras = _cpras(keys)
    lines = [
        "\t".join([*ASSOCIATION_COLUMNS, "lead_cpra", "r_with_lead", "n_in_clump", "ld_store"])
    ]
    for cpra, zi, pi in zip(cpras, z, p, strict=True):
        cells = dict.fromkeys(ASSOCIATION_COLUMNS, "NA") | {
            "cpra": cpra, "z": repr(float(zi)), "p": repr(float(pi)),
            "log10_p": repr(math.log10(float(pi))),
        }  # fmt: skip
        lines.append("\t".join([*cells.values(), cpra, "1.0", "3", "OGL-00006"]))
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(lines) + "\n"))
    status, rows, _ = _clump(capsys, store_path, "-", *OPEN)
    assert status == 0
    with ogquery.ld.open(store_path) as store:
        got = store.clump(cpras, np.abs(z), r2=R2, kb=KB, p=p, p1=1, p2=1)
    _assert_equal_to_library(rows, got, signed_for=3, key="cpra")


#: Keys as people write them, each with the key the store is asked by and what changed. The
#: reversed SNV and the reference-first indel take the spelling the store's refusal names.
NORMALISED = {
    "chr21:14300055:A:G": ("21:14300055:A:G", "chromosome_chr21_as_21"),
    "21:14600502:a:g": ("21:14600502:A:G", "alleles_upper_cased"),
    "21:14899559:C:A": ("21:14899559:A:C", "alleles_in_store_order"),
    "21:30694908:CA:C": ("21:30694908:C:CA", "alleles_in_store_order"),
    "Chr21:15199956:g:A": (
        "21:15199956:A:G",
        "chromosome_Chr21_as_21,alleles_upper_cased,alleles_in_store_order",
    ),
}


def test_normalised_keys_are_recorded_and_name_the_allele_r_is_signed_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits()
    stored = [k for k, _ in NORMALISED.values()]
    assert set(stored) <= set(keys), "each normalised key must name a Test Store variant"
    given = {k: written for written, (k, _) in NORMALISED.items()}
    hits = _input(tmp_path / "hits.tsv", [given.get(k, k) for k in keys], z, p)
    status, rows, err = _clump(capsys, TEST_STORE, hits, *OPEN)
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, np.abs(z), r2=R2, kb=KB, p=p, p1=1, p2=1)
    _assert_equal_to_library(rows, got)
    by_key = {row["alid"]: row for row in rows}
    for written, (key, changed) in NORMALISED.items():
        assert (by_key[key]["input_key"], by_key[key]["normalised"]) == (written, changed)
    # A reversed key names the allele the store signs r for, the stored A1, not its own first.
    assert by_key["21:14899559:A:C"]["signed_for"] == "A"
    assert by_key["21:30694908:C:CA"]["signed_for"] == "C"
    assert f"{len(NORMALISED)} keys normalised" in err


#: Hits the store cannot hold, and the reason each is absent: the run goes on.
UNHELD = {
    "X:15000000:A:G": "chromosome_X_not_in_store",
    "23:15000000:A:C": "chromosome_X_not_in_store",
    "chrY:2800000:C:T": "chromosome_Y_not_in_store",
    "17_KI270857v1_alt:100:A:G": "chromosome_17_KI270857v1_alt_not_in_store",
    "27:100:A:G": "chromosome_27_unsupported",
    "21:1:A:T": "variant_not_in_store",
}


def test_unheld_contigs_and_unsupported_labels_are_absent_and_the_run_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits()
    extra = list(UNHELD)
    hits = _input(
        tmp_path / "hits.tsv", [*keys, *extra],
        np.concatenate([z, np.full(len(extra), 9.0)]),
        np.concatenate([p, np.full(len(extra), 1e-19)]),
    )  # fmt: skip
    status, rows, err = _clump(capsys, TEST_STORE, hits, *OPEN)
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(
            [*keys, "21:1:A:T"], [*np.abs(z), 9.0], r2=R2, kb=KB, p=[*p, 1e-19], p1=1, p2=1
        )
    _assert_equal_to_library(rows, got)
    absent = {row["input_key"]: row for row in rows if row["status"] == "absent"}
    assert {k: row["reason"] for k, row in absent.items()} == UNHELD
    assert absent["23:15000000:A:C"]["normalised"] == "chromosome_23_as_X"
    assert absent["21:1:A:T"]["alid"] == "21:1:A:T"
    assert all(absent[k]["lead"] == "NA" for k in absent)
    assert f"{len(UNHELD)} absent" in err


def test_below_p2_and_unled_hits_have_their_own_status_never_absent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits()
    hits = _input(tmp_path / "hits.tsv", [*keys, "21:1:A:T"], np.append(z, 1.0), np.append(p, 0.5))
    status, rows, _ = _clump(capsys, TEST_STORE, hits, "--p1", str(P1), "--p2", str(P2))
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(
            [*keys, "21:1:A:T"], np.abs(np.append(z, 1.0)), r2=R2, kb=KB,
            p=np.append(p, 0.5), p1=P1, p2=P2,
        )  # fmt: skip
    assert got.above_p2 and got.unled, "the Test Store must give both for this to mean anything"
    _assert_equal_to_library(rows, got)
    statuses = {row["alid"]: row["status"] for row in rows}
    assert {k for k, s in statuses.items() if s == "below_p2"} == set(got.above_p2)
    assert {k for k, s in statuses.items() if s == "unled"} == set(got.unled)
    assert statuses["21:1:A:T"] == "absent"
    assert {row["lead"] for row in rows if row["status"] in ("below_p2", "unled")} == {"NA"}


def test_the_defaults_are_the_stored_clumps_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """r² = the store's t_far, 8,000 kb, and p1 = p2 = 5e-8."""
    keys, z, _ = _hits()
    p = np.where(np.arange(len(keys)) % 4 == 0, 0.5, 1e-9)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert main(["clump", "-s", str(TEST_STORE), str(hits)]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, np.abs(z), r2=store.t_far, kb=8000, p=p, p1=5e-8, p2=5e-8)
    assert got.above_p2 and len(got)
    _assert_equal_to_library(rows, got)
    assert {row["alid"] for row in rows if row["status"] == "below_p2"} == set(got.above_p2)


@pytest.mark.parametrize("window", ["500", "500 kb", "kb", "5gb", "1e3kb", ""])
def test_a_window_with_no_unit_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], window: str
) -> None:
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert main(["clump", "-s", str(TEST_STORE), str(hits), "--window", window]) == 2
    err = capsys.readouterr()
    assert "kb or mb" in err.err and err.out == ""


def test_a_window_is_read_in_kb_or_mb() -> None:
    assert [parse_window(t) for t in ("500kb", "8mb", "1.5MB", "250KB")] == [500, 8000, 1500, 250]


def test_a_setting_the_store_cannot_answer_is_refused_naming_its_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert main(["clump", "-s", str(TEST_STORE), str(hits), "--r2", "0.001"]) == 3
    assert "t_far=0.027" in capsys.readouterr().err
    assert main(["clump", "-s", str(TEST_STORE), str(hits), "--window", "20mb"]) == 3
    assert "10,000,000 bp" in capsys.readouterr().err


def test_p1_without_p2_still_leaves_the_hits_above_p2_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """p2 defaults to 5e-8, so a p1 above it is the library's refusal: p2 must be at least p1."""
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert _clump(capsys, TEST_STORE, hits, "--p1", "1e-3")[0] == 3


def test_every_hit_absent_exits_1_with_its_rows_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hits = _write(tmp_path / "hits.tsv", ["alid", "z", "p"],
                  [["21:1:A:T", "5", "1e-9"], ["X:15000000:A:G", "5", "1e-9"]])  # fmt: skip
    status, rows, err = _clump(capsys, TEST_STORE, hits)
    assert status == 1
    assert [row["status"] for row in rows] == ["absent", "absent"]
    assert "2 absent" in err


@pytest.mark.parametrize(
    ("header", "row", "named"),
    [
        (["alid", "z"], ["21:14000167:A:T", "1.0"], "no p or log10_p column"),
        (["key", "p"], ["21:14000167:A:T", "0.1"], "alid or cpra"),
        (["alid", "cpra", "p"], ["21:14000167:A:T", "21:14000167:A:T", "0.1"], "alid or cpra"),
        (["alid", "p"], ["21:14000167:A:T", "0"], "line 3: p is 0"),
        (["alid", "p"], ["21:14000167:A:T", "nan"], "line 3, column p"),
        (["alid", "p"], ["21:14000167:A:T", "abc"], "line 3, column p"),
        (["alid", "p"], ["21:14000167:A:T", "1.5"], "line 3, column p"),
        (["alid", "p"], ["21:14000167:A:T", ""], "line 3, column p"),
        (["alid", "z", "p"], ["21:14000167:A:T", "nan", "0.1"], "line 3, column z"),
        (["alid", "z", "p"], ["21:14000167:A:T", "inf", "0.1"], "line 3, column z"),
        (["alid", "p"], ["21:14000167:A", "0.1"], "line 3, column alid"),
        (["alid", "p"], ["21:014000167:A:T", "0.1"], "line 3, column alid"),
        (["alid", "p"], ["21:14000167:A:N", "0.1"], "line 3, column alid"),
        (["alid", "p"], [":14000167:A:T", "0.1"], "line 3, column alid"),
        (["alid", "p"], ["21:14000167:A: T", "0.1"], "line 3, column alid"),
        (["alid", "p"], ["21:14000167:T:A", "0.1"], "lines 2 and 3"),
        (["alid", "p"], ["21:2147483648:A:T", "0.1"], "line 3, column alid"),
        (["alid", "alid", "p"], ["21:14000167:A:T", "21:1:A:C", "0.1"], "column alid twice"),
        (["alid", "p", "p"], ["21:14000167:A:T", "0.1", "0.2"], "column p twice"),
        (["alid", "z", "z", "p"], ["21:14000167:A:T", "1", "2", "0.1"], "column z twice"),
    ],
)
def test_bad_input_exits_3_naming_its_line_and_column(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    header: list[str],
    row: list[str],
    named: str,
) -> None:
    first = ["21:14000167:A:T", "1.0", "0.1"] if "z" in header else ["21:14000167:A:T", "0.1"]
    if "cpra" in header and "alid" in header:
        first = ["21:14000167:A:T", "21:14000167:A:T", "0.1"]
    if header[0] == "key" or header == ["alid", "z"] or len(set(header)) < len(header):
        first = row
    hits = _write(tmp_path / "hits.tsv", header, [first, row])
    status, rows, err = _clump(capsys, TEST_STORE, hits)
    assert status == 3 and rows == [] and named in err


def test_a_missing_input_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status, rows, err = _clump(capsys, TEST_STORE, tmp_path / "none.tsv")
    assert status == 3 and rows == [] and "none.tsv" in err


def _cpras(keys: list[str]) -> list[str]:
    """Each Test Panel variant's CPRA, as the CPRA store holds it (`test_cpra_store._cpras`), by
    its sorted ALID."""
    known = test_cpra_store._cpras()
    by_alid = {
        sorted_identity(chrom, position, ref, alt).alid: cpra
        for (chrom, position, _), (cpra, ref, alt) in known.items()
    }
    return [by_alid[k] for k in keys]


def test_a_cpra_store_is_asked_by_cpra_and_names_alt_as_signed_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, z, p = _hits()
    cpras = _cpras(keys)
    reversed_one = next(i for i, c in enumerate(cpras) if len(c.split(":")[2]) == 1)
    chrom, pos, ref, alt = cpras[reversed_one].split(":")
    written = list(cpras)
    written[reversed_one] = f"chr{chrom}:{pos}:{alt}:{ref}".lower()
    hits = _input(tmp_path / "hits.tsv", written, z, p, column="cpra")
    status, rows, _ = _clump(capsys, store_path, hits, *OPEN)
    assert status == 0
    with ogquery.ld.open(store_path) as store:
        got = store.clump(cpras, np.abs(z), r2=R2, kb=KB, p=p, p1=1, p2=1)
    _assert_equal_to_library(rows, got, signed_for=3, key="cpra")
    assert rows[0].keys() == {*HEADER} - {"alid"} | {"cpra"}
    row = next(r for r in rows if r["cpra"] == cpras[reversed_one])
    assert row["input_key"] == written[reversed_one]
    assert row["normalised"] == (
        f"chromosome_chr{chrom}_as_{chrom},alleles_upper_cased,alleles_in_store_order"
    )
    assert row["signed_for"] == alt


def test_a_cpra_store_s_other_refusals_stop_the_run_naming_each_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, z, p = _hits(10)
    cpras = _cpras(keys)
    chrom, pos, ref, alt = cpras[3].split(":")
    not_normal = [f"{chrom}:{pos}:{ref}C:{alt}C", f"{chrom}:{pos}:G{ref}:G{alt}"]
    hits = _input(tmp_path / "hits.tsv", [*cpras[:3], *not_normal], z[:5], p[:5], column="cpra")
    status, _, err = _clump(capsys, store_path, hits)
    assert status == 3
    assert "line 5" in err and "line 6" in err and "not a normal CPRA" in err


@pytest.mark.parametrize(
    ("text", "named"),
    [
        # A blank line is a line: the bad p is on line 4.
        ("alid\tp\n21:14000167:A:T\t0.1\n\n21:14300055:A:G\tabc\n", "line 4, column p"),
        # A quoted field may span lines: the bad p is on line 4.
        (
            'alid\tnote\tp\n21:14000167:A:T\t"two\nlines"\t0.1\n21:14300055:A:G\tx\tabc\n',
            "line 4, column p",
        ),
        # A record spanning lines is named by the line it starts on.
        ('alid\tp\tnote\n21:14300055:A:G\toops\t"two\nlines"\n', "line 2, column p"),
    ],
)
def test_a_refused_value_names_its_physical_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, named: str
) -> None:
    hits = tmp_path / "hits.tsv"
    hits.write_text(text, encoding="utf-8")
    status, _, err = _clump(capsys, TEST_STORE, hits)
    assert status == 3 and named in err


def test_two_lines_naming_one_unheld_variant_are_each_absent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits()
    unheld = ["chr23:15000000:a:c", "X:15000000:A:C", "chr27:100:a:g", "27:100:A:G"]
    hits = _input(
        tmp_path / "hits.tsv", [*keys, *unheld],
        np.concatenate([z, np.full(len(unheld), 9.0)]),
        np.concatenate([p, np.full(len(unheld), 1e-19)]),
    )  # fmt: skip
    _, rows, _ = _clump(capsys, TEST_STORE, hits, *OPEN)
    absent = [
        (r["input_key"], r["alid"], r["reason"], r["normalised"])
        for r in rows
        if r["status"] == "absent"
    ]
    assert absent == [
        ("chr23:15000000:a:c", "X:15000000:A:C", "chromosome_X_not_in_store",
         "chromosome_chr23_as_X,alleles_upper_cased"),
        ("X:15000000:A:C", "X:15000000:A:C", "chromosome_X_not_in_store", "NA"),
        ("chr27:100:a:g", "27:100:A:G", "chromosome_27_unsupported",
         "chromosome_chr27_as_27,alleles_upper_cased"),
        ("27:100:A:G", "27:100:A:G", "chromosome_27_unsupported", "NA"),
    ]  # fmt: skip


def test_every_refused_line_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, z, p = _hits(25)
    not_normal = []
    for cpra in _cpras(keys):
        chrom, pos, ref, alt = cpra.split(":")
        not_normal.append(f"{chrom}:{pos}:{ref}C:{alt}C")
    hits = _input(tmp_path / "hits.tsv", not_normal, z, p, column="cpra")
    status, _, err = _clump(capsys, store_path, hits)
    assert status == 3
    named = re.search(r"on lines ([0-9, ]+):", err)
    assert named is not None
    assert [int(n) for n in named.group(1).split(", ")] == list(range(2, 27))


def test_a_hit_whose_printed_p_rounds_across_p1_is_judged_by_log10_p(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """p = 5.00001e-8 prints as `5e-08` at six digits, and 4.99999447e-8 as `4.99999e-08`: the
    rounded text must not decide who may lead; log10_p does."""
    keys, z, _ = _hits(3)
    p = [4.99999447e-8, 5.0000049e-8, 1e-9]  # the first passes 4.999995e-8's p1? no: it is below
    p1 = 4.999993e-8  # above 4.99999447e-8? no: below it, though its text 4.99999e-08 is under p1
    rows = [
        [k, repr(float(zi)), f"{pi:.5e}", repr(math.log10(pi))]
        for k, zi, pi in zip(keys, z, p, strict=True)
    ]
    hits = _write(tmp_path / "hits.tsv", ["alid", "z", "p", "log10_p"], rows)
    status, out, _ = _clump(capsys, TEST_STORE, hits, "--p1", str(p1), "--p2", str(p1))
    assert status == 0
    assert [r["status"] for r in out] == ["below_p2", "below_p2", out[2]["status"]]
    assert out[2]["status"] in ("lead", "clumped")


def test_a_json_run_reports_absent_hits_and_the_counts_as_json_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", [*keys, "21:1:A:T"], np.append(z, 5.0), np.append(p, 1e-9))
    status, _, err = _clump(capsys, TEST_STORE, hits, *OPEN, "--format", "json")
    assert status == 0
    records = [json.loads(line) for line in err.splitlines()]
    assert {
        "diagnostic": "absent",
        "identifier": "21:1:A:T",
        "reason": "variant_not_in_store",
    } in records
    summary = next(r for r in records if r["diagnostic"] == "summary")
    assert summary["absent"] == 1 and summary["command"] == "clump"


def test_the_defaults_are_the_stored_clumps_constants() -> None:
    import ogquery.cli.clump as verb
    from ogquery.top_hits import CLUMPS_KB, CLUMPS_THRESHOLD

    assert (CLUMPS_KB, CLUMPS_THRESHOLD) == (8000, 5e-8)
    parser = verb.add_parser(__import__("argparse").ArgumentParser().add_subparsers())
    defaults = parser.parse_args(["-s", "x", "f"])
    assert (defaults.window, defaults.p1, defaults.p2) == ("8000kb", 5e-8, 5e-8)


def test_hits_of_several_analyses_are_refused_one_analysis_at_a_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same variant hit in two Analyses is two Analyses' hits, not a duplicate key."""
    keys, z, p = _hits(4)
    rows = [
        [k, repr(float(zi)), repr(float(pi)), analysis]
        for analysis in ("a", "b")
        for k, zi, pi in zip(keys, z, p, strict=True)
    ]
    hits = _write(tmp_path / "hits.tsv", ["alid", "z", "p", "analysis_id"], rows)
    status, out, err = _clump(capsys, TEST_STORE, hits, *OPEN)
    assert (status, out) == (3, [])
    assert "clump one Analysis at a time" in err and "top-hits" in err
    assert "both name" not in err
