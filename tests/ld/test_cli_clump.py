"""`ogquery ld clump STORE IN.tsv OUT_PREFIX`: a list of hits clumped against an LD Store, with
absent and unclumped hits and their reasons as outputs of their own (opengwas/ogquery#43).

Every expectation is `LDStore.clump`'s answer for the same keys, read in the same test: the
command line derives nothing of its own. Its one declared step is reading the input: a
chromosome normalised (`normalise_chromosome`), alleles upper-cased, and an allele order the
store refuses as the other spelling of a variant it spells (`ReversedSnv`, `ReferenceFirstIndel`)
replaced by the spelling the refusal names. Each change is recorded on the hit's output row.
"""

from __future__ import annotations

import csv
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
from ogquery.stats import p_values_from_z

R2, KB = 0.01, 3000
#: The signs the clumping is compared at: p1 lets the strongest hits lead, p2 lets more join.
P1, P2 = 1e-3, 1e-2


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


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _outputs(prefix: Path) -> dict[str, list[dict[str, str]]]:
    return {
        name: _read(Path(f"{prefix}.{name}.tsv"))
        for name in ("leads", "clumped", "absent", "unclumped")
    }


def _run(store: Path, hits: Path, prefix: Path, *extra: str) -> int:
    return main(["ld", "clump", str(store), str(hits), str(prefix), *extra])


def _clump_args(*extra: str) -> list[str]:
    return ["--r2", str(R2), "--kb", str(KB), *extra]


def _assert_equal_to_library(
    out: dict[str, list[dict[str, str]]],
    got: ogquery.ld.Clumps,
    signed_for: int = 2,
    key: str = "alid",
) -> None:
    """The leads and clumped files say what `got` says, key for key and r for r; their key column
    is named by the store's form, `alid` or `cpra`."""
    assert [row[key] for row in out["leads"]] == got.leads().tolist()
    clumped = out["clumped"]
    assert [row[key] for row in clumped] == got.alid.tolist()
    assert [row["lead"] for row in clumped] == got.lead.tolist()
    assert [float(row["r_with_lead"]) for row in clumped] == got.r.tolist()
    assert [float(row["score"]) for row in clumped] == got.score.tolist()
    assert [row["is_lead"] for row in clumped] == [
        str(int(a == lead)) for a, lead in zip(got.alid, got.lead, strict=True)
    ]
    assert [row["signed_for"] for row in clumped] == [
        str(a).split(":")[signed_for] for a in got.alid
    ]
    assert [row["lead_signed_for"] for row in clumped] == [
        str(a).split(":")[signed_for] for a in got.lead
    ]
    sizes = {lead: int((got.lead == lead).sum()) for lead in got.leads().tolist()}
    assert {row[key]: int(row["n_in_clump"]) for row in out["leads"]} == sizes


def test_the_outputs_are_ldstore_clump_s_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits()
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    prefix = tmp_path / "out"
    assert _run(TEST_STORE, hits, prefix, *_clump_args()) == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, np.abs(z), r2=R2, kb=KB)
    out = _outputs(prefix)
    _assert_equal_to_library(out, got)
    assert out["absent"] == [] and out["unclumped"] == []
    assert {row["input_key"] for row in out["clumped"]} == set(keys)
    assert all(row["normalised"] == "" for row in out["clumped"])
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    for name, count in (
        ("leads", len(got.leads())),
        ("clumped", len(got)),
        ("absent", 0),
        ("unclumped", 0),
    ):
        said = "not clumped" if name == "unclumped" else name
        assert f"{count} {said} in {prefix}.{name}.tsv" in err


def test_without_z_minus_log10_p_ranks(tmp_path: Path) -> None:
    keys, _, p = _hits()
    rows = [[k, repr(float(v))] for k, v in zip(keys, p, strict=True)]
    hits = _write(tmp_path / "hits.tsv", ["alid", "p"], rows)
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, [-math.log10(v) for v in p], r2=R2, kb=KB)
    _assert_equal_to_library(_outputs(tmp_path / "out"), got)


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


def test_normalised_keys_are_recorded_and_name_the_allele_r_is_signed_for(tmp_path: Path) -> None:
    keys, z, p = _hits()
    stored = [k for k, _ in NORMALISED.values()]
    assert set(stored) <= set(keys), "each normalised key must name a Test Store variant"
    given = {k: written for written, (k, _) in NORMALISED.items()}
    as_written = [given.get(k, k) for k in keys]
    hits = _input(tmp_path / "hits.tsv", as_written, z, p)
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(keys, np.abs(z), r2=R2, kb=KB)
    out = _outputs(tmp_path / "out")
    _assert_equal_to_library(out, got)
    by_key = {row["alid"]: row for row in out["clumped"]}
    for written, (key, changed) in NORMALISED.items():
        row = by_key[key]
        assert (row["input_key"], row["normalised"]) == (written, changed)
    # A reversed key names the allele the store signs r for, the stored A1, not its own first.
    assert by_key["21:14899559:A:C"]["signed_for"] == "A"
    assert by_key["21:30694908:C:CA"]["signed_for"] == "C"
    unchanged = [row for row in out["clumped"] if row["alid"] not in given]
    assert all(row["input_key"] == row["alid"] and row["normalised"] == "" for row in unchanged)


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
    tmp_path: Path,
) -> None:
    keys, z, p = _hits()
    extra = list(UNHELD)
    hits = _input(
        tmp_path / "hits.tsv",
        [*keys, *extra],
        np.concatenate([z, np.full(len(extra), 9.0)]),
        np.concatenate([p, np.full(len(extra), 1e-19)]),
    )
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump([*keys, "21:1:A:T"], [*np.abs(z), 9.0], r2=R2, kb=KB)
    out = _outputs(tmp_path / "out")
    _assert_equal_to_library(out, got)
    assert {row["input_key"]: row["reason"] for row in out["absent"]} == UNHELD
    by_input = {row["input_key"]: row for row in out["absent"]}
    assert by_input["23:15000000:A:C"]["normalised"] == "chromosome_23_as_X"
    assert by_input["21:1:A:T"]["alid"] == "21:1:A:T"
    assert out["unclumped"] == []


def test_with_p1_and_p2_above_p2_and_unled_hits_are_unclumped_never_absent(tmp_path: Path) -> None:
    keys, z, p = _hits()
    hits = _input(tmp_path / "hits.tsv", [*keys, "21:1:A:T"], np.append(z, 1.0), np.append(p, 0.5))
    prefix = tmp_path / "out"
    assert _run(TEST_STORE, hits, prefix, *_clump_args("--p1", str(P1), "--p2", str(P2))) == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.clump(
            [*keys, "21:1:A:T"], np.abs(np.append(z, 1.0)), r2=R2, kb=KB,
            p=np.append(p, 0.5), p1=P1, p2=P2,
        )  # fmt: skip
    assert got.above_p2 and got.unled, "the Test Store must give both for this to mean anything"
    out = _outputs(prefix)
    _assert_equal_to_library(out, got)
    reasons = {row["alid"]: row["reason"] for row in out["unclumped"]}
    assert reasons == {
        **{key: "above_p2" for key in got.above_p2},
        **{key: "unled" for key in got.unled},
    }
    assert [row["alid"] for row in out["absent"]] == ["21:1:A:T"]


def test_without_p1_and_p2_every_present_hit_is_clumped_whatever_its_p(tmp_path: Path) -> None:
    keys, z, _ = _hits()
    hits = _input(tmp_path / "hits.tsv", keys, z, np.full(len(keys), 0.9))
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 0
    out = _outputs(tmp_path / "out")
    assert len(out["clumped"]) == len(keys) and out["unclumped"] == []


def test_p1_without_p2_is_the_library_s_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args("--p1", "1e-3")) == 3
    assert "p2 missing" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["--r2", "--kb"])
def test_r2_and_kb_are_required(tmp_path: Path, missing: str) -> None:
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    given = {"--r2": str(R2), "--kb": str(KB)}
    del given[missing]
    with pytest.raises(SystemExit) as exited:
        _run(TEST_STORE, hits, tmp_path / "out", *[x for kv in given.items() for x in kv])
    assert exited.value.code == 2


def test_a_store_limit_refuses_r2_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, z, p = _hits(5)
    hits = _input(tmp_path / "hits.tsv", keys, z, p)
    assert _run(TEST_STORE, hits, tmp_path / "out", "--r2", "0.001", "--kb", str(KB)) == 3
    assert "0.01" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("header", "row", "named"),
    [
        (["alid", "z"], ["21:14000167:A:T", "1.0"], "no p column"),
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
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 3
    assert named in capsys.readouterr().err
    assert not Path(f"{tmp_path / 'out'}.leads.tsv").exists()


def test_a_missing_input_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(TEST_STORE, tmp_path / "none.tsv", tmp_path / "out", *_clump_args()) == 3
    assert "none.tsv" in capsys.readouterr().err


def _cpras(keys: list[str]) -> list[str]:
    """Each Test Panel variant's CPRA, as the CPRA store holds it (`test_cpra_store._cpras`), by
    its sorted ALID."""
    known = test_cpra_store._cpras()
    by_alid = {
        sorted_identity(chrom, position, ref, alt).alid: cpra
        for (chrom, position, _), (cpra, ref, alt) in known.items()
    }
    return [by_alid[k] for k in keys]


def test_a_cpra_store_is_asked_by_cpra_and_names_alt_as_signed_for(tmp_path: Path) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, z, p = _hits()
    cpras = _cpras(keys)
    reversed_one = next(i for i, c in enumerate(cpras) if len(c.split(":")[2]) == 1)
    chrom, pos, ref, alt = cpras[reversed_one].split(":")
    written = list(cpras)
    written[reversed_one] = f"chr{chrom}:{pos}:{alt}:{ref}".lower()
    hits = _input(tmp_path / "hits.tsv", written, z, p, column="cpra")
    assert _run(store_path, hits, tmp_path / "out", *_clump_args()) == 0
    with ogquery.ld.open(store_path) as store:
        got = store.clump(cpras, np.abs(z), r2=R2, kb=KB)
    out = _outputs(tmp_path / "out")
    _assert_equal_to_library(out, got, signed_for=3, key="cpra")
    row = next(r for r in out["clumped"] if r["cpra"] == cpras[reversed_one])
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
    assert _run(store_path, hits, tmp_path / "out", *_clump_args()) == 3
    err = capsys.readouterr().err
    assert "line 5" in err and "line 6" in err and "not a normal CPRA" in err
    assert not Path(f"{tmp_path / 'out'}.leads.tsv").exists()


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
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 3
    assert named in capsys.readouterr().err


def test_two_lines_naming_one_unheld_variant_are_each_absent(tmp_path: Path) -> None:
    keys, z, p = _hits()
    unheld = ["chr23:15000000:a:c", "X:15000000:A:C", "chr27:100:a:g", "27:100:A:G"]
    hits = _input(
        tmp_path / "hits.tsv",
        [*keys, *unheld],
        np.concatenate([z, np.full(len(unheld), 9.0)]),
        np.concatenate([p, np.full(len(unheld), 1e-19)]),
    )
    assert _run(TEST_STORE, hits, tmp_path / "out", *_clump_args()) == 0
    absent = [
        (row["input_key"], row["alid"], row["reason"], row["normalised"])
        for row in _outputs(tmp_path / "out")["absent"]
    ]
    assert absent == [
        (
            "chr23:15000000:a:c",
            "X:15000000:A:C",
            "chromosome_X_not_in_store",
            "chromosome_chr23_as_X,alleles_upper_cased",
        ),
        ("X:15000000:A:C", "X:15000000:A:C", "chromosome_X_not_in_store", ""),
        (
            "chr27:100:a:g",
            "27:100:A:G",
            "chromosome_27_unsupported",
            "chromosome_chr27_as_27,alleles_upper_cased",
        ),
        ("27:100:A:G", "27:100:A:G", "chromosome_27_unsupported", ""),
    ]


def test_every_refused_line_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, z, p = _hits(25)
    not_normal = []
    for cpra in _cpras(keys):
        chrom, pos, ref, alt = cpra.split(":")
        not_normal.append(f"{chrom}:{pos}:{ref}C:{alt}C")
    hits = _input(tmp_path / "hits.tsv", not_normal, z, p, column="cpra")
    assert _run(store_path, hits, tmp_path / "out", *_clump_args()) == 3
    named = re.search(r"on lines ([0-9, ]+):", capsys.readouterr().err)
    assert named is not None
    assert [int(n) for n in named.group(1).split(", ")] == list(range(2, 27))
