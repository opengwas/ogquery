"""`ogquery proxies` and `ogquery ld` (opengwas/ogquery#45, #49; ADR 0005, decisions 25 and 26):
each answer is `LDStore.proxies` / `matrix` / `region`'s for the same keys, read in the same test.
Reading the keys and reporting what is absent is `clump`'s code (`ogquery.ld_clump_cli`), tested
once here, over the two commands.
"""

from __future__ import annotations

import csv
import io
import itertools
import math
from pathlib import Path

import pytest
from store_copies import TEST_STORE
from support import alids, passing_rows
from test_cli_clump import NORMALISED, UNHELD, _cpras, _hits, _write
from test_cpra_store import cpra_store

import ogquery.ld
from ogquery.cli import main

#: The proxies window: the store's far_bp, so each query has proxies.
PROXY_ARGS = ("--r2", "0.03", "--window", "10mb")
PROXY_HEADER = [
    "alid", "input_key", "proxy_alid", "r", "r2", "distance", "signed_for", "proxy_signed_for",
    "normalised",
]  # fmt: skip
LD_HEADER = ["a", "b", "r", "a_signed_for", "b_signed_for"]


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, list[dict[str, str]], str]:
    """The exit code, the rows printed (through a pipe, so TSV) and stderr."""
    status = main(list(argv))
    out = capsys.readouterr()
    return status, list(csv.DictReader(io.StringIO(out.out), delimiter="\t")), out.err


def _num(text: str) -> float:
    return math.nan if text == "NA" else float(text)


def test_proxies_are_ldstore_proxies_answer(capsys: pytest.CaptureFixture[str]) -> None:
    keys, _, _ = _hits(200)
    asked = [*keys, "21:1:A:T"]
    status, rows, err = _run(capsys, "proxies", "-s", str(TEST_STORE), *asked, *PROXY_ARGS)
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.proxies(asked, r2=0.03, kb=10_000)
    assert len(got) > 0, "the Test Store must give proxies for this to mean anything"
    assert [r["alid"] for r in rows] == got.query.tolist()
    assert [r["proxy_alid"] for r in rows] == got.proxy.tolist()
    assert [float(r["r"]) for r in rows] == got.r.tolist()
    assert [float(r["r2"]) for r in rows] == got.r2.tolist()
    assert [int(r["distance"]) for r in rows] == got.distance.tolist()
    assert [r["signed_for"] for r in rows] == [q.split(":")[2] for q in got.query]
    assert [r["proxy_signed_for"] for r in rows] == [p.split(":")[2] for p in got.proxy]
    assert [r["input_key"] for r in rows] == got.query.tolist()
    assert all(r["normalised"] == "NA" for r in rows)
    assert got.absent == ("21:1:A:T",)
    lines = err.strip().splitlines()
    assert lines == [
        "ogquery: absent: 21:1:A:T (variant_not_in_store)",
        f"ogquery proxies: {len(got)} proxies of {len(keys)} variants; 1 absent; 0 keys normalised",
    ]


def test_the_proxies_header_is_pinned(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["proxies", "-s", str(TEST_STORE), _hits(1)[0][0], *PROXY_ARGS]) == 0
    assert capsys.readouterr().out.splitlines()[0].split("\t") == PROXY_HEADER


def test_proxies_default_to_the_librarys_r2_and_window(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, object]] = []
    real = ogquery.ld.LDStore.proxies

    def spy(self: ogquery.ld.LDStore, alids: list[str], **kwargs: object) -> object:
        seen.append(kwargs)
        return real(self, alids, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ogquery.ld.LDStore, "proxies", spy)
    key = _hits(1)[0][0]
    assert main(["proxies", "-s", str(TEST_STORE), key]) == 0
    assert main(["proxies", "-s", str(TEST_STORE), key, "--r2", "0.5", "--window", "2mb"]) == 0
    assert seen == [{"r2": 0.8, "kb": 500.0}, {"r2": 0.5, "kb": 2000.0}]


@pytest.mark.parametrize("window", ["500", "10000"])
def test_a_bare_number_window_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], window: str
) -> None:
    assert main(["proxies", "-s", str(TEST_STORE), _hits(1)[0][0], "--window", window]) == 2
    assert "kb or mb" in capsys.readouterr().err


def test_a_setting_the_store_cannot_answer_is_refused_naming_its_limits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = _hits(1)[0][0]
    args = ("proxies", "-s", str(TEST_STORE), key)
    status, rows, err = _run(capsys, *args, "--r2", "0.001", "--window", "10mb")
    assert (status, rows) == (3, []) and "t_far=0.027" in err
    status, rows, err = _run(capsys, *args, "--window", "20mb")
    assert (status, rows) == (3, []) and "10,000,000 bp" in err


def test_variants_come_from_a_file_or_stdin_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys, _, _ = _hits(40)
    _, given, _ = _run(capsys, "proxies", "-s", str(TEST_STORE), *keys, *PROXY_ARGS)
    path = _write(tmp_path / "v.tsv", ["alid", "z"], [[k, "1"] for k in keys])
    args = ("proxies", "-s", str(TEST_STORE), "--variants-from")
    status, from_file, _ = _run(capsys, *args, str(path), "--column", "alid", *PROXY_ARGS)
    assert status == 0 and from_file == given
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(["alid", *keys]) + "\n"))
    status, from_stdin, _ = _run(capsys, *args, "-", "--column", "alid", *PROXY_ARGS)
    assert status == 0 and from_stdin == given


def test_no_variants_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["proxies", "-s", str(TEST_STORE)]) == 2
    assert "name variants" in capsys.readouterr().err


@pytest.mark.parametrize("verb", ["proxies", "ld"])
def test_every_variant_absent_exits_1(capsys: pytest.CaptureFixture[str], verb: str) -> None:
    status, rows, err = _run(capsys, verb, "-s", str(TEST_STORE), "21:1:A:T", "X:15000000:A:G")
    assert (status, rows) == (1, [])
    assert "2 absent" in err


def test_normalised_keys_are_recorded_and_unheld_hits_are_absent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    keys, _, _ = _hits()
    given = {k: written for written, (k, _) in NORMALISED.items()}
    asked = [given.get(k, k) for k in keys] + list(UNHELD)
    status, rows, err = _run(capsys, "proxies", "-s", str(TEST_STORE), *asked, *PROXY_ARGS)
    assert status == 0
    for line in (f"ogquery: absent: {key} ({reason})" for key, reason in UNHELD.items()):
        assert line in err
    by_key = {r["alid"]: r for r in rows}
    seen = [(t, k, c) for t, (k, c) in NORMALISED.items() if k in by_key]
    assert seen, "some normalised key must have a proxy for this to mean anything"
    for text, key, changed in seen:  # a key with no proxy has no row to record it on
        assert (by_key[key]["input_key"], by_key[key]["normalised"]) == (text, changed)
    assert "7 keys normalised" in err  # the five, and unheld 23 (as X) and chrY


def test_a_malformed_key_exits_3_naming_its_place(capsys: pytest.CaptureFixture[str]) -> None:
    status, rows, err = _run(
        capsys, "ld", "-s", str(TEST_STORE), "21:14000167:A:T", "21:14000167:A"
    )
    assert (status, rows) == (3, []) and "variant 2" in err
    status, _, err = _run(
        capsys, "proxies", "-s", str(TEST_STORE), "21:14000167:A:T", "21:14000167:T:A"
    )
    assert status == 3 and "variants 1 and 2" in err


def test_a_cpra_store_is_asked_by_cpra(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    cpras = _cpras(_hits(40)[0])
    status, rows, _ = _run(capsys, "proxies", "-s", str(store_path), *cpras, *PROXY_ARGS)
    assert status == 0 and rows and "cpra" in rows[0] and "alid" not in rows[0]
    assert all(r["signed_for"] == r["cpra"].split(":")[3] for r in rows)
    assert all(r["proxy_signed_for"] == r["proxy_cpra"].split(":")[3] for r in rows)
    status, pairs, _ = _run(capsys, "ld", "-s", str(store_path), *cpras)
    assert status == 0 and {p["a"] for p in pairs} <= set(cpras)
    assert all(p["a_signed_for"] == p["a"].split(":")[3] for p in pairs)


def _keys() -> list[str]:
    rows = passing_rows()
    return alids(rows)[:: max(1, len(rows) // 30)]


def test_ld_is_ldstore_matrix_s_answer_each_pair_once_nan_unfilled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    keys = _keys()
    status, rows, err = _run(capsys, "ld", "-s", str(TEST_STORE), *keys, "21:1:A:T")
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.matrix([*keys, "21:1:A:T"])
    assert got.absent == ("21:1:A:T",)
    held = got.variants.keys.tolist()
    assert held == keys
    pairs = list(itertools.combinations(range(len(held)), 2))
    assert [(r["a"], r["b"]) for r in rows] == [(held[i], held[j]) for i, j in pairs]
    shown = [_num(r["r"]) for r in rows]
    assert any(math.isnan(v) for v in shown), "the matrix must have unstored pairs"
    expected = [got.r[i, j] for i, j in pairs]
    assert [repr(v) for v in shown] == [repr(float(v)) for v in expected]
    assert all(r["a_signed_for"] == r["a"].split(":")[2] for r in rows)
    assert err.strip().splitlines()[-1].startswith(f"ogquery ld: {len(held)} variants")
    assert "ogquery: absent: 21:1:A:T (variant_not_in_store)" in err


def test_the_ld_header_is_pinned(capsys: pytest.CaptureFixture[str]) -> None:
    keys = _keys()[:3]
    assert main(["ld", "-s", str(TEST_STORE), *keys]) == 0
    assert capsys.readouterr().out.splitlines()[0].split("\t") == LD_HEADER


def test_square_is_the_labelled_matrix(capsys: pytest.CaptureFixture[str]) -> None:
    keys = _keys()
    status, rows, _ = _run(capsys, "ld", "-s", str(TEST_STORE), *keys, "--square")
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.matrix(keys)
    assert [r["alid"] for r in rows] == keys
    assert [[repr(_num(r[k])) for k in keys] for r in rows] == [
        [repr(float(v)) for v in row] for row in got.r.tolist()
    ]


def test_a_region_is_ldstore_region_s_answer(capsys: pytest.CaptureFixture[str]) -> None:
    """21:14,000,000-14,600,000 is odd-sized no more: its centre and radius are whole."""
    start, end = 14_000_000, 15_000_000
    centre, radius = (start + end) // 2, (end - start) // 2
    status, rows, _ = _run(
        capsys, "ld", "-s", str(TEST_STORE), "--region", "21:14,000,000-15,000,000"
    )
    assert status == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.region("21", centre, radius)
    held = got.variants.keys.tolist()
    assert len(held) > 2
    pairs = list(itertools.combinations(range(len(held)), 2))
    assert [(r["a"], r["b"]) for r in rows] == [(held[i], held[j]) for i, j in pairs]
    assert [repr(_num(r["r"])) for r in rows] == [repr(float(got.r[i, j])) for i, j in pairs]
    status, square, _ = _run(
        capsys, "ld", "-s", str(TEST_STORE), "--region", f"chr21:{start}-{end}", "--square"
    )
    assert [r["alid"] for r in square] == held


def test_a_region_drops_the_variants_outside_it(capsys: pytest.CaptureFixture[str]) -> None:
    """An even-sized region has no whole centre: the library's radius reaches one bp past it."""
    with ogquery.ld.open(TEST_STORE) as store:
        inside = store.variants_in("21", 14_000_000, 15_000_001)
    assert len(inside) > 2
    first, last = int(inside.position[0]), int(inside.position[-1])
    status, square, _ = _run(
        capsys, "ld", "-s", str(TEST_STORE), "--region", f"21:{first}-{last}", "--square"
    )
    assert status == 0 and [r["alid"] for r in square] == inside.keys.tolist()


def test_a_region_beyond_far_bp_is_refused_by_the_library(
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, rows, err = _run(capsys, "ld", "-s", str(TEST_STORE), "--region", "21:1-30,000,000")
    assert (status, rows) == (3, []) and "10,000,000 bp" in err


def test_variants_and_a_region_are_not_asked_together_or_neither(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["ld", "-s", str(TEST_STORE)]) == 2
    key = _keys()[0]
    assert main(["ld", "-s", str(TEST_STORE), key, "--region", "21:1-100"]) == 2
    assert capsys.readouterr().err.count("name variants, or a --region") == 2


def test_square_names_the_allele_each_r_is_signed_for(capsys: pytest.CaptureFixture[str]) -> None:
    status, rows, _ = _run(
        capsys, "ld", "-s", str(TEST_STORE), "21:14899559:C:A", "21:30694908:CA:C", "--square"
    )
    assert status == 0
    assert [(r["alid"], r["signed_for"]) for r in rows] == [
        ("21:14899559:A:C", "A"),
        ("21:30694908:C:CA", "C"),
    ]
