"""`ogquery ld proxies` and `ld matrix` (opengwas/ogquery#45): each output is `LDStore.proxies` /
`LDStore.matrix`'s answer for the same keys, read in the same test. Reading the input and
reporting what is absent is `ld clump`'s code (`ogquery.ld_clump_cli`), so it is tested once here,
over the three commands.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from store_copies import TEST_STORE
from support import alids, passing_rows
from test_cli_clump import (
    KB,
    NORMALISED,
    R2,
    UNHELD,
    _clump_args,
    _cpras,
    _hits,
    _read,
    _write,
)
from test_cli_clump import _run as _clump_run
from test_cpra_store import cpra_store

import ogquery.ld
from ogquery.cli import main
from ogquery.ld_clump_cli import clump_hits, read_hits

#: The proxies window: the store's far_bp, so each query has proxies.
PROXY_KB = 10_000
#: Above the store's t_far (0.0274), so a window out to far_bp is answered.
PROXY_R2 = 0.03


def _keys_file(path: Path, keys: list[str], column: str = "alid") -> Path:
    return _write(path, [column], [[k] for k in keys])


def _proxies(store: Path, hits: Path, prefix: Path) -> int:
    return main(
        [
            "ld",
            "proxies",
            str(store),
            str(hits),
            str(prefix),
            "--r2",
            str(PROXY_R2),
            "--kb",
            str(PROXY_KB),
        ]
    )


def _matrix(store: Path, hits: Path, prefix: Path) -> int:
    return main(["ld", "matrix", str(store), str(hits), str(prefix)])


def _clump(store: Path, hits: Path, prefix: Path) -> int:
    return _clump_run(store, hits, prefix, *_clump_args())


#: Each command: how it runs, the input it takes (clump needs a p), and its output files.
COMMANDS = {
    "proxies": (_proxies, False, "proxies"),
    "matrix": (_matrix, False, "matrix"),
    "clump": (_clump, True, "clumped"),
}


def _run(command: str, store: Path, path: Path, keys: list[str], column: str = "alid") -> Path:
    """Run `command` on `keys`; its prefix. The input has a p only for `clump`, which needs one."""
    run, ranked, _ = COMMANDS[command]
    if ranked:
        hits = _write(path, [column, "p"], [[k, "0.01"] for k in keys])
    else:
        hits = _keys_file(path, keys, column)
    prefix = path.with_name(f"{command}-out")
    status = run(store, hits, prefix)
    assert status == 0
    return prefix


def test_proxies_are_ldstore_proxies_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys, _, _ = _hits(200)
    hits = _keys_file(tmp_path / "hits.tsv", [*keys, "21:1:A:T"])
    assert _proxies(TEST_STORE, hits, tmp_path / "out") == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.proxies([*keys, "21:1:A:T"], r2=PROXY_R2, kb=PROXY_KB)
    assert len(got) > 0, "the Test Store must give proxies for this to mean anything"
    rows = _read(tmp_path / "out.proxies.tsv")
    assert [r["alid"] for r in rows] == got.query.tolist()
    assert [r["proxy_alid"] for r in rows] == got.proxy.tolist()
    assert [float(r["r"]) for r in rows] == got.r.tolist()
    assert [float(r["r2"]) for r in rows] == got.r2.tolist()
    assert [int(r["distance"]) for r in rows] == got.distance.tolist()
    assert [r["signed_for"] for r in rows] == [q.split(":")[2] for q in got.query]
    assert [r["proxy_signed_for"] for r in rows] == [p.split(":")[2] for p in got.proxy]
    assert [r["input_key"] for r in rows] == got.query.tolist()
    assert all(r["normalised"] == "" for r in rows)
    absent = _read(tmp_path / "out.absent.tsv")
    assert [(r["input_key"], r["alid"], r["reason"]) for r in absent] == [
        ("21:1:A:T", "21:1:A:T", "variant_not_in_store")
    ]
    assert got.absent == ("21:1:A:T",)
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    out = tmp_path / "out"
    assert f"{len(got)} proxies in {out}.proxies.tsv" in err
    assert f"{len(keys)} keys in {out}.keys.tsv" in err
    assert f"1 absent in {out}.absent.tsv" in err


def test_the_matrix_is_ldstore_matrix_answer_nan_unfilled(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = passing_rows()
    keys = alids(rows)[:: max(1, len(rows) // 30)]
    hits = _keys_file(tmp_path / "hits.tsv", [*keys, "21:1:A:T"])
    assert _matrix(TEST_STORE, hits, tmp_path / "out") == 0
    with ogquery.ld.open(TEST_STORE) as store:
        got = store.matrix([*keys, "21:1:A:T"])
    assert got.absent == ("21:1:A:T",)
    with (tmp_path / "out.matrix.tsv").open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle, delimiter="\t"))
    held = got.variants.keys.tolist()
    assert held == keys
    assert table[0][1:] == held and [row[0] for row in table[1:]] == held
    values = [[float(v) for v in row[1:]] for row in table[1:]]
    assert any(math.isnan(v) for row in values for v in row), "the matrix must have unstored pairs"
    for written, stored in zip(values, got.r.tolist(), strict=True):
        assert [repr(v) for v in written] == [repr(v) for v in stored]
    assert [row[1:] for row in table[1:]] == [[repr(v) for v in row] for row in got.r.tolist()]
    assert [r["reason"] for r in _read(tmp_path / "out.absent.tsv")] == ["variant_not_in_store"]
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    out = tmp_path / "out"
    assert f"{len(held)} matrix in {out}.matrix.tsv" in err
    assert f"{len(held)} keys in {out}.keys.tsv" in err
    assert f"1 absent in {out}.absent.tsv" in err


def test_p_and_z_are_ignored_where_present(tmp_path: Path) -> None:
    keys, _, _ = _hits(30)
    plain = _keys_file(tmp_path / "plain.tsv", keys)
    noisy = _write(tmp_path / "noisy.tsv", ["alid", "p", "z"], [[k, "abc", ""] for k in keys])
    for command, run in (("proxies", _proxies), ("matrix", _matrix)):
        assert run(TEST_STORE, plain, tmp_path / f"{command}-a") == 0
        assert run(TEST_STORE, noisy, tmp_path / f"{command}-b") == 0
        a = (tmp_path / f"{command}-a.{command}.tsv").read_bytes()
        assert a == (tmp_path / f"{command}-b.{command}.tsv").read_bytes()


@pytest.mark.parametrize("command", ["proxies", "matrix", "clump"])
def test_normalised_keys_are_recorded_and_unheld_hits_are_absent(
    tmp_path: Path, command: str
) -> None:
    keys, _, _ = _hits()
    given = {k: written for written, (k, _) in NORMALISED.items()}
    written = [given.get(k, k) for k in keys] + list(UNHELD)
    prefix = _run(command, TEST_STORE, tmp_path / "hits.tsv", written)
    absent = {r["input_key"]: r for r in _read(Path(f"{prefix}.absent.tsv"))}
    assert {k: r["reason"] for k, r in absent.items()} == UNHELD
    assert absent["23:15000000:A:C"]["normalised"] == "chromosome_23_as_X"
    assert absent["21:1:A:T"]["alid"] == "21:1:A:T"
    if command == "clump":
        by_key = {r["alid"]: r for r in _read(Path(f"{prefix}.clumped.tsv"))}
    else:
        # Every held key has a keys row, whether or not it has a proxy: its record is there.
        rows = _read(Path(f"{prefix}.keys.tsv"))
        assert [r["alid"] for r in rows] == keys
        assert all(r["signed_for"] == r["alid"].split(":")[2] for r in rows)
        by_key = {r["alid"]: r for r in rows}
    for text, (key, changed) in NORMALISED.items():
        assert (by_key[key]["input_key"], by_key[key]["normalised"]) == (text, changed)
    if command == "matrix":
        with Path(f"{prefix}.matrix.tsv").open(encoding="utf-8") as handle:
            assert handle.readline().rstrip("\n").split("\t")[1:] == keys


def test_a_held_query_with_no_proxy_still_shows_its_normalisation(tmp_path: Path) -> None:
    hits = _keys_file(tmp_path / "hits.tsv", ["21:14899559:C:A"])
    argv = ["ld", "proxies", str(TEST_STORE), str(hits), str(tmp_path / "out")]
    assert main([*argv, "--r2", str(PROXY_R2), "--kb", "0"]) == 0
    assert _read(tmp_path / "out.proxies.tsv") == []
    assert _read(tmp_path / "out.absent.tsv") == []
    (row,) = _read(tmp_path / "out.keys.tsv")
    assert row == {
        "alid": "21:14899559:A:C",
        "input_key": "21:14899559:C:A",
        "signed_for": "A",
        "normalised": "alleles_in_store_order",
    }


@pytest.mark.parametrize("command", ["proxies", "matrix", "clump"])
def test_a_cpra_store_is_asked_by_cpra(tmp_path: Path, command: str) -> None:
    store_path = cpra_store(tmp_path / "cpra.store")
    keys, _, _ = _hits(40)
    cpras = _cpras(keys)
    prefix = _run(command, store_path, tmp_path / "hits.tsv", cpras, column="cpra")
    if command == "matrix":
        with Path(f"{prefix}.matrix.tsv").open(encoding="utf-8") as handle:
            assert handle.readline().rstrip("\n").split("\t") == ["cpra", *cpras]
        rows = _read(Path(f"{prefix}.keys.tsv"))
        assert [r["cpra"] for r in rows] == cpras
        assert all(r["signed_for"] == r["cpra"].split(":")[3] for r in rows)
        return
    keyed = _read(Path(f"{prefix}.keys.tsv")) if command == "proxies" else []
    assert all(r["signed_for"] == r["cpra"].split(":")[3] for r in keyed)
    rows = _read(Path(f"{prefix}.{COMMANDS[command][2]}.tsv"))
    assert rows and "cpra" in rows[0] and "alid" not in rows[0]
    assert all(r["signed_for"] == r["cpra"].split(":")[3] for r in rows)
    if command == "proxies":
        assert all(r["proxy_signed_for"] == r["proxy_cpra"].split(":")[3] for r in rows)


@pytest.mark.parametrize("command", ["proxies", "matrix", "clump"])
@pytest.mark.parametrize(
    ("header", "rows", "named"),
    [
        (["alid", "alid"], [["21:14000167:A:T", "21:1:A:C"]], "column alid twice"),
        (["key"], [["21:14000167:A:T"]], "alid or cpra"),
        (["alid"], [["21:14000167:A:T"], ["21:14000167:A"]], "line 3, column alid"),
        (["alid"], [["21:14000167:A:T"], ["21:14000167:T:A"]], "lines 2 and 3"),
    ],
)
def test_bad_input_exits_2_naming_it_and_writes_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    header: list[str],
    rows: list[list[str]],
    named: str,
) -> None:
    run, ranked, name = COMMANDS[command]
    if ranked:
        header, rows = [*header, "p"], [[*row, "0.1"] for row in rows]
    hits = _write(tmp_path / "hits.tsv", header, rows)
    assert run(TEST_STORE, hits, tmp_path / "out") == 2
    assert named in capsys.readouterr().err
    assert not list(tmp_path.glob("out.*"))


@pytest.mark.parametrize("command", ["proxies", "matrix"])
def test_a_blank_line_is_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    hits = tmp_path / "hits.tsv"
    hits.write_text("alid\n21:14000167:A:T\n\n21:14300055:A\n", encoding="utf-8")
    assert COMMANDS[command][0](TEST_STORE, hits, tmp_path / "out") == 2
    assert "line 4, column alid" in capsys.readouterr().err


def test_proxies_needs_r2_and_kb(tmp_path: Path) -> None:
    hits = _keys_file(tmp_path / "hits.tsv", _hits(5)[0])
    for missing in ("--r2", "--kb"):
        given = {"--r2": str(PROXY_R2), "--kb": str(PROXY_KB)}
        del given[missing]
        with pytest.raises(SystemExit) as exited:
            main(["ld", "proxies", str(TEST_STORE), str(hits), str(tmp_path / "o"),
                  *[x for kv in given.items() for x in kv]])  # fmt: skip
        assert exited.value.code == 2


def test_a_store_limit_refuses_r2_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hits = _keys_file(tmp_path / "hits.tsv", _hits(5)[0])
    argv = ["ld", "proxies", str(TEST_STORE), str(hits), str(tmp_path / "out")]
    assert main([*argv, "--r2", "0.001", "--kb", str(PROXY_KB)]) == 2
    assert "threshold_below_t_far" in capsys.readouterr().err
    assert not list(tmp_path.glob("out.*"))


def test_clump_hits_refuses_unranked_hits_before_writing(tmp_path: Path) -> None:
    keys = _hits(5)[0]
    unheld = ["X:15000000:A:G"]
    hits = read_hits(_keys_file(tmp_path / "hits.tsv", [*keys, *unheld]), ranked=False)
    with ogquery.ld.open(TEST_STORE) as store, pytest.raises(TypeError, match="RankedHit"):
        clump_hits(store, hits, str(tmp_path / "out"), r2=R2, kb=KB, p1=None, p2=None)  # type: ignore[arg-type]
    assert not list(tmp_path.glob("out.*"))
