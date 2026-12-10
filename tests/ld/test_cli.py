"""`ogquery info -s STORE` on an LD Store or a Genotype Store: every limit a request must respect,
and the store's provenance, as the store's own properties give them (opengwas/ogquery#42, #48;
ADR 0005). It was `ogquery ld info STORE`.

Each printed value is compared with the `LDStore` property read in the same test, in TSV, as a
table and in JSON, on the LD Test Store and on the Genotype Test Store. A store with no Partner
Rows has its other limits printed and its `t_partner` NA. A store that cannot be opened, or a
Genotype Store without the `genotype` extra, is refused (exit 3) with its message on stderr.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import socket
import subprocess
import sysconfig
from pathlib import Path
from typing import Any

import pytest
from blocked import without
from genotype_answers import GENOTYPE_STORE
from store_copies import T_PARTNER, TEST_STORE, unpartnered
from test_partner_row_reads import CHROMOSOMES

import ogquery.ld
from ogquery.cli import main
from ogquery.cli.info import NO_PARTNER_ROWS, ld_info
from ogquery.ld.format import InputError
from ogquery.ld.store.reader import PartnerRowsMissing
from ogquery.opening import GENOTYPE_MODULES


def _limits(store: ogquery.ld.LDStore) -> dict[str, Any]:
    """What `ld info` must say of `store` beside its `t_partner`, read from its properties."""
    t_far = store.t_far
    return {
        "t_far": t_far,
        "t_far_of": {c: store.t_far_of(c) for c in store.chromosomes if store.t_far_of(c) != t_far},
        "near_bp": store.near_bp,
        "far_bp": store.far_bp,
        "chromosomes": list(store.chromosomes),
        "cpra_normal_form": dataclasses.asdict(store.cpra_normal_form),
        "provenance": store.provenance,
    }


def _expected(store: ogquery.ld.LDStore) -> dict[str, Any]:
    """What `ld info` must say of a store that holds Partner Rows, read from its properties."""
    return {"t_partner": store.t_partner, **_limits(store)}


def _text(capsys: pytest.CaptureFixture[str], location: str) -> dict[str, str]:
    """`info`'s TSV, a line `field<TAB>value` each, checked to say the same as its table."""
    assert main(["info", "-s", location]) == 0  # not a terminal here: TSV
    out = capsys.readouterr()
    assert out.err == ""
    lines = dict(line.split("\t", 1) for line in out.out.splitlines())
    assert main(["info", "-s", location, "--format", "table"]) == 0
    table = capsys.readouterr().out.splitlines()
    assert [line.split(None, 1) for line in table] == [[k, v] for k, v in lines.items()]
    return lines


def _check_text(lines: dict[str, str], expected: dict[str, Any]) -> None:
    assert lines["kind"] in ("ld_store", "genotype_store")
    if expected["t_partner"] is None:
        assert lines["t_partner"] == "NA"
        assert lines["t_partner_absent"] == NO_PARTNER_ROWS
    else:
        assert float(lines["t_partner"]) == expected["t_partner"]
        assert "t_partner_absent" not in lines
    assert float(lines["t_far"]) == expected["t_far"]
    for key in ("near_bp", "far_bp"):
        assert int(lines[key]) == expected[key]
    assert lines["chromosomes"].split(" ") == expected["chromosomes"]
    assert json.loads(lines["t_far_of"]) == expected["t_far_of"]
    assert json.loads(lines["cpra_normal_form"]) == expected["cpra_normal_form"]
    assert json.loads(lines["provenance"]) == expected["provenance"]


def _json(capsys: pytest.CaptureFixture[str], location: str) -> dict[str, Any]:
    assert main(["info", "-s", location, "--format", "json"]) == 0
    out = capsys.readouterr()
    assert out.err == "" and out.out.count("\n") == 1  # one JSON Lines object
    found: dict[str, Any] = json.loads(out.out)
    assert found.pop("kind") in ("ld_store", "genotype_store")
    return found


def test_ld_info_prints_the_ld_test_store_s_own_limits(capsys: pytest.CaptureFixture[str]) -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        expected = _expected(store)
    assert expected["t_partner"] == T_PARTNER and expected["chromosomes"] == list(CHROMOSOMES)
    _check_text(_text(capsys, str(TEST_STORE)), expected)
    assert _json(capsys, str(TEST_STORE)) == expected


def test_ld_info_prints_the_genotype_test_store_s_own_limits(
    capsys: pytest.CaptureFixture[str], genotype_store: Path
) -> None:
    with ogquery.ld.open(genotype_store) as store:
        expected = _expected(store)
    assert expected["chromosomes"] == list(CHROMOSOMES)
    _check_text(_text(capsys, str(genotype_store)), expected)
    assert _json(capsys, str(genotype_store)) == expected


@pytest.mark.genotype
# A CPRA store, opened beside the sorted Test Stores: opening is not a join, so it warns.
@pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")
def test_ld_info_names_each_chromosome_whose_t_far_differs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from test_genotype_masks import Y_T_FAR, write_store

    location = str(write_store(tmp_path))
    with ogquery.ld.open(location) as store:
        expected = _expected(store)
    assert expected["t_far_of"] == {"Y": Y_T_FAR}
    lines = _text(capsys, location)
    assert json.loads(lines["t_far_of"]) == {"Y": Y_T_FAR}
    _check_text(lines, expected)
    assert _json(capsys, location) == expected


def test_json_maps_nan_to_null(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        info = ld_info(store)
    info["provenance"] = {"nested": [math.nan, 1.0]}
    info["t_far"] = math.nan
    monkeypatch.setattr("ogquery.cli.info.ld_info", lambda store: info)
    found = _json(capsys, str(TEST_STORE))
    assert found["t_far"] is None
    assert found["provenance"] == {"nested": [None, 1.0]}


def test_the_installed_script_runs_info() -> None:
    # The interpreter's scripts directory: beside it on POSIX, its `Scripts` folder on Windows.
    script = shutil.which("ogquery", path=sysconfig.get_path("scripts"))
    assert script is not None, "the `ogquery` entry point is installed with the package"
    done = subprocess.run(
        [script, "info", "-s", str(TEST_STORE), "--format", "json"],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    with ogquery.ld.open(TEST_STORE) as store:
        assert json.loads(done.stdout) == {"kind": "ld_store", **_expected(store)}


def test_a_path_that_holds_no_store_exits_non_zero_naming_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = str(tmp_path / "nothing")
    with pytest.raises(InputError) as raised:
        ogquery.ld.open(missing)
    assert main(["info", "-s", missing]) == 3
    out = capsys.readouterr()
    assert out.out == ""
    assert str(raised.value) in out.err


def test_a_store_without_partner_rows_prints_its_other_limits_and_t_partner_absent(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    location = str(unpartnered(tmp_path / "store"))
    with ogquery.ld.open(location) as store:
        with pytest.raises(PartnerRowsMissing):
            _ = store.t_partner
        expected = {"t_partner": None, "t_partner_absent": NO_PARTNER_ROWS, **_limits(store)}
    assert expected["chromosomes"] == list(CHROMOSOMES)
    _check_text(_text(capsys, location), expected)
    assert _json(capsys, location) == expected


def test_any_other_refusal_of_t_partner_still_exits_non_zero(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(store: object) -> float:
        raise InputError("a refusal that is not the missing Partner Rows")

    monkeypatch.setattr(ogquery.ld.LDStore, "t_partner", property(refused))
    assert main(["info", "-s", str(TEST_STORE)]) == 3
    out = capsys.readouterr()
    assert out.out == ""
    assert "a refusal that is not the missing Partner Rows" in out.err


def _refused_at_open(capsys: pytest.CaptureFixture[str], location: str) -> str:
    """`info`'s stderr for a store it cannot open: exit 3, nothing on stdout, no traceback."""
    assert main(["info", "-s", location]) == 3
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("ogquery: ") and "Traceback" not in out.err
    assert location in out.err
    return out.err


def test_a_path_the_system_cannot_open_exits_non_zero_naming_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # A component longer than any file system allows: the open raises an OSError, not a refusal.
    location = str(tmp_path / ("x" * 1000))
    _refused_at_open(capsys, location)


@pytest.mark.http
def test_an_unreachable_http_store_exits_non_zero_naming_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("aiohttp")
    pytest.importorskip("fsspec")
    with socket.socket() as probe:  # a port nothing listens on: bound, then closed
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    _refused_at_open(capsys, f"http://127.0.0.1:{port}/store")


def test_a_genotype_store_without_the_extra_exits_non_zero_with_its_message() -> None:
    statements = (
        "import contextlib, io\n"
        "from ogquery.cli import main\n"
        "from ogquery.opening import GenotypeExtraMissing, require_genotype\n"
        "try:\n"
        f"    require_genotype({str(GENOTYPE_STORE)!r})\n"
        "except GenotypeExtraMissing as error:\n"
        "    expected = str(error)\n"
        "err = io.StringIO()\n"
        "with contextlib.redirect_stderr(err):\n"
        f"    code = main(['info', '-s', {str(GENOTYPE_STORE)!r}])\n"
        "out = {'code': code, 'err': err.getvalue(), 'expected': expected,\n"
        f"       'loaded': [n for n in {GENOTYPE_MODULES!r} if sys.modules.get(n)]}}\n"
        "print(json.dumps(out))"
    )
    out = without(GENOTYPE_MODULES, statements)
    assert out["code"] == 3
    # The message the library's own check gives, with the extra blocked as it is here.
    assert out["err"] == f"ogquery: {out['expected']}\n"
    assert out["loaded"] == []
