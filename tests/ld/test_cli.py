"""`ogquery ld info STORE`: every limit a request must respect, and the store's provenance, as the
store's own properties give them (opengwas/ogquery#42; ADR 0004).

Each printed value is compared with the `LDStore` property read in the same test, in plain text
and in JSON, on the LD Test Store and on the Genotype Test Store. A store that cannot be opened,
or a Genotype Store without the `genotype` extra, exits non-zero with its message on stderr.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
import sysconfig
from pathlib import Path
from typing import Any

import pytest
from blocked import without
from store_copies import TEST_STORE, unpartnered

import ogquery.ld
from ogquery.cli import ld_info, main
from ogquery.ld.format import InputError

GENOTYPE_STORE = Path(__file__).resolve().parent / "data" / "test-panel" / "genotype-store"


def _expected(store: ogquery.ld.LDStore) -> dict[str, Any]:
    """What `ld info` must say of `store`, read from its properties alone."""
    t_far = store.t_far
    return {
        "store": store.release_id,
        "t_partner": store.t_partner,
        "t_far": t_far,
        "t_far_of": {c: store.t_far_of(c) for c in store.chromosomes if store.t_far_of(c) != t_far},
        "near_bp": store.near_bp,
        "far_bp": store.far_bp,
        "chromosomes": list(store.chromosomes),
        "cpra_normal_form": dataclasses.asdict(store.cpra_normal_form),
        "provenance": store.provenance,
    }


def _text(capsys: pytest.CaptureFixture[str], location: str) -> dict[str, str]:
    """`ld info`'s plain text, a line `key: value` each; provenance is the JSON after its key."""
    assert main(["ld", "info", location]) == 0
    out = capsys.readouterr()
    assert out.err == ""
    head, provenance = out.out.split("provenance:\n", 1)
    lines = dict(line.split(": ", 1) for line in head.splitlines())
    lines["provenance"] = provenance
    return lines


def _check_text(lines: dict[str, str], expected: dict[str, Any]) -> None:
    assert lines["store"] == expected["store"]
    for key in ("t_partner", "t_far"):
        assert float(lines[key]) == expected[key]
    for key in ("near_bp", "far_bp"):
        assert int(lines[key]) == expected[key]
    assert lines["chromosomes"].split(" ") == expected["chromosomes"]
    differs = {
        k.removeprefix("t_far_of "): float(v) for k, v in lines.items() if k.startswith("t_far_of ")
    }
    assert differs == expected["t_far_of"]
    assert json.loads(lines["cpra_normal_form"]) == expected["cpra_normal_form"]
    assert json.loads(lines["provenance"]) == expected["provenance"]


def _json(capsys: pytest.CaptureFixture[str], location: str) -> dict[str, Any]:
    assert main(["ld", "info", location, "--json"]) == 0
    out = capsys.readouterr()
    assert out.err == ""
    found: dict[str, Any] = json.loads(out.out)
    return found


def test_ld_info_prints_the_ld_test_store_s_own_limits(capsys: pytest.CaptureFixture[str]) -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        expected = _expected(store)
    assert expected["t_partner"] == 0.01 and expected["chromosomes"] == ["21", "22"]
    _check_text(_text(capsys, str(TEST_STORE)), expected)
    assert _json(capsys, str(TEST_STORE)) == expected


def test_ld_info_prints_the_genotype_test_store_s_own_limits(
    capsys: pytest.CaptureFixture[str], genotype_store: Path
) -> None:
    with ogquery.ld.open(genotype_store) as store:
        expected = _expected(store)
    assert expected["chromosomes"] == ["21", "22"]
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
    assert float(lines["t_far_of Y"]) == Y_T_FAR
    _check_text(lines, expected)
    assert _json(capsys, location) == expected


def test_json_maps_nan_to_null(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        info = ld_info(store)
    info["provenance"] = {"nested": [math.nan, 1.0]}
    info["t_far"] = math.nan
    monkeypatch.setattr("ogquery.cli.ld_info", lambda store: info)
    found = _json(capsys, str(TEST_STORE))
    assert found["t_far"] is None
    assert found["provenance"] == {"nested": [None, 1.0]}


def test_the_installed_script_runs_ld_info() -> None:
    # The interpreter's scripts directory: beside it on POSIX, its `Scripts` folder on Windows.
    script = shutil.which("ogquery", path=sysconfig.get_path("scripts"))
    assert script is not None, "the `ogquery` entry point is installed with the package"
    done = subprocess.run(
        [script, "ld", "info", str(TEST_STORE), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    with ogquery.ld.open(TEST_STORE) as store:
        assert json.loads(done.stdout) == _expected(store)


def test_a_path_that_holds_no_store_exits_non_zero_naming_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = str(tmp_path / "nothing")
    with pytest.raises(InputError) as raised:
        ogquery.ld.open(missing)
    assert main(["ld", "info", missing]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert str(raised.value) in out.err


def test_a_store_without_partner_rows_is_refused_with_the_reader_s_message(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    copy = unpartnered(tmp_path / "store")
    with ogquery.ld.open(copy) as store, pytest.raises(InputError) as raised:
        _ = store.t_partner
    assert main(["ld", "info", str(copy)]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert str(raised.value) in out.err


def test_a_genotype_store_without_the_extra_exits_non_zero_with_its_message() -> None:
    statements = (
        "import contextlib, io\n"
        "from ogquery.cli import main\n"
        "err = io.StringIO()\n"
        "with contextlib.redirect_stderr(err):\n"
        f"    code = main(['ld', 'info', {str(GENOTYPE_STORE)!r}])\n"
        "out = {'code': code, 'err': err.getvalue(),\n"
        "       'loaded': [n for n in ('pgenlib', 'threadpoolctl') if sys.modules.get(n)]}\n"
        "print(json.dumps(out))"
    )
    out = without(("pgenlib", "threadpoolctl"), statements)
    assert out["code"] == 2
    message = str(out["err"])
    assert str(GENOTYPE_STORE) in message
    assert "pip install 'ogquery[genotype]'" in message
    assert out["loaded"] == []
