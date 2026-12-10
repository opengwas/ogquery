"""The command line's exit codes and failure handling, through `ogquery.cli.main` (ADR 0005,
decisions 27 and 28, as amended; opengwas/ogquery#48).

Each refusal that exists after #48 exits 3 with one stderr line naming the problem and the fix,
and no traceback: a malformed identifier, an unknown Analysis, an unstored threshold, and a verb
the store's type cannot answer. A usage error exits 2. A bug exits `INTERNAL_ERROR` with one line,
and its traceback only under `--debug`.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest
from contract_reader import RELEASES
from store_copies import TEST_STORE

from ogquery.cli import INTERNAL_ERROR, main

DENSE = str(RELEASES / "dense_observed")


def _refused(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    """The one stderr line of a refusal: exit 3, nothing on stdout, no traceback."""
    assert main(argv) == 3
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("ogquery: ") and out.err.count("\n") == 1
    assert "Traceback" not in out.err
    return out.err


def test_a_malformed_identifier_is_refused(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    keys = tmp_path / "keys.tsv"
    keys.write_text("alid\n21:14000167:A\n", encoding="utf-8")
    err = _refused(capsys, ["ld", "proxies", str(TEST_STORE), str(keys), str(tmp_path / "o"),
                            "--r2", "0.8", "--kb", "500"])  # fmt: skip
    assert "line 2, column alid" in err


def test_an_unknown_analysis_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused(capsys, ["top-hits", DENSE, "--analysis", "no-such-analysis"])
    assert "no-such-analysis" in err


def test_an_unstored_threshold_is_refused_naming_the_tiers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused(capsys, ["top-hits", DENSE, "--analysis", "a", "--threshold", "1e-3"])
    assert "threshold 0.001 is not a stored top-hit tier" in err and "5e-08" in err


def test_a_gwas_verb_on_an_ld_store_is_refused_by_name(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused(capsys, ["top-hits", str(TEST_STORE), "--analysis", "a"])
    assert err == (
        f"ogquery: top-hits answers a GWAS Store, and {TEST_STORE} is an LD Store or a Genotype "
        "Store: name a GWAS Store\n"
    )


def test_an_ld_verb_on_a_gwas_store_is_refused_by_name(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    keys = tmp_path / "keys.tsv"
    keys.write_text("alid\n21:14000167:A:T\n", encoding="utf-8")
    err = _refused(capsys, ["ld", "matrix", DENSE, str(keys), str(tmp_path / "o")])
    assert err == (
        f"ogquery: ld matrix answers an LD Store or a Genotype Store, and {DENSE} is a GWAS "
        "Store: name an LD Store or a Genotype Store\n"
    )


def test_a_refusal_under_json_is_one_json_object_on_stderr(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["info", "-s", str(tmp_path / "nothing"), "--format", "json"]) == 3
    out = capsys.readouterr()
    assert out.out == "" and out.err.count("\n") == 1
    found = json.loads(out.err)
    assert list(found) == ["error", "message"] and found["error"] == "refused"
    assert str(tmp_path / "nothing") in found["message"]


@pytest.mark.parametrize(
    "argv",
    [["info"], ["info", "-s"], ["info", "-s", DENSE, "--format", "csv"], ["no-such-verb"]],
)
def test_a_usage_error_exits_2(capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(argv)
    assert exited.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_arguments_that_do_not_go_together_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["top-hits", DENSE, "--analysis", "a", "--r2", "0.1"]) == 2
    out = capsys.readouterr()
    assert out.err == "ogquery top-hits: error: --ld-store, --r2 and --kb need --clump\n"


def _planted(store: object) -> dict[str, object]:
    raise RuntimeError("planted bug")


def test_a_bug_is_one_line_without_debug(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ogquery.cli.info.gwas_info", _planted)
    assert main(["info", "-s", DENSE]) == INTERNAL_ERROR == 70
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "Traceback" not in err
    assert err.startswith("ogquery: a bug, not a refusal: RuntimeError: planted bug.")
    assert "--debug" in err


def test_a_bug_under_json_is_one_json_object_on_stderr(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ogquery.cli.info.gwas_info", _planted)
    assert main(["info", "-s", DENSE, "--format", "json"]) == INTERNAL_ERROR
    found = json.loads(capsys.readouterr().err)
    assert found["error"] == "bug" and "RuntimeError: planted bug" in found["message"]


def test_a_keyerror_while_opening_a_release_is_a_bug_not_a_refusal(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(path: object) -> None:
        raise KeyError("planted")

    monkeypatch.setattr("ogquery.cli.common.open_release", fail)
    assert main(["info", "-s", DENSE]) == INTERNAL_ERROR
    assert "a bug" in capsys.readouterr().err
    assert main(["--debug", "info", "-s", DENSE]) == INTERNAL_ERROR
    assert "Traceback" in capsys.readouterr().err


class _ClosedPipe(io.StringIO):
    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")


def test_a_closed_stdout_ends_quietly(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdout", _ClosedPipe())
    assert main(["info", "-s", DENSE]) == 0
    assert capsys.readouterr().err == ""


def test_debug_shows_a_bug_s_traceback(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ogquery.cli.info.gwas_info", _planted)
    assert main(["--debug", "info", "-s", DENSE]) == INTERNAL_ERROR
    err = capsys.readouterr().err
    assert err.startswith("Traceback (most recent call last):")
    assert "RuntimeError: planted bug" in err


def _help(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--help"])
    assert exited.value.code == 0
    return capsys.readouterr().out


def test_every_help_ends_with_a_worked_example(capsys: pytest.CaptureFixture[str]) -> None:
    """Every parser, found from the `{verb,...}` its parent's help lists (decision 29)."""
    seen, pending = [], [[]]
    while pending:
        argv = pending.pop()
        text = _help(capsys, argv)
        lines = text.rstrip("\n").splitlines()
        assert lines[-2] == "Example:" and lines[-1].startswith("  ogquery "), (argv, text)
        seen.append(" ".join(argv))
        choices = re.search(r"^  \{([a-z,-]+)\}", text, re.M)
        pending += [[*argv, verb] for verb in choices.group(1).split(",")] if choices else []
    assert sorted(seen) == [
        "", "cis", "gwas", "info", "ld", "ld clump", "ld matrix", "ld proxies", "lookup",
        "phewas", "region", "rho", "top-hits", "variants",
    ]  # fmt: skip
