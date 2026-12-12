"""The Store Reader contract: the committed bundle answers as `expected/` says (#474).

Reads only the committed releases, through the Store Reader alone (`contract_reader`),
and builds nothing, so it runs wherever the Store Reader does: ogquery runs it on Linux,
macOS and Windows. It imports nothing from opengwasdb's test helpers.
"""

from __future__ import annotations

import functools
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from contract_reader import (
    BUNDLE,
    BUNDLES,
    RELEASES,
    answers,
    differences,
    disagreements,
    expected,
    mismatches,
    open_query,
    readable_differences,
    release_names,
    version,
)

NAMES = release_names()
#: The 0.4.0 bundle's directory and its releases (opengwasdb#576), vendored beside the 0.3.0
#: one from the same opengwasdb commit (`SOURCE`).
CPRA = BUNDLES["0.4.0"]
CPRA_NAMES = release_names(CPRA)

#: What importing and asking the Store Reader every question must not load.
HEAVY = ("pandas", "scipy", "pysam", "sqlite3", "threadpoolctl")


def test_the_bundle_holds_every_layout_in_both_completion_states():
    layouts = {
        (m["primary_layout"], m["completion_state"])
        for m in (_manifest(RELEASES / name) for name in NAMES)
    }
    assert layouts == {
        (layout, state)
        for layout in ("dense", "ragged", "hybrid")
        for state in ("observed_only", "reference_completed")
    }
    assert sorted(p.stem for p in (BUNDLE / "expected").glob("*.json")) == NAMES


def test_version_names_the_format_every_release_and_answer_is():
    stamped = version()
    assert set(stamped) == {"bundle", "format_version"}
    for name in NAMES:
        for manifest in sorted((RELEASES / name).rglob("manifest.json")):
            assert _stamp(manifest) == stamped["format_version"], manifest
        want = expected(name)
        assert want["format_version"] == stamped["format_version"], name
        assert want["bundle_version"] == stamped["bundle"], name
        assert want["release"] == name


def test_the_readme_names_every_release_and_no_other():
    readme = (BUNDLE / "README.md").read_text(encoding="utf-8")
    named = re.findall(r"^\| `([a-z_]+)` \| (?:Dense|Ragged|Hybrid),", readme, flags=re.M)
    assert sorted(named) == NAMES
    assert len(set(named)) == len(named), "a release is named twice"


@pytest.mark.parametrize("name", NAMES)
def test_every_release_answers_as_expected(name: str):
    assert mismatches(RELEASES / name, expected(name)) == []


def test_the_0_4_0_bundle_holds_every_layout_and_names_its_format():
    stamped = version(CPRA)
    assert stamped["format_version"] == "0.4.0"
    layouts = {
        (m["primary_layout"], m["completion_state"])
        for m in (_manifest(CPRA / "releases" / name) for name in CPRA_NAMES)
    }
    assert layouts == {
        (layout, state)
        for layout in ("dense", "ragged", "hybrid")
        for state in ("observed_only", "reference_completed")
    }
    for name in CPRA_NAMES:
        for manifest in sorted((CPRA / "releases" / name).rglob("manifest.json")):
            assert _stamp(manifest) == "0.4.0", manifest
        want = expected(name, CPRA)
        assert (want["format_version"], want["bundle_version"]) == (
            "0.4.0", stamped["bundle"]
        ), name


#: The 0.4.0 releases that keep per-variant N, whose committed answers opengwasdb wrote with
#: a reader that returned no `n` from a Dense or Hybrid release. From ogquery#66 (ADR 0006)
#: every answer of theirs carries `n` and `n_basis`, so until opengwasdb regenerates the
#: bundle with this reader they are held to the answers less those two keys, and to carrying
#: them. A regenerated bundle's answers hold the keys, and the test then says to empty this.
AWAITING_N = frozenset({"dense_observed", "hybrid_observed"})


#: The sections whose answers are association records, as `ogquery.digests` writes them: in
#: `digests` an answer is {column: digest} (`resolved` too); in `readable` it is
#: {"rows", "head": [row], "by_status": {status: row}}.
ASSOCIATION_SECTIONS = ("shapes", "alid_probes", "indexed_subsets", "misses", "range_probes")
N_KEYS = ("n", "n_basis")


def _association_answers(answers: dict[str, Any]) -> list[dict[str, Any]]:
    """Every association answer's own dict, as it sits in `answers` (not a copy): each
    digested answer's columns and each readable row. A refusal and an empty resolved
    answer hold no columns, so they are not answers of columns."""
    out = [
        answer
        for section in (*ASSOCIATION_SECTIONS, "resolved")
        for answer in answers["digests"][section].values()
        if answer and "error" not in answer
    ]
    for section in ASSOCIATION_SECTIONS:
        for answer in answers["readable"][section].values():
            out.extend(answer.get("head", []))
            out.extend(answer.get("by_status", {}).values())
    return out


def _without_n(answers: dict[str, Any]) -> dict[str, Any]:
    """A copy of `answers` with the top-level `n` and `n_basis` of each association answer
    set aside, and nothing else: a key so named anywhere else is compared as it is."""
    copy: dict[str, Any] = json.loads(json.dumps(answers))
    for answer in _association_answers(copy):
        for key in N_KEYS:
            answer.pop(key, None)
    return copy


def _agrees_but_for_n(found: dict[str, Any], want: dict[str, Any]) -> None:
    """`found` answers as `want` does, but that every association answer of `found` adds
    `n` and `n_basis`, which `want` (written before ogquery#66) does not yet hold."""
    carried = _association_answers(found)
    assert carried
    lacking = [sorted(answer) for answer in carried if not set(N_KEYS) <= set(answer)]
    assert lacking == [], f"association answers without n and n_basis: {lacking[:3]}"
    assert disagreements(_without_n(found), _without_n(want)) == []


@functools.cache
def _cpra_answers(name: str) -> dict[str, Any]:
    """The 0.4.0 release `name`'s answers, asked once per session: every test reading them
    shares the one open and the one pass over its questions. A test that changes them changes
    a copy."""
    return answers(CPRA / "releases" / name)


@pytest.mark.parametrize("name", CPRA_NAMES)
def test_every_0_4_0_release_answers_as_expected(name: str):
    want = expected(name, CPRA)
    if name not in AWAITING_N:
        assert disagreements(_cpra_answers(name), want) == []
        return
    assert not any(set(N_KEYS) & set(answer) for answer in _association_answers(want)), (
        f"{name}'s committed answers now carry n: the bundle was regenerated with ogquery#66, "
        "so take it out of AWAITING_N"
    )
    _agrees_but_for_n(_cpra_answers(name), want)


#: A 0.4.0 release that keeps per-variant N, whose answers carry `n` and `n_basis`.
KEEPS_N = "dense_observed"


def test_setting_n_aside_hides_nothing_else():
    """The comparison of an `AWAITING_N` release fails on an answer that drops `n` or
    `n_basis`, and on a value named `n` that is not an association answer's own. It reads a
    release that keeps N, in `AWAITING_N` or not: its expected answers, with `n` set aside,
    are what an awaiting release's hold, whether the bundle has been regenerated or not."""
    path = CPRA / "releases" / KEEPS_N / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["encoding"].get("n_grid"), f"{KEEPS_N} no longer keeps N"
    want, found = _without_n(expected(KEEPS_N, CPRA)), _cpra_answers(KEEPS_N)
    _agrees_but_for_n(found, want)

    dropped = json.loads(json.dumps(found))
    _association_answers(dropped)[-1].pop("n_basis")
    with pytest.raises(AssertionError, match="without n and n_basis"):
        _agrees_but_for_n(dropped, want)

    nested = json.loads(json.dumps(found))
    nested["digests"]["analyses_table"]["n"] = "a value the release does not answer"
    with pytest.raises(AssertionError, match="analyses_table"):
        _agrees_but_for_n(nested, want)


def test_awaiting_n_can_empty(monkeypatch: pytest.MonkeyPatch):
    """Once the bundle is regenerated with ogquery#66 and `AWAITING_N` emptied, every 0.4.0
    release is compared whole and the self-test still runs. The regenerated answers are
    simulated: what this reader answers now, which is what they will hold."""
    regenerated = {name: json.loads(json.dumps(_cpra_answers(name))) for name in CPRA_NAMES}
    monkeypatch.setitem(globals(), "AWAITING_N", frozenset())
    monkeypatch.setitem(globals(), "expected", lambda name, bundle=BUNDLE: regenerated[name])
    for name in CPRA_NAMES:
        test_every_0_4_0_release_answers_as_expected(name)
    test_setting_n_aside_hides_nothing_else()


#: The values the libm derives (`ogquery.digests.VALUES`), compared to a few ulps across machines.
LIBM_VALUES = ("pval", "log10_p")


def _nudged(answers: dict, change) -> tuple[dict, dict[str, int]]:
    """A copy of `answers` with every finite, non-zero `pval` and `log10_p` -- carried as
    values in `digests`, or a field of a readable row -- passed through `change(value, i)`;
    and how many of each it changed."""
    changed = dict.fromkeys(LIBM_VALUES, 0)

    def walk(node, key=None):
        if isinstance(node, dict):
            return {k: walk(v, k) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, key) for v in node]
        if key in changed and isinstance(node, float) and node:
            changed[key] += 1
            return change(node, changed[key])
        return node

    copy = json.loads(json.dumps(answers))
    for kind in LIBM_VALUES:
        copy["digests"][kind] = {
            shape: walk(values, kind) for shape, values in copy["digests"][kind].items()
        }
    copy["readable"] = walk(copy["readable"])
    return copy, changed


def _ulps(value: float, i: int) -> float:
    """`value` moved one or two ulps, up or down, by `i`."""
    toward = np.inf if i % 2 else -np.inf
    for _ in range(1 + i % 3 // 2):
        value = float(np.nextafter(value, toward))
    return value


def test_libm_values_are_compared_to_a_few_ulps_across_machines_and_exactly_within_one():
    """The libm differs between C libraries in the last ulp, so the contract, which reads on
    one machine what another wrote, takes `pval` and `log10_p` within `CROSS_MACHINE_RTOL`;
    the rewrite's proof, which reads both sides in one build, stays exact (`differences`)."""
    want = expected("dense_observed")
    found = answers(RELEASES / "dense_observed")
    nudged, changed = _nudged(want, _ulps)
    empty = dict.fromkeys(LIBM_VALUES, {})
    readable = _nudged({"digests": empty, "readable": want["readable"]}, _ulps)[1]
    assert changed["pval"] > 1000 and changed["log10_p"] > 100, changed
    assert readable["pval"] > 100, readable
    assert disagreements(found, want) == []
    assert disagreements(found, nudged) == []
    exact = differences(nudged["digests"], found["digests"])
    assert {d.split("/")[0] for d in exact} == set(LIBM_VALUES), exact[:3]
    assert readable_differences(nudged["readable"], found["readable"])
    far, _ = _nudged(want, lambda p, i: p * (1 + 1e-9))
    assert {d.split("/")[0] for d in disagreements(found, far)} == {*LIBM_VALUES, "readable"}
    assert differences(far["digests"], found["digests"])
    far_log10_p = {**want, "digests": {**want["digests"], "log10_p": far["digests"]["log10_p"]}}
    assert {d.split("/")[0] for d in disagreements(found, far_log10_p)} == {"log10_p"}


def test_the_bundle_holds_every_state_it_claims():
    """Asserted of the expected answers, so the contract cannot pass by asking nothing."""
    every = {name: expected(name) for name in NAMES}
    readable = {name: e["readable"] for name, e in every.items()}
    long = {
        len(row["alid"].encode())
        for r in readable.values()
        for row in r["variants_table"]["probed"]
    }
    assert {23, 24, 25, 32, 33} <= long and max(long) > 100, sorted(long)
    site = readable["dense_ranges"]["variant_reads"]["variants_in_range/shared"]["head"]
    assert [row["rsid"] for row in site] == ["rs5000", "rs5000"], "a multi-allelic rsID"
    refused = {
        a["error"]: a["fields"]
        for r in readable.values()
        for section in ("refusals", "shapes")
        for a in r[section].values()
        if "error" in a
    }
    assert set(refused) == {
        "UnknownAnalysisError", "UnstoredThresholdError", "UnsupportedChromosome",
    }
    # A port compares a refusal's type and its named fields, never its message (README).
    assert refused["UnknownAnalysisError"] == {"analysis_id": "absent"}
    assert refused["UnsupportedChromosome"] == {"chromosome": "27"}
    assert set(refused["UnstoredThresholdError"]) == {"threshold", "stored"}
    for name in NAMES:
        unknown = {k: a for k, a in readable[name]["refusals"].items() if "unknown" in k}
        assert {a["error"] for a in unknown.values()} == {"UnknownAnalysisError"}, name
        assert len(unknown) == 3, (name, sorted(unknown))
    infinite = [
        row
        for shape in readable["dense_ranges"]["shapes"].values()
        for row in shape.get("head", [])
        if row["se"] == "Infinity"
    ]
    assert infinite and all(r["pval"] == r["beta"] == "NaN" for r in infinite)
    assert all(every[n]["digests"]["indexed_subsets"] for n in NAMES if n.endswith(
        ("observed", "completed")) and not n.startswith("ragged"))
    offsetless = sorted(
        tier.relative_to(RELEASES).as_posix()
        for tier in RELEASES.glob("**/top_hits/p_*")
        if not (tier / "analysis_offsets").is_dir()
    )
    assert len(offsetless) == 4, offsetless  # a Hybrid's two components
    for name in NAMES:
        answered = [s for s, a in readable[name]["shapes"].items() if a.get("rows")]
        assert len(answered) > 10, (name, len(answered))


def _statuses(readable: dict) -> set[str]:
    return {
        status
        for section in ("shapes", "alid_probes", "misses", "range_probes", "indexed_subsets")
        for answer in readable[section].values()
        for status in answer.get("by_status", {})
    }


def test_the_readable_rows_reach_every_status_a_release_holds():
    """A port checks imputed and missing rows from `by_status`, without the digests: each
    Reference-Completed release spells out an imputed row, and the Ragged one, whose CSR
    stores a row where imputation failed, a missing row (spec §19)."""
    for name in NAMES:
        statuses = _statuses(expected(name)["readable"])
        want = {"observed"} | ({"imputed"} if name.endswith("_completed") else set())
        want |= {"missing"} if name == "ragged_completed" else set()
        assert statuses == want, (name, statuses)


@pytest.mark.parametrize(
    "name", [n for n in NAMES if n.endswith(("_observed", "_completed"))]
)
def test_each_digest_release_holds_its_planted_rows(name: str):
    """Read through the Store Reader's Variant Axis: `source_alid` in states 0, 1 and 2
    (ADR 0105 §8), rows with no rsID, and a cell naming two rsIDs."""
    with open_query(RELEASES / name) as q:
        rows = list(q.variants_table().values())
    states = {
        0 if row["source_alid"] is None else 1 if row["source_alid"] == row["alid"] else 2
        for row in rows
    }
    assert states == {0, 1, 2}
    rsids = [row["rsid"] for row in rows]
    assert rsids.count(None) == 2 and rsids.count("rs77;rs78") == 1, rsids[:4]


#: Sidecar files a byte of which the contract must notice changed: an ALID's text, a
#: position, a lifted `source_alid`'s text and an rsID.
CORRUPTED = (
    "variant_alid_utf8.npy",
    "variant_position.npy",
    "variant_source_alid_utf8.npy",
    "variant_rsid_bytes.npy",
)


@pytest.mark.parametrize("sidecar", CORRUPTED)
def test_one_corrupted_sidecar_byte_fails_the_contract(tmp_path: Path, sidecar: str):
    release = Path(shutil.copytree(RELEASES / "dense_observed", tmp_path / "dense_observed"))
    path = release / sidecar
    values = np.load(path)
    assert values.size, f"{sidecar} holds nothing to corrupt"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01  # the last byte is the last value's, never the header's
    path.write_bytes(bytes(data))
    assert not np.array_equal(np.load(path), values), "the flip changed no value"
    try:
        found = mismatches(release, expected("dense_observed"))
    except Exception as refused:  # a reader that refuses the release notices too
        found = [f"{type(refused).__name__}: {refused}"]
    assert found, f"one byte of {sidecar} changed and the contract still passed"


def test_asking_every_question_loads_no_heavy_dependency():
    """Every adapter asked every question in a fresh interpreter: none of `HEAVY` loads."""
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(BUNDLE)!r})\n"
        "from pathlib import Path\n"
        "from contract_reader import RELEASES, answers\n"
        "for name in ('dense_observed', 'ragged_completed', 'hybrid_completed'):\n"
        "    answers(RELEASES / name)\n"
        f"print(json.dumps([m for m in {HEAVY!r} if m in sys.modules]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=BUNDLE, capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


def _manifest(release: Path) -> dict:
    return json.loads((release / "manifest.json").read_text(encoding="utf-8"))


def _stamp(manifest: Path) -> str:
    return str(json.loads(manifest.read_text(encoding="utf-8"))["format_version"])
