"""`ogquery.ld.operations`' stages, windows, refusals and validation (ogquery#80).

The parity with ogdb-api is `test_operation_parity`; here are the rules it does not reach: a
default window exact to the bp, every refusal with its fields, validation, the stages apart, and a
clump at each chromosome's own t_far in one pass. Most need no store: a request is judged from
`Limits` alone.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pickle
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from operation_cases import CONTRACT_LD, MT, ONE, place

import ogquery.ld
from ogquery.format import CpraNormalFormMismatch
from ogquery.ld import InputError, Refusal, RefusalReason, operations
from ogquery.ld.query import clumping

TEST_STORE = Path(__file__).resolve().parent.parent / "data" / "test-panel" / "store"
T_FAR, MT_T_FAR = 0.10472361809045226, 0.13986577181208054


def limits(**changed: Any) -> operations.Limits:
    """The contract Genotype Store's limits, MT read from its own mask, as `describe` gives them."""
    values: dict[str, Any] = {
        "name": "genotype_store", "t_far": T_FAR, "t_partner": 0.01, "near_bp": 3_000_000,
        "far_bp": 10_000_000, "chromosomes": ("1", "2", "X", "MT"),
        "t_far_by_chromosome": {"1": T_FAR, "2": T_FAR, "X": T_FAR, "MT": MT_T_FAR},
        "restricted": ("MT",),
    }
    return operations.Limits(**{**values, **changed})


def resolved(operation: str, request: dict[str, Any], **changed: Any) -> operations.Resolved:
    return operations.resolve(operations.validate(operation, request), limits(**changed))


@pytest.fixture(scope="module")
def ld_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    with ogquery.ld.open(place("ld_store", tmp_path_factory.mktemp("ld"))) as store:
        yield store


# -- windows ----------------------------------------------------------------------------------


@pytest.mark.parametrize("far_bp", [1001, 2031, 8002])
@pytest.mark.parametrize("operation", ["clump", "proxies"])
def test_a_default_window_the_reach_caps_is_far_bp_to_the_bp(operation: str, far_bp: int) -> None:
    request = {"variants": ONE[:2], **({"scores": [1.0, 2.0]} if operation == "clump" else {})}
    got = resolved(operation, request, near_bp=far_bp // 3, far_bp=far_bp)
    assert got.window_bp == far_bp
    assert got.kb_source == "default"
    assert got.kb * 1000 <= far_bp, "the kb reported is the nearest float at or below the reach"


def test_a_default_window_under_the_reach_is_the_operation_s_own() -> None:
    clump = resolved("clump", {"variants": ONE[:2], "scores": [1.0, 2.0]})
    proxies = resolved("proxies", {"variants": ONE[:2]})
    assert (clump.kb, clump.window_bp) == (8000.0, 8_000_000.0)
    assert (proxies.kb, proxies.window_bp) == (10_000.0, 10_000_000.0)


@pytest.mark.parametrize("operation", ["clump", "proxies"])
def test_a_given_kb_past_far_bp_is_refused_never_clipped(operation: str) -> None:
    request = {"variants": ONE[:2], "kb": 1.002,
               **({"scores": [1.0, 2.0]} if operation == "clump" else {})}
    with pytest.raises(Refusal) as refused:
        resolved(operation, request, near_bp=1001, far_bp=1001)
    assert refused.value.reason is RefusalReason.WINDOW_OVER_FAR
    assert (refused.value.limit, refused.value.limit_value) == ("far_bp", 1001)


def test_a_pair_exactly_far_bp_apart_is_kept_by_the_default_window(tmp_path: Path) -> None:
    # The contract LD Store, its reach cut to 1,001 bp: 1:600001 and 1:601002 are 1,001 bp apart,
    # and 1.001 kb × 1,000 is 1000.9999999999999 in floating point, which would drop the pair.
    store = Path(shutil.copytree(CONTRACT_LD / "ld_store", tmp_path / "ld_store"))
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    document["attributes"].pop("cpra_mmap")  # its companion pins the root it was built beside
    shutil.rmtree(store / "variants" / "cpra_mmap")
    document["attributes"]["ld_store"].update(near_bp=1001, far_bp=1001)
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with ogquery.ld.open(store) as opened:
        answer = operations.proxies(opened, [ONE[0]], r2=0.01)
        partners = dict(zip(answer.columns["proxy"].tolist(),
                            answer.columns["distance"].tolist(), strict=True))
        assert answer.metadata["window_bp"] == 1001.0
        assert partners.get(ONE[2]) == 1001
        assert ONE[2] not in opened.proxies([ONE[0]], r2=0.01, kb=1.001).proxy.tolist()
        clumps = operations.clump(opened, ONE[:3], [3.0, 2.0, 1.0])
        assert clumps.metadata["window_bp"] == 1001.0


# -- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize("operation", ["clump", "proxies"])
@pytest.mark.parametrize(
    ("r2", "kb", "reason", "limit", "limit_value", "requested"),
    [
        (0.05, 5000, RefusalReason.THRESHOLD_BELOW_T_FAR, "t_far", T_FAR, 0.05),
        (0.001, 1000, RefusalReason.THRESHOLD_BELOW_T_PARTNER, "t_partner", 0.01, 0.001),
        (0.8, 10_001, RefusalReason.WINDOW_OVER_FAR, "far_bp", 10_000_000, 10_001_000),
    ],
)
def test_a_store_s_limit_refuses_naming_it(
    operation: str, r2: float, kb: float, reason: RefusalReason, limit: str,
    limit_value: float, requested: float,
) -> None:
    request = {"variants": ONE[:2], "r2": r2, "kb": kb,
               **({"scores": [1.0, 2.0]} if operation == "clump" else {})}
    with pytest.raises(Refusal) as refused:
        resolved(operation, request)
    error = refused.value
    assert (error.reason, error.limit, error.limit_value, error.requested, error.chromosome) == (
        reason, limit, limit_value, requested, None)


@pytest.mark.parametrize("operation", ["clump", "proxies"])
def test_a_restricted_chromosome_s_own_t_far_refuses_naming_it(operation: str) -> None:
    request = {"variants": [*ONE[:2], *MT], "r2": 0.12, "kb": 5000,
               **({"scores": [1.0] * 6} if operation == "clump" else {})}
    with pytest.raises(Refusal) as refused:
        resolved(operation, request)
    error = refused.value
    assert (error.reason, error.limit, error.limit_value, error.requested, error.chromosome) == (
        RefusalReason.THRESHOLD_BELOW_T_FAR, "t_far", MT_T_FAR, 0.12, "MT")
    assert error.detail.startswith("chromosome MT, read from its own sample mask: ")


@pytest.mark.parametrize("operation", ["matrix", "reflookup", "proxies", "clump"])
def test_a_request_on_no_chromosome_held_is_refused_not_answered_empty(operation: str) -> None:
    request = {"variants": ["Y:15000000:A:C"],
               **({"scores": [1.0]} if operation == "clump" else {})}
    with pytest.raises(Refusal) as refused:
        resolved(operation, request)
    assert refused.value.reason is RefusalReason.CHROMOSOME_NOT_HELD
    assert refused.value.detail == (
        "LD resource genotype_store holds none of the chromosomes the request names (Y); it "
        "holds 1, 2, X, MT")
    assert refused.value.limit is None and refused.value.chromosome is None


@pytest.mark.parametrize("variant", ["Y:10001:A:C", "Y:2781479:A:C", "Y:56887903:A:C",
                                     "Y:57217415:A:C"])
def test_a_variant_in_a_par_of_y_is_refused_whatever_the_store(variant: str) -> None:
    with pytest.raises(Refusal) as refused:
        resolved("matrix", {"variants": [ONE[0], variant]}, chromosomes=("1", "X", "Y"))
    assert refused.value.reason is RefusalReason.PAR_VARIANT_ON_Y
    assert refused.value.detail.startswith(f"{variant} lies in a pseudoautosomal region of Y")


def test_a_variant_just_outside_y_s_pars_is_not_refused() -> None:
    got = resolved("matrix", {"variants": ["Y:10000:A:C", "Y:2781480:A:C"]},
                   chromosomes=("1", "Y"))
    assert got.variants == ("Y:10000:A:C", "Y:2781480:A:C")


@pytest.mark.parametrize(
    ("scores", "detail"),
    [
        ([1.0], "a score is one number per variant: 2 variants, 1 scores"),
        ([1.0, -0.5], "a score must be finite and ≥ 0 (|z| or −log10 p)"),
        ([1.0, math.inf], "a score must be finite and ≥ 0 (|z| or −log10 p)"),
    ],
)
def test_a_clump_s_bad_scores_are_refused_invalid(scores: list[float], detail: str) -> None:
    with pytest.raises(Refusal) as refused:
        resolved("clump", {"variants": ONE[:2], "scores": scores})
    assert (refused.value.reason, refused.value.detail) == (RefusalReason.INVALID, detail)


def test_a_store_that_is_not_cpra_keyed_is_refused_when_it_is_described() -> None:
    with ogquery.ld.open(TEST_STORE) as store, pytest.raises(CpraNormalFormMismatch):
        operations.describe(store)


# -- validation -------------------------------------------------------------------------------


def test_a_chr_prefix_and_lower_case_are_canonicalised() -> None:
    request = operations.validate("matrix", {"variants": ["chr1:600001:t:a", "chrX:5:g:c"]})
    assert request.variants == ("1:600001:T:A", "X:5:G:C")
    assert request.chromosomes == ("1", "X")


@pytest.mark.parametrize(
    ("variants", "message"),
    [
        (["rs123"], "'rs123' is an rsID: LD Stores are keyed by CPRA; ask for its CPRAs"),
        (["1:600001:TA:AA"],
         "'1:600001:TA:AA' is not a normal CPRA: the normal form is '1:600001:T:A'"),
        (["1:abc:A:C"], "'1:abc:A:C' is not a CPRA (chromosome:position:REF:ALT on GRCh38)"),
        (["1:5:A:C", "chr1:5:a:c"],
         "variants must be distinct CPRAs: 1:5:A:C is given more than once"),
        ([], "variants: give at least one variant"),
    ],
)
def test_a_variant_that_is_not_a_distinct_normal_cpra_is_an_input_error(
    variants: list[str], message: str
) -> None:
    with pytest.raises(InputError) as raised:
        operations.validate("reflookup", {"variants": variants})
    assert str(raised.value) == message


@pytest.mark.parametrize("fill", [math.nan, math.inf, -math.inf])
def test_a_fill_that_is_not_finite_is_an_input_error(fill: float) -> None:
    with pytest.raises(InputError, match="fill must be a finite number"):
        operations.validate("matrix", {"variants": ONE[:1], "fill": fill})


def test_proxies_r2_is_0_8_when_left_out_and_never_none() -> None:
    assert operations.validate("proxies", {"variants": ONE[:1]}).r2 == 0.8
    with pytest.raises(InputError):
        operations.validate("proxies", {"variants": ONE[:1], "r2": None})


@pytest.mark.parametrize(
    "scores", [[1.0, None], ["NaN"], ["1.5"], [True], [1.0, True], [None]], ids=repr
)
def test_a_score_that_is_not_a_number_is_an_input_error(scores: list[Any]) -> None:
    variants = [f"1:{600_001 + i}:T:A" for i in range(len(scores))]
    with pytest.raises(InputError, match="scores: a list of numbers"):
        operations.validate("clump", {"variants": variants, "scores": scores})


@pytest.mark.parametrize("score", [math.nan, math.inf])
def test_a_score_that_is_a_number_but_not_finite_is_judged_by_resolve(score: float) -> None:
    request = operations.validate("clump", {"variants": ONE[:2], "scores": [1.0, score]})
    with pytest.raises(Refusal) as refused:
        operations.resolve(request, limits())
    assert refused.value.reason is RefusalReason.INVALID


def test_a_field_the_operation_does_not_take_is_an_input_error() -> None:
    with pytest.raises(InputError, match="scores"):
        operations.validate("matrix", {"variants": ONE[:1], "scores": [1.0]})


# -- stages -----------------------------------------------------------------------------------


def through_json_and_pickle(value: Any) -> Any:
    plain = json.loads(json.dumps(dataclasses.asdict(value)))
    return pickle.loads(pickle.dumps(type(value)(**plain)))


@pytest.mark.parametrize("operation", ["matrix", "reflookup", "proxies", "clump"])
def test_a_resolved_request_answers_after_json_and_pickle_without_parsing_again(
    ld_store: Any, operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = {"variants": [*ONE[:6], "1:999:A:C"],
               **({"scores": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5]} if operation == "clump" else {})}
    composed = getattr(operations, operation)(ld_store, request["variants"],
                                              *([request["scores"]] if "scores" in request else []))
    request_ = through_json_and_pickle(operations.validate(operation, request))
    described = through_json_and_pickle(operations.describe(ld_store))
    calls: list[str] = []
    real = operations.parse_cpra
    monkeypatch.setattr(operations, "parse_cpra", lambda text: calls.append(text) or real(text))
    got = operations.answer(ld_store, through_json_and_pickle(
        operations.resolve(request_, described)))
    assert calls == []
    assert got.metadata == composed.metadata
    assert got.columns.keys() == composed.columns.keys()
    for name, column in composed.columns.items():
        np.testing.assert_array_equal(got.columns[name], column)


def test_each_variant_is_parsed_once_across_the_stages(
    ld_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    real = operations.parse_cpra
    monkeypatch.setattr(operations, "parse_cpra", lambda text: calls.append(text) or real(text))
    operations.clump(ld_store, ONE[:6], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    assert calls == ONE[:6]


def test_resolving_needs_no_open_store(ld_store: Any) -> None:
    described = operations.describe(ld_store, name="ld_store")
    plain = operations.Limits(**json.loads(json.dumps(dataclasses.asdict(described))))
    assert plain == described
    got = operations.resolve(operations.validate("proxies", {"variants": ONE[:2]}), plain)
    assert (got.kb, got.window_bp, got.r2) == (10_000.0, 10_000_000.0, 0.8)


# -- one pass ---------------------------------------------------------------------------------


@pytest.mark.genotype
def test_a_clump_at_each_chromosome_s_own_t_far_is_one_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    real = clumping.clump
    monkeypatch.setattr(clumping, "clump", lambda *a, **k: calls.append(k["r2"]) or real(*a, **k))
    with ogquery.ld.open(place("genotype_store", tmp_path)) as store:
        answer = operations.clump(store, [*ONE[:4], *MT], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    assert calls == [None]
    assert answer.metadata["r2"] is None
    assert answer.metadata["r2_by_chromosome"] == {"1": T_FAR, "MT": MT_T_FAR}
