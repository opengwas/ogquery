"""`ogquery.ld.operations` answers and refuses as ogdb-api `b1cd167` does (ogquery#80).

Each case of `operation_cases` is asked of the composed operation and compared with what the
API's own code gave (`expected.json`, written by `generate.py`): its rows and metadata, or its
error's kind, reason and message. The differences are the ticket's, and are listed here
(`OURS`): the rsID message names no endpoint, and a request the API's pydantic model refuses for
its shape is refused in ogquery's words, as an `InputError`, which the API answers 400.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from operation_cases import CASES, EXPECTED, GENOTYPE, NAMES, place

import ogquery.ld
from ogquery.ld import InputError, Refusal, operations

EXPECTED_CASES: dict[str, Any] = json.loads(EXPECTED.read_text(encoding="utf-8"))["cases"]

#: Where ogquery's text is its own by decision (the ticket's decision 3), the message it gives.
OURS = {
    "matrix-rsid": "'rs123' is an rsID: LD Stores are keyed by CPRA; ask for its CPRAs",
    "matrix-empty": "variants: give at least one variant",
    "matrix-fill-inf": "fill must be a finite number",
    "proxies-r2-none": "r2: proxies takes a number, 0.8 when left out; not None",
}


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """Each store, opened once, as it is placed: opened on first use."""
    tree = tmp_path_factory.mktemp("operation-parity")
    opened: dict[str, Any] = {}

    def get(key: str) -> Any:
        if key not in opened:
            opened[key] = ogquery.ld.open(place(key, tree / key))
        return opened[key]

    yield {"get": get}
    for store in opened.values():
        store.close()


def plain(value: Any) -> Any:
    """A column's cell as the API's JSON row holds it: NaN is null there, and only there."""
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def rows(answer: operations.Answer) -> list[dict[str, Any]]:
    columns = answer.columns
    count = len(next(iter(columns.values())))
    return [{name: plain(column[i]) for name, column in columns.items()} for i in range(count)]


def asked(store: Any, operation: str, request: dict[str, Any], name: str) -> operations.Answer:
    """The composed call, given the request as the API's body has it."""
    if operation == "matrix":
        return operations.matrix(store, request["variants"], name=name,
                                 **{k: v for k, v in request.items() if k == "fill"})
    if operation == "reflookup":
        return operations.reflookup(store, request["variants"], name=name)
    given = {k: v for k, v in request.items() if k in ("r2", "kb")}
    if operation == "proxies":
        return operations.proxies(store, request["variants"], name=name, **given)
    return operations.clump(store, request["variants"], request["scores"], name=name, **given)


@pytest.mark.parametrize(
    ("case", "key", "operation", "request_"),
    [pytest.param(*case, id=case[0], marks=[pytest.mark.genotype] if case[1] in GENOTYPE else [])
     for case in CASES],
)
def test_the_operation_answers_as_the_api_does(
    stores: dict[str, Any], case: str, key: str, operation: str, request_: dict[str, Any]
) -> None:
    expected = EXPECTED_CASES[case]
    store = stores["get"](key)
    outcome = expected["outcome"]
    if outcome == "answered":
        answer = asked(store, operation, request_, NAMES[key])
        assert rows(answer) == expected["rows"]
        assert json.loads(json.dumps(dict(answer.metadata))) == expected["metadata"]
        return
    if outcome == "invalid":
        with pytest.raises(InputError) as raised:
            asked(store, operation, request_, NAMES[key])
        assert str(raised.value) == OURS.get(case, expected["message"])
        return
    with pytest.raises(Refusal) as refused:
        asked(store, operation, request_, NAMES[key])
    error = refused.value
    assert error.reason.value == expected["reason"]
    assert error.detail.replace(store.release_id, "{location}") == expected["message"]
    if outcome == "failed":
        assert isinstance(error.__cause__, ValueError), "the reader's own error, chained"
    assert error.chromosome == expected.get("chromosome")


def test_every_case_has_an_expected_answer_and_the_table_covers_every_outcome() -> None:
    assert sorted(EXPECTED_CASES) == sorted(case[0] for case in CASES)
    outcomes = {answer["outcome"] for answer in EXPECTED_CASES.values()}
    assert outcomes == {"answered", "invalid", "refused", "failed"}


def test_the_expected_answers_were_written_by_the_base_commit_s_reader() -> None:
    written = json.loads(Path(EXPECTED).read_text(encoding="utf-8"))
    assert written["ogdb_api"] == "b1cd167"
    assert "g987d806" in written["ogquery"]
