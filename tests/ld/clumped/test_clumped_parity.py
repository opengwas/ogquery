"""`ogquery.clumped` answers and refuses clumped top hits as ogdb-api `b1cd167` does (ogquery#84).

Each case of `clumped_cases` is asked of `ogquery.clumped.answer` and compared with what the API's
own app gave (`expected.json`, written by `generate.py`): its rows, in its order, and its
`metadata.clump`, or its refusal. An LD resource the API serves and the request does not name is a
Local Source's `ld_stores`, one it names `ld_store`. What is left out is the API's own: `ld_id`, a
served resource's catalogue number, and, of a job answered from stored Clumps alone, the
`kb_source` and `kb_capped` it carries only when it was queued for the LD worker too.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from clumped_cases import CASES, EXPECTED, RECORDED, Case, ld_resource, release

import ogquery.ld
from ogquery import clumped
from ogquery.digests import CROSS_MACHINE_RTOL
from ogquery.ld import Refusal
from ogquery.release import open_release

EXPECTED_CASES: dict[str, Any] = json.loads(EXPECTED.read_text(encoding="utf-8"))["cases"]
STORE = "OGS-00001"


@pytest.fixture(scope="module")
def ld_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Callable[[str], Any]]:
    """Each LD resource, placed and opened on first use, once."""
    tree = tmp_path_factory.mktemp("clumped-ld")
    opened: dict[str, Any] = {}

    def get(kind: str) -> Any:
        if kind not in opened:
            opened[kind] = ogquery.ld.open(ld_resource(kind, tree / kind))
        return opened[kind]

    yield get
    for store in opened.values():
        store.close()


def plain(value: Any) -> Any:
    """A cell as the API's JSON holds it: NaN, and the Store's missing marker, are null there."""
    value = value.item() if isinstance(value, np.generic) else value
    return None if value == "." or (isinstance(value, float) and math.isnan(value)) else value


def same(key: str, ours: Any, theirs: Any) -> bool:
    """Whether a cell is the API's: `pval` and `log10_p` within `CROSS_MACHINE_RTOL`, since
    `expected.json` was written on another machine; every other value exactly."""
    if key in ("pval", "log10_p") and ours is not None and theirs is not None:
        return math.isclose(ours, theirs, rel_tol=CROSS_MACHINE_RTOL)
    return bool(ours == theirs)


def ask(case: Case, path: Path, store: Any) -> dict[str, Any]:
    """`case` asked of `ogquery.clumped.answer`, shaped as `expected.json` holds the API's."""
    resource: dict[str, Any] = {}
    if store is not None:
        resource = (
            {"ld_store": store, "name": case.ld} if case.named
            else {"ld_stores": {"EUR": store}, "names": {"EUR": case.ld}}
        )
    with open_release(path).query() as query:
        try:
            found = clumped.answer(query, case.analyses, **case.clump, **case.body, **resource)
        except Refusal as exc:
            return {"reason": exc.reason.value, "message": exc.detail, "analyses": exc.analyses}
        rows = [
            {key: plain(value) for key, value in row.items()}
            | {"clump_size": int(size), "clump_source": source}
            for row, size, source in zip(
                query.resolve(found.leads, include_variant_info=True),
                found.clump_size, found.clump_source, strict=True,
            )
        ]
    return {"rows": rows, "truncated": found.truncated, "clump": found.metadata()}


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=c.id, marks=[pytest.mark.genotype] if c.ld == RECORDED else [])
     for c in CASES],
)
def test_the_answer_is_the_data_apis(
    case: Case, tmp_path: Path, ld_store: Callable[[str], Any]
) -> None:
    expected = EXPECTED_CASES[case.id]
    got = ask(
        case, release(case.release, tmp_path / "release"),
        None if case.ld is None else ld_store(case.ld),
    )
    if expected["outcome"] == "refused":
        if expected["error"] == "ld_ancestry_unserved":
            assert got["reason"] == "ld_resource_required"
            assert [
                {"analysis": f"{STORE}:{one}", "ancestry": ancestry or "Unassigned"}
                for one, ancestry in got["analyses"].items()
            ] == expected["analyses"]
        else:
            assert (got["reason"], got["message"]) == (expected["reason"], expected["message"])
        return
    assert "rows" in got, got
    assert len(got["rows"]) == len(expected["rows"])
    for row, theirs in zip(got["rows"], expected["rows"], strict=True):
        assert row.keys() <= theirs.keys()
        assert [key for key in row if not same(key, row[key], theirs[key])] == []
        # The API names the row's release, and gives a column the layout does not store as null.
        assert {key for key in theirs.keys() - row.keys() if theirs[key] is not None} == {
            "store_id", "release_id"}
    assert got["truncated"] == expected["truncated"]
    clump = expected["clump"]
    for report in clump["analyses"].values():
        assert report.pop("ld_id") is None
    if clump["source"] == "stored":
        clump.pop("kb_source", None)
        clump.pop("kb_capped", None)
    assert got["clump"] == clump


def test_every_case_was_answered_by_the_api() -> None:
    assert set(EXPECTED_CASES) == {case.id for case in CASES}
    assert {case["outcome"] for case in EXPECTED_CASES.values()} == {"answered", "refused"}
    assert all(c.get("status", 422) == 422 for c in EXPECTED_CASES.values())
