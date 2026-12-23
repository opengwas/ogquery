"""Write `expected.json`: what ogdb-api `b1cd167` answers to each request of `operation_cases`.

Run once, by hand, in an environment holding the base commit's ogquery (`987d806`), pydantic and
fastapi, with that commit's `ogquery/` and the ogdb-api archive first on the path:

    git archive 987d806 ogquery | tar -x -C BASE
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=BASE:OGDB_API python tests/ld/operations/generate.py

It follows `main.py` `submit_ld` (validate, choose, resolve the window, judge, build the job's
payload) and `ld_jobs.py` `_run` over `ld_operations`, calling the API's own functions; nothing
here judges or answers. The store is chosen by name, the one ogdb-api gives a store it serves by
path (`ld_registry._info`). What each case records:

- `invalid`: the 400's message (`invalid_query_message`, copied from `main.py` below);
- `refused`: the 422's `reason` and `message`, and `chromosome` where the body names one;
- `failed`: a job's refusal, its `reason` and `message` (`ld_jobs.refusal_detail`);
- `answered`: the job's rows and metadata, as the worker returns them (before the store's facts).

A message that names where the store was opened, which differs from run to run, names
`{location}` there instead.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for directory in (HERE, HERE.parent, HERE.parent / "contract"):
    sys.path.append(str(directory))

from ogdb_api.ld_jobs import LD_OPERATIONS, LDRefusalError, _run  # noqa: E402
from ogdb_api.ld_models import (  # noqa: E402
    clump_r2_by_chromosome,
    parameters,
    refusal,
    validate_ld,
    with_window,
)
from ogdb_api.ld_registry import _info  # noqa: E402
from operation_cases import CASES, EXPECTED, place  # noqa: E402

import ogquery  # noqa: E402
import ogquery.ld  # noqa: E402


def invalid_query_message(exc: ValueError) -> str:
    """`main.py` `invalid_query_message`, b1cd167: pydantic's first problem, else the error."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        first = errors()[0]
        where = ".".join(str(part) for part in first.get("loc", ()))
        message = str(first.get("msg", "invalid value")).removeprefix("Value error, ")
        return f"{where}: {message}" if where else message
    return str(exc)


def answer(operation: str, request: dict[str, Any], info: Any, store: Any) -> dict[str, Any]:
    """`submit_ld`, then `run_ld_job`'s `_run`, for one request."""
    endpoint = f"/api/ld/{operation}"
    try:
        validated = validate_ld(endpoint, {**request, "store": info.name}, clump_max=None)
    except ValueError as exc:
        return {"outcome": "invalid", "message": invalid_query_message(exc)}
    resolved, kb_source = with_window(endpoint, validated, info)
    refused = refusal(endpoint, resolved, info)
    if refused is not None:
        return {"outcome": "refused", "reason": refused["reason"], "message": refused["message"],
                **({"chromosome": refused["chromosome"]} if "chromosome" in refused else {})}
    clump_defaults: dict[str, Any] = {}
    if endpoint == "/api/ld/clump":
        clump_defaults = {"kb_source": kb_source,
                          "r2_source": "user" if validated.r2 is not None else "default",
                          **({"r2_by_chromosome": clump_r2_by_chromosome(validated, info)}
                             if validated.r2 is None else {})}
        kb_source = None
    payload = {**parameters(resolved), **({"kb_source": kb_source} if kb_source else {}),
               **clump_defaults, "endpoint": endpoint}
    try:
        rows, metadata = _run(LD_OPERATIONS[endpoint], store, payload, None, info)
    except LDRefusalError as exc:
        detail = exc.error_detail
        return {"outcome": "failed", "reason": detail["reason"], "message": detail["message"]}
    return {"outcome": "answered", "rows": rows, "metadata": metadata}


def main() -> None:
    expected: dict[str, Any] = {"ogquery": ogquery.__version__, "ogdb_api": "b1cd167", "cases": {}}
    with tempfile.TemporaryDirectory() as scratch:
        opened: dict[str, tuple[Any, Any, str]] = {}
        for case, key, operation, request in CASES:
            if key not in opened:
                path = place(key, Path(scratch) / key)
                store = ogquery.ld.open(path)
                ancestry = str(store.provenance["panel"]["ancestry"])
                opened[key] = (_info(ancestry, str(path)), store, str(path))
            info, store, location = opened[key]
            got = answer(operation, request, info, store)
            if "message" in got:
                got["message"] = got["message"].replace(location, "{location}")
            expected["cases"][case] = got
        for _, store, _ in opened.values():
            store.close()
    EXPECTED.write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
