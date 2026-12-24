"""Write `expected.json`: what ogdb-api `b1cd167` answers to each request of `clumped_cases`.

Run once, by hand, in an environment holding ogdb-api's requirements and httpx, with the base
commit's `ogquery/` (`0579a90`) and the ogdb-api archive first on the path:

    git archive 0579a90 ogquery | tar -x -C BASE
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=BASE:OGDB_API python tests/ld/clumped/generate.py

It drives the API's own app, as its `tests/test_stored_clumps.py` does: a catalogue naming each
Analysis's Assigned Ancestry, the request posted to `/api/tophits`, the data worker, then the LD
worker where the job goes on to it. Nothing here decides or answers. ogdb-api pins ogquery 0.16,
whose stored Clumps did not answer a threshold that cut their rows; the base commit's do
(ogquery#50), so these are the API's answers over the ogquery it moves to.

Each case records `refused`, the 4xx's body, or `answered`, the job's rows and the metadata a
clumped answer adds. The release's key, which the API writes for a job of several, is taken off.
"""

from __future__ import annotations

import asyncio
import csv
import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
for directory in ("ld/clumped", "ld/operations", "ld", "unit", "contract"):
    sys.path.append(str(TESTS / directory))

from clumped_cases import CASES, EXPECTED, Case, ld_resource, release  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from ogdb_api.config import Settings  # noqa: E402
from ogdb_api.jobs import DATA_LANE, LD_LANE, MemoryJobStore  # noqa: E402
from ogdb_api.ld_jobs import run_ld_job  # noqa: E402
from ogdb_api.main import create_app  # noqa: E402
from ogdb_api.operations import _run_job  # noqa: E402

import ogquery  # noqa: E402

HEADERS = {"Authorization": "Bearer key", "X-OGDB-User": "test-user"}
STORE = "OGS-00001"


def catalogue(root: Path, rows: list[dict[str, str]]) -> None:
    """The tables the API's discovery and lookups read, holding this release's Analyses."""
    directory = root / "versions" / "v1"
    directory.mkdir(parents=True)
    with sqlite3.connect(directory / "catalog.sqlite") as connection:
        connection.executescript("""
            CREATE TABLE catalog_meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE stores (store_id TEXT PRIMARY KEY, n_analyses INTEGER,
                                 access_posture TEXT, superseded_by TEXT, format_version TEXT);
            CREATE TABLE selection (store_id TEXT PRIMARY KEY, decision TEXT, reason TEXT);
            CREATE TABLE analyses (id TEXT PRIMARY KEY, store_id TEXT, analysis_id TEXT,
                                   status TEXT DEFAULT 'validated', listed INTEGER,
                                   analysis_label TEXT, assigned_ancestry TEXT);
            CREATE VIEW listed_analyses AS SELECT * FROM analyses WHERE listed = 1;
        """)
        connection.executemany("INSERT INTO catalog_meta VALUES (?, ?)",
                               [("version", "v1"), ("built_at", "2026-11-07T13:00:44+00:00")])
        connection.execute("INSERT INTO selection VALUES (?, 'listed', 'the live generation')",
                           (STORE,))
        connection.execute("INSERT INTO stores VALUES (?, ?, 'public', NULL, '0.4.0')",
                           (STORE, len(rows)))
        connection.executemany(
            "INSERT INTO analyses (id, store_id, analysis_id, listed, assigned_ancestry) "
            "VALUES (?, ?, ?, 1, ?)",
            [(f"{STORE}:{row['analysis_id']}", STORE, row["analysis_id"],
              row["assigned_ancestry"] or None) for row in rows])
    (root / "current").symlink_to(Path("versions") / "v1")


def served(kind: str, tree: Path) -> Path:
    """The release `kind`, laid out as the API discovers one, and its catalogue."""
    root = tree / "stores" / STORE
    root.mkdir(parents=True)
    path = release(kind, root / "store.opengwasdb")
    for part in (path, path / "dense"):  # a Hybrid's Dense Component is named with it
        if (part / "manifest.json").exists():
            manifest = json.loads((part / "manifest.json").read_text(encoding="utf-8"))
            manifest.update(store_id=STORE, release_id=STORE)
            (part / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "records").mkdir()
    for name, body in (("register.json", {"published_store": str(path)}),
                       ("validate.json", {"stdout": "valid\n"})):
        (root / "records" / name).write_text(json.dumps(
            {"store_id": STORE, "success": True, "exit_code": 0, **body}), encoding="utf-8")
    with open(path / "analyses.tsv", encoding="utf-8", newline="") as handle:
        catalogue(tree / "catalog", list(csv.DictReader(handle, delimiter="\t")))
    return tree


def answer(case: Case, tree: Path) -> dict[str, Any]:
    """The request submitted, and its job run as the API's two kinds of worker run it."""
    served(case.release, tree)
    stores = () if case.ld is None else (("EUR", str(ld_resource(case.ld, tree / "ld"))),)
    app = create_app(Settings(api_key="key", redis_url="memory://", ld_stores=stores,
                              catalog_root=str(tree / "catalog"), store_root=str(tree / "stores")))
    app.state.jobs = MemoryJobStore()
    client = TestClient(app)
    clump = {**case.clump, **({"ancestry": "EUR"} if case.named else {})}
    response = client.post("/api/tophits", headers=HEADERS, json={
        "analyses": [f"{STORE}:{one}" for one in case.analyses], "clump": clump, **case.body})
    if response.status_code != 202:
        body = response.json()
        return {"outcome": "refused", "status": response.status_code,
                **{key: body[key] for key in ("error", "reason", "message", "analyses")
                   if key in body}}
    job_id = response.json()["job_id"]
    asyncio.run(_run_job(app, app.state.jobs.claim("data", 60, DATA_LANE), "data"))
    if app.state.jobs.get(job_id).status == "queued":
        asyncio.run(run_ld_job(app, app.state.jobs.claim("ld", 60, LD_LANE), "ld"))
    status = client.get(f"/api/jobs/{job_id}", headers=HEADERS).json()
    if status["status"] != "succeeded":
        raise RuntimeError(f"{case.id}: the job {status['status']}: {status.get('error')}")
    page = client.get(status["result"]["result_url"], headers=HEADERS).json()
    metadata = status["result"]["metadata"]
    found = metadata["clump"]
    found["stored"] = next(iter(found["stored"].values()), {})
    if "kb_capped" in found:
        found["kb_capped"] = next(iter(found["kb_capped"].values()), {})
    found["analyses"] = {key.split(":", 1)[1]: value for key, value in found["analyses"].items()}
    rows = [json.loads(line) for line in page["ndjson"].splitlines()]
    return {"outcome": "answered", "rows": rows, "truncated": metadata["truncated"],
            "clump": found}


def main() -> None:
    expected: dict[str, Any] = {"ogquery": ogquery.__version__, "ogdb_api": "b1cd167", "cases": {}}
    for case in CASES:
        with tempfile.TemporaryDirectory() as scratch:
            expected["cases"][case.id] = answer(case, Path(scratch))
    EXPECTED.write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
