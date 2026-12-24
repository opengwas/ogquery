"""The parity table of `ogquery.clumped` (ogquery#84): requests, the releases they ask and the
LD resource each is asked beside.

`generate.py` answers each with ogdb-api `b1cd167`'s own app over the base commit's ogquery and
writes `expected.json`; `test_clumped_parity.py` asks `ogquery.clumped` the same and compares. The
releases are the 0.4.0 contract bundle's, whose stored Clumps record the bundle's Genotype Store
(MT read from its own mask), and copies of them changed in one way (`release`).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import operation_cases
from test_clumped_top_hit_query import remove_stored_clumps

HERE = Path(__file__).resolve().parent
RELEASES = HERE.parent.parent / "contract" / "0.4.0" / "releases"
EXPECTED = HERE / "expected.json"
CLUMPS = "data.zarr/top_hits/p_5e_08/clumps/default"
#: The release each kind is copied from, where the kind is not a release's own name.
COPIED = {
    "unclumped": "dense_completed", "recorded_10000": "dense_completed",
    "unassigned_as_eur": "dense_completed",
}
#: The LD resources, by kind: the one the Clumps record, another, and that one reaching 5 Mb.
RECORDED, OTHER, SHORT = "genotype_store", "ld_store", "short_reach"
SHORT_FAR_BP = 5_000_000


@dataclass(frozen=True)
class Case:
    """`clump` is the API's `clump`, less the choice of LD resource; `ld` is the resource served
    for EUR, or None; `named` says whether the request names it."""

    id: str
    release: str
    analyses: tuple[str, ...]
    ld: str | None = None
    named: bool = False
    clump: dict[str, Any] = field(default_factory=dict)
    body: dict[str, Any] = field(default_factory=dict)


CASES = [
    # From stored Clumps: no LD resource, on every layout.
    *(Case(f"stored-{name}", name, ("a", "b"))
      for name in ("dense_completed", "dense_observed", "ragged_completed", "ragged_observed",
                   "hybrid_completed", "hybrid_observed")),
    Case("stored-no-hits", "hybrid_completed", ("b", "d")),
    Case("stored-recorded-settings", "dense_completed", ("a", "b"), clump={"kb": 8000}),
    # The divergence ogquery#84 names: matched, so read as stored whatever the threshold.
    Case("stored-stricter-recorded-kb", "ragged_observed", ("a",), clump={"kb": 8000},
         body={"threshold": 1e-10}),
    Case("stored-stricter", "hybrid_completed", ("a", "b"), body={"threshold": 1e-10}),
    Case("stored-recorded-10000", "recorded_10000", ("a", "b")),
    Case("stored-limit", "dense_completed", ("a", "b"), body={"limit": 2}),
    Case("stored-observed-only", "dense_completed", ("a", "b"), body={"observed_only": True}),
    Case("stored-named", "dense_completed", ("a", "b"), RECORDED, True),
    Case("stored-named-stricter", "dense_completed", ("a", "b"), RECORDED, True,
         body={"threshold": 1e-10}),
    Case("stored-served", "dense_completed", ("a", "b"), OTHER),
    Case("stored-unassigned-as", "unassigned_as_eur", ("a", "c")),
    # On the fly.
    Case("computed-r2", "dense_completed", ("a", "b"), RECORDED, clump={"r2": 0.3}),
    Case("computed-kb", "hybrid_completed", ("a", "b"), RECORDED, clump={"kb": 1000}),
    Case("computed-other-store", "dense_completed", ("a", "b"), OTHER, True),
    Case("computed-looser", "ragged_completed", ("a", "b"), RECORDED, body={"threshold": 5e-6}),
    Case("computed-unclumped", "unclumped", ("a", "b"), OTHER),
    Case("computed-limit", "unclumped", ("a", "b"), RECORDED, body={"limit": 2}),
    Case("computed-no-hits", "hybrid_completed", ("b", "d"), OTHER, True),
    Case("computed-recorded-10000", "recorded_10000", ("a",), OTHER, True),
    Case("computed-capped", "dense_completed", ("a", "b"), SHORT, True),
    Case("computed-unassigned-named", "dense_completed", ("c",), OTHER, True),
    Case("mixed-unassigned-named", "dense_completed", ("a", "b", "c"), RECORDED, True),
    # Refused.
    Case("refused-unassigned", "dense_completed", ("a", "c"), RECORDED),
    Case("refused-unassigned-as-r2", "unassigned_as_eur", ("c",), RECORDED, clump={"r2": 0.3}),
    Case("refused-over-far", "dense_completed", ("a",), RECORDED, clump={"kb": 20000}),
    Case("refused-over-far-capped", "dense_completed", ("a",), SHORT, True, {"kb": 8000}),
    Case("refused-below-t-far", "dense_completed", ("a",), RECORDED, clump={"r2": 0.05}),
    Case("refused-r2-over-one", "dense_completed", ("a",), RECORDED, clump={"r2": 1.5}),
]


def _edited(release: Path, change: Any) -> None:
    path = release / CLUMPS / "zarr.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document["attributes"]["clumps"])
    path.write_text(json.dumps(document), encoding="utf-8")


def release(kind: str, path: Path) -> Path:
    """A copy at `path` of the release `kind`: a contract release, or one changed so that it has no
    Clumps, records the 10,000 kb window (opengwasdb before #566), or records its Unassigned
    Analysis `c` clumped as EUR, its one hit a lone lead."""
    shutil.copytree(RELEASES / COPIED.get(kind, kind), path)
    if kind == "unclumped":
        remove_stored_clumps(path, hybrid=False)
    elif kind == "recorded_10000":
        _edited(path, lambda clumps: clumps.update(kb=10_000))
    elif kind == "unassigned_as_eur":
        import zarr

        _edited(path, lambda clumps: clumps.update(unassigned_as="EUR"))
        default = zarr.open_group(str(path / CLUMPS), mode="r+")
        default["lead"][-1] = 0
        default["r"][-1] = 511
    return path


def ld_resource(kind: str, tree: Path) -> Path:
    """The LD resource `kind`, placed under `tree` and named by its kind."""
    if kind != SHORT:
        return operation_cases.place(kind, tree)
    path = tree / SHORT
    operation_cases.place(OTHER, tree).rename(path)
    document = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
    document["attributes"]["ld_store"]["far_bp"] = SHORT_FAR_BP
    # The memory-mapped lookup pins the record it was made from; without it the tables answer.
    del document["attributes"]["cpra_mmap"]
    shutil.rmtree(path / "variants" / "cpra_mmap")
    (path / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    return path
