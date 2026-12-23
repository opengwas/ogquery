"""The parity table of `ogquery.ld.operations` (ogquery#80): requests, and the stores they ask.

`generate.py` answers each with ogdb-api `b1cd167`'s own code over the base commit's ogquery and
writes `expected.json`; `test_operation_parity.py` asks `ogquery.ld.operations` the same and
compares. A case is (id, store, operation, request), the request as the API's body has it, less
the store choice. The stores are the 0.4.0 contract bundle's LD Store and Genotype Store (MT read
from its own mask) and `test_genotype_masks`' store (Y from its males), each placed under a
directory of its own and named as ogdb-api names a store it serves by path: its directory's name.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CONTRACT_LD = HERE.parent.parent / "contract" / "0.4.0" / "ld"
EXPECTED = HERE / "expected.json"

#: What ogdb-api calls each store: `store_name`, its directory's name without `.store`.
NAMES = {"ld_store": "ld_store", "genotype_store": "genotype_store", "masked": "genotype-store"}
#: The stores read through the `genotype` extra.
GENOTYPE = frozenset({"genotype_store", "masked"})


def place(key: str, tree: Path) -> Path:
    """A copy of the store `key` under `tree`, readable: the Genotype Store's pinned inputs carry
    the mtimes it records, which git does not keep."""
    tree.mkdir(parents=True, exist_ok=True)
    if key == "ld_store":
        return Path(shutil.copytree(CONTRACT_LD / "ld_store", tree / "ld_store"))
    if key == "genotype_store":
        shutil.copytree(CONTRACT_LD / "genotypes", tree / "genotypes")
        store = Path(shutil.copytree(CONTRACT_LD / "genotype_store", tree / "genotype_store"))
        document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
        for fileset in document["attributes"]["genotype_store"]["filesets"]:
            for name in ("pgen", "psam", "pvar"):
                pin = fileset[name]
                os.utime(store / pin["path"], ns=(pin["mtime_ns"], pin["mtime_ns"]))
        return store
    from test_genotype_masks import write_store

    return Path(write_store(tree))


ONE = ["1:600001:T:A", "1:600251:C:G", "1:601002:G:C", "1:602003:C:T", "1:603004:A:C",
       "1:603254:G:C", "1:604005:T:C", "1:605006:G:T", "1:606007:C:A", "1:606257:T:C",
       "1:607008:A:G", "1:608009:T:G", "1:609010:G:A", "1:609260:A:G", "1:610011:C:G",
       "1:611012:A:T", "1:612013:T:A", "1:612263:C:G", "1:612513:T:TGATCGATCGAA", "1:613014:G:C"]
TWO = ["2:10001:T:A", "2:10251:C:G", "2:12003:C:T", "2:13004:A:C", "2:13254:G:C"]
X = ["X:94825:T:A", "X:95075:C:G", "X:95826:G:C"]
MT = ["MT:1001:T:A", "MT:1251:C:G", "MT:2002:G:C", "MT:3003:C:T"]
MASKED_X = ["X:30000000:A:C", "X:30100000:A:C", "X:34000000:A:C"]
MASKED_Y = ["Y:15000000:A:C", "Y:15100000:A:C", "Y:15200000:A:C", "Y:19000000:A:C"]
#: Absent from every store: a position none holds, on a chromosome each holds.
ABSENT = "1:999:A:C"


def scores(n: int) -> list[float]:
    """Distinct, finite scores ≥ 0, strongest neither first nor last."""
    return [float((7 * i) % (n + 3)) + 0.5 for i in range(n)]


CASES: list[tuple[str, str, str, dict[str, Any]]] = [
    # matrix
    ("matrix", "ld_store", "matrix", {"variants": [*ONE[:6], *TWO[:2], ABSENT]}),
    ("matrix-fill", "ld_store", "matrix", {"variants": [*ONE[:4], ABSENT], "fill": 0.0}),
    ("matrix-canonical", "ld_store", "matrix", {"variants": ["chr1:600001:t:a", "1:600251:c:g"]}),
    ("matrix-not-held", "ld_store", "matrix", {"variants": [*ONE[:3], *MASKED_Y[:2]]}),
    ("matrix-none-held", "ld_store", "matrix", {"variants": MASKED_Y[:2]}),
    ("matrix-par-y", "ld_store", "matrix", {"variants": [ONE[0], "Y:20000:A:C"]}),
    ("matrix-par2-y", "masked", "matrix", {"variants": ["Y:57000000:A:C", *MASKED_Y]}),
    ("matrix-rsid", "ld_store", "matrix", {"variants": [ONE[0], "rs123"]}),
    ("matrix-not-normal", "ld_store", "matrix", {"variants": ["1:600001:TA:AA"]}),
    ("matrix-malformed", "ld_store", "matrix", {"variants": ["1:abc:A:C"]}),
    ("matrix-not-primary", "ld_store", "matrix", {"variants": ["HLA-A:5:A:C"]}),
    ("matrix-long", "ld_store", "matrix", {"variants": ["1:" + "9" * 80 + ":A"]}),
    ("matrix-duplicate", "ld_store", "matrix", {"variants": [ONE[0], "chr1:600001:t:a"]}),
    ("matrix-empty", "ld_store", "matrix", {"variants": []}),
    ("matrix-fill-inf", "ld_store", "matrix", {"variants": ONE[:2], "fill": math.inf}),
    ("matrix-swapped", "ld_store", "matrix", {"variants": [ONE[0], "1:600251:G:C"]}),
    ("matrix-mt", "genotype_store", "matrix", {"variants": [*MT, *ONE[:3]]}),
    ("matrix-y", "masked", "matrix", {"variants": [*MASKED_X, *MASKED_Y]}),
    # reflookup
    ("reflookup", "ld_store", "reflookup", {"variants": [ONE[0], ABSENT, TWO[0], "X:5:A:C"]}),
    ("reflookup-not-held", "ld_store", "reflookup", {"variants": [ONE[0], "MT:1001:T:A"]}),
    ("reflookup-none-held", "ld_store", "reflookup", {"variants": ["MT:1001:T:A"]}),
    ("reflookup-swapped", "ld_store", "reflookup", {"variants": ["1:600001:A:T"]}),
    # proxies
    ("proxies", "ld_store", "proxies", {"variants": [*ONE[:3], TWO[0], ABSENT]}),
    ("proxies-r2-kb", "ld_store", "proxies", {"variants": ONE[:5], "r2": 0.2, "kb": 100}),
    ("proxies-r2-none", "ld_store", "proxies", {"variants": ONE[:2], "r2": None}),
    ("proxies-below-t-far", "ld_store", "proxies", {"variants": ONE[:2], "r2": 0.05, "kb": 5000}),
    ("proxies-below-t-partner", "ld_store", "proxies",
     {"variants": ONE[:2], "r2": 0.001, "kb": 1000}),
    ("proxies-over-far", "ld_store", "proxies", {"variants": ONE[:2], "kb": 10001}),
    ("proxies-kb-negative", "ld_store", "proxies", {"variants": ONE[:2], "kb": -1}),
    ("proxies-r2-over-one", "ld_store", "proxies", {"variants": ONE[:2], "r2": 1.5}),
    ("proxies-not-held", "ld_store", "proxies", {"variants": [ONE[0], "MT:1001:T:A"]}),
    ("proxies-coverage-first", "ld_store", "proxies", {"variants": MT[:2], "r2": 0.001}),
    ("proxies-mt", "genotype_store", "proxies", {"variants": [*MT, ONE[0]], "r2": 0.2}),
    ("proxies-mt-below", "genotype_store", "proxies",
     {"variants": [*MT, ONE[0]], "r2": 0.12, "kb": 5000}),
    ("proxies-y-below", "masked", "proxies", {"variants": MASKED_Y, "r2": 0.05, "kb": 5000}),
    ("proxies-y", "masked", "proxies", {"variants": [*MASKED_X, *MASKED_Y], "r2": 0.3}),
    # clump
    ("clump", "ld_store", "clump", {"variants": [*ONE, *TWO, ABSENT], "scores": scores(26)}),
    ("clump-r2-kb", "ld_store", "clump",
     {"variants": [*ONE, *X], "scores": scores(23), "r2": 0.2, "kb": 500}),
    ("clump-scores-short", "ld_store", "clump", {"variants": ONE[:3], "scores": [1.0, 2.0]}),
    ("clump-score-negative", "ld_store", "clump", {"variants": ONE[:2], "scores": [1.0, -1.0]}),
    ("clump-score-nan", "ld_store", "clump", {"variants": ONE[:2], "scores": [1.0, math.nan]}),
    ("clump-threshold-before-scores", "ld_store", "clump",
     {"variants": ONE[:2], "scores": [1.0, -1.0], "r2": 0.05, "kb": 5000}),
    ("clump-over-far", "ld_store", "clump",
     {"variants": ONE[:2], "scores": [1.0, 2.0], "kb": 20000}),
    ("clump-none-held", "ld_store", "clump",
     {"variants": MASKED_Y[:2], "scores": [1.0, 2.0], "r2": 0.05}),
    ("clump-not-held", "ld_store", "clump",
     {"variants": [*ONE[:4], "MT:1001:T:A"], "scores": scores(5)}),
    ("clump-mt", "genotype_store", "clump", {"variants": [*ONE[:8], *MT], "scores": scores(12)}),
    ("clump-mt-only", "genotype_store", "clump", {"variants": MT, "scores": scores(4)}),
    ("clump-mt-below", "genotype_store", "clump",
     {"variants": [*ONE[:2], *MT], "scores": scores(6), "r2": 0.12, "kb": 5000}),
    ("clump-mt-given", "genotype_store", "clump",
     {"variants": [*ONE[:8], *MT], "scores": scores(12), "r2": 0.3, "kb": 1000}),
    ("clump-y", "masked", "clump",
     {"variants": [*MASKED_X, *MASKED_Y], "scores": scores(7)}),
    ("clump-y-below", "masked", "clump",
     {"variants": [*MASKED_X, *MASKED_Y], "scores": scores(7), "r2": 0.05, "kb": 5000}),
    ("clump-par-y", "masked", "clump",
     {"variants": [*MASKED_Y, "Y:2781479:A:C"], "scores": scores(5)}),
]
