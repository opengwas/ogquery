"""A native 0.4.0 Store with stored Clumps and CPRA identity, for the `top-hits` tests (#50).

`dense_observed` as 0.4.0, its Analysis `a` holding the Test Panel's known pair (MEMBER at row 0,
LEAD at row 1, z -11) as a clump and four hits absent from the LD Store; `second_clumped` says
whether the second Analysis is clumped too (all absent) or has no stored Clumps.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import zarr
from contract_reader import RELEASES
from format_0_4 import copy_as_0_4
from test_clumped_top_hits_040 import _assign_ancestry, _fixture_entry, _write_clumps
from test_clumped_top_hits_cpra import _plant_pair

MEMBER = "21:26000772:A:C"
LEAD = "21:26027634:G:C"
VARIANTS = [0, 100, 200, 300, 400, 500]


def native_clumped(tmp_path: Path, *, second_clumped: bool = True) -> Path:
    path = copy_as_0_4(RELEASES / "dense_observed", tmp_path)
    _assign_ancestry(path, "a")
    _plant_pair(path, VARIANTS[1], 1)
    lead = [1, 1, -1, -1, -1, -1]
    codes = [-408, 511, -32768, -32768, -32768, -32768]
    second = [-1] * 6 if second_clumped else [-4] * 6
    _write_clumps(
        path,
        lead + second,
        codes + [-32768] * 6,
        {**_fixture_entry(), "name": "cpra-test"},
    )
    if not second_clumped:  # no Assigned Ancestry, and none recorded for Unassigned ones
        table = path / "analyses.tsv"
        with table.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            columns, rows = list(reader.fieldnames or []), list(reader)
        rows[1]["assigned_ancestry"] = ""
        with table.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, columns, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    return path


def tier_z(path: Path) -> np.ndarray:
    return np.asarray(zarr.open_group(path / "data.zarr", mode="r")["top_hits/p_5e_08/z"][:])
