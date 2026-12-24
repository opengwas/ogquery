"""Kind dispatch, immutable inputs and query refusals at ogquery.ld.open (opengwas/ogld#91).

The read parts of opengwasdb `964ac1b2`'s `tests/ld/test_genotype_refusals.py`
(opengwas/ogquery#11), on the committed Genotype Store. What needs a build -- validation of an
edited sidecar, a sidecar built and moved with its inputs -- stays there; a missing pgenlib is
`test_genotype_extra.py`'s, which names this package's extra.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from support import TEST_STORE

import ogquery.ld
from ogquery.ld.store import StoreReader

pytestmark = pytest.mark.genotype


def test_kind_dispatch_and_explicit_wrong_kind_refusals(genotype_store: Path) -> None:
    from ogquery.ld.genotypes.reader import GenotypeReader

    assert isinstance(ogquery.ld.open(genotype_store)._reader, GenotypeReader)
    assert type(ogquery.ld.open(TEST_STORE)._reader) is StoreReader
    with pytest.raises(ogquery.ld.InputError, match="LD Store"):
        StoreReader.open(genotype_store)
    with pytest.raises(ogquery.ld.InputError, match="Genotype Store"):
        GenotypeReader.open(TEST_STORE)


@pytest.mark.parametrize("fault", ["missing", "size"])
def test_changed_or_missing_pgen_is_named_on_open(
    genotype_store: Path, tmp_path: Path, fault: str
) -> None:
    import genotype_answers

    copy = genotype_answers.place(tmp_path)
    genotype_answers.edit_pin(copy, fault)
    with pytest.raises(ogquery.ld.InputError, match=rf"pgen.*{fault}"):
        ogquery.ld.open(copy)


def test_a_copy_whose_files_carry_new_times_answers_as_the_store_does(
    genotype_store: Path, tmp_path: Path
) -> None:
    """A copy, a download or an install changes a file's modification time and not its content,
    so an open compares sizes and not times (opengwas/ogquery#63)."""
    import genotype_answers

    copy = genotype_answers.place(tmp_path)
    record = json.loads((copy / "zarr.json").read_text(encoding="utf-8"))
    for fileset in record["attributes"]["genotype_store"]["filesets"]:
        for name in ("pgen", "psam", "pvar"):
            path = copy / fileset[name]["path"]
            os.utime(path)
            assert path.stat().st_mtime_ns != fileset[name]["mtime_ns"]
    ask = genotype_answers.QUESTIONS["matrix"]
    arrays, values = genotype_answers.answer(ogquery.ld.open, copy, ask)
    expected_arrays, expected_values = genotype_answers.answer(
        ogquery.ld.open, genotype_store, ask
    )
    assert "refusal" not in values and values == expected_values
    assert arrays.keys() == expected_arrays.keys()
    for key, array in expected_arrays.items():
        np.testing.assert_array_equal(arrays[key], array, err_msg=key)


@pytest.mark.parametrize("query", ["clump", "proxies"])
@pytest.mark.parametrize(
    ("r2", "kb"),
    [
        (-1, 10),
        (float("nan"), 10),
        (0.1, -1),
        (0.1, float("inf")),
        (0.1, 10001),
        (0.001, 3000),
        (0.01, 5000),
    ],
)
def test_threshold_refusals_equal_the_test_store(
    genotype_store: Path, query: str, r2: float, kb: float
) -> None:
    reasons = []
    for path in (TEST_STORE, genotype_store):
        store = ogquery.ld.open(path)
        call = getattr(store, query)
        args = (["absent"], [1]) if query == "clump" else (["absent"],)
        with pytest.raises(ogquery.ld.Refusal) as refused:
            call(*args, r2=r2, kb=kb)
        reasons.append(refused.value.reason)
    assert reasons[0] == reasons[1]


@pytest.mark.parametrize("query", ["clump", "proxies"])
def test_a_threshold_refusal_precedes_a_key_s_lookup_as_in_the_test_store(
    genotype_store: Path, query: str
) -> None:
    """A Genotype Store before 0.3.0 has one sample axis, and is judged in the LD Store's order:
    the threshold first, before a key is looked up, so a key the lookup would refuse (a deletion
    spelt reference first) never preempts `threshold_below_t_far` (opengwasdb#538)."""
    reasons = []
    for path in (TEST_STORE, genotype_store):
        call = getattr(ogquery.ld.open(path), query)
        args = (["22:1:TA:T"], [1]) if query == "clump" else (["22:1:TA:T"],)
        with pytest.raises(Exception) as refused:
            call(*args, r2=0.01, kb=5000)
        assert isinstance(refused.value, ogquery.ld.Refusal), f"{path}: {refused.value!r}"
        reasons.append(refused.value.reason)
    assert reasons == [ogquery.ld.RefusalReason.THRESHOLD_BELOW_T_FAR] * 2


@pytest.mark.parametrize("radius", [-1, 5000001])
def test_region_refusal_equals_the_test_store(genotype_store: Path, radius: int) -> None:
    reasons = []
    for path in (TEST_STORE, genotype_store):
        with pytest.raises(ogquery.ld.Refusal) as refused:
            ogquery.ld.open(path).region("22", 25000000, radius)
        reasons.append(refused.value.reason)
    assert reasons[0] == reasons[1]


@pytest.mark.parametrize("score", [[-1], [np.inf], [np.nan], [1, 2]])
def test_invalid_scores_equal_the_test_store(genotype_store: Path, score: list[float]) -> None:
    for path in (TEST_STORE, genotype_store):
        with pytest.raises(ogquery.ld.Refusal, match="score"):
            ogquery.ld.open(path).clump(["absent"], score, r2=0.1, kb=3000)
