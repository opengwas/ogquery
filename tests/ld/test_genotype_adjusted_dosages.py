"""A block's standardised, PC-adjusted ALT dosages, and its decoded dosages, read on its
chromosome's mask (opengwas/opengwasdb#535).

`GenotypeReader.adjusted_dosages(rows)` returns the n x m matrix X whose `XᵀX / n` is the r the
store computes for those rows, unrounded and with no pair masked: what a completion panel's
eigendecomposition is taken from. The store is `test_genotype_masks`' two-chromosome store, whose
Y is read from its four males alone while its pgen holds four females whose dosages would change
every r. The expected r is Pearson's over the males' dosages, worked in that module's docstring:
r(a, b) = 0.5 / sqrt(0.75) and r(b, d) = -1/3, a pair `pair_r` does not store on Y (its far
floor), so it is NaN there and -1/3 here.

`GenotypeReader.dosages(rows)` returns the same rows' dosages as decoded (m x n), the calls a
build counts alleles from, columns in `chromosome_iids`' order. Both are read from a store of
format 0.3.0 or later only: before it, a store has no per-chromosome sample masks and every
chromosome is read from one sample axis (a 0.2.0 store's rows are signed for ALT, ADR 0111; a 0.1.0
store's for A1), so a store of 0.1.0 (the Test Panel's) is refused, naming its format.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from test_genotype_masks import MALES, MIXED, X_POSITIONS, Y_DOSAGES, Y_POSITIONS, write_store

import ogquery.ld

# The reader imports threadpoolctl, which only the `genotype` extra installs: without it this
# module is skipped at collection, as the `genotype` mark skips its tests.
pytest.importorskip("threadpoolctl")
from ogquery.ld.genotypes.reader import GenotypeReader  # noqa: E402

pytestmark = pytest.mark.genotype

Y_PEARSON = np.array([
    [1.0, 0.5 / np.sqrt(0.75), -1.0, -0.5 / np.sqrt(0.75)],
    [0.5 / np.sqrt(0.75), 1.0, -0.5 / np.sqrt(0.75), -1 / 3],
    [-1.0, -0.5 / np.sqrt(0.75), 1.0, 0.5 / np.sqrt(0.75)],
    [-0.5 / np.sqrt(0.75), -1 / 3, 0.5 / np.sqrt(0.75), 1.0],
])


def test_the_fixture_s_worked_r_is_the_males_pearson_r() -> None:
    np.testing.assert_allclose(np.corrcoef(Y_DOSAGES[:, MALES]), Y_PEARSON, atol=1e-12)
    assert np.abs(np.corrcoef(Y_DOSAGES)[0, 1] - Y_PEARSON[0, 1]) > 0.3


def test_y_s_adjusted_dosages_are_its_males_and_give_unrounded_r(tmp_path: Path) -> None:
    with closing(GenotypeReader.open(write_store(tmp_path))) as reader:
        rows = reader.rows_of([f"Y:{p}:A:C" for p in Y_POSITIONS])
        x = reader.adjusted_dosages(rows)
        stored = reader.pair_r(rows)
    assert x.shape == (len(MALES), len(Y_POSITIONS)) and x.dtype == np.float64
    np.testing.assert_allclose(x.T @ x / len(MALES), Y_PEARSON, atol=1e-12)
    # pair_r is the same r rounded to the store's scale, and NaN where it stores none.
    assert np.isnan(stored[1, 3])
    held = ~np.isnan(stored)
    np.testing.assert_allclose(stored[held], np.round(Y_PEARSON[held] * 511) / 511, atol=1e-12)


def test_x_s_adjusted_dosages_hold_every_sample(tmp_path: Path) -> None:
    with closing(GenotypeReader.open(write_store(tmp_path))) as reader:
        x = reader.adjusted_dosages(reader.rows_of([f"X:{p}:A:C" for p in X_POSITIONS]))
    assert x.shape == (MIXED.shape[1], len(X_POSITIONS))
    np.testing.assert_allclose(x.T @ x / MIXED.shape[1], np.corrcoef(MIXED), atol=1e-12)


def test_rows_on_two_chromosomes_are_refused(tmp_path: Path) -> None:
    with closing(GenotypeReader.open(write_store(tmp_path))) as reader:
        rows = reader.rows_of([f"X:{X_POSITIONS[0]}:A:C", f"Y:{Y_POSITIONS[0]}:A:C"])
        with pytest.raises(ogquery.ld.InputError, match="one chromosome"):
            reader.adjusted_dosages(rows)


def test_y_s_dosages_are_its_males_calls_as_decoded(tmp_path: Path) -> None:
    with closing(GenotypeReader.open(write_store(tmp_path))) as reader:
        rows = reader.rows_of([f"Y:{p}:A:C" for p in Y_POSITIONS])
        calls = reader.dosages(rows)
        iids = reader.chromosome_iids("Y")
    assert iids == tuple(f"s{i}" for i in MALES)
    np.testing.assert_array_equal(calls, Y_DOSAGES[:, MALES])


def test_x_s_dosages_hold_every_sample(tmp_path: Path) -> None:
    with closing(GenotypeReader.open(write_store(tmp_path))) as reader:
        calls = reader.dosages(reader.rows_of([f"X:{p}:A:C" for p in X_POSITIONS]))
        iids = reader.chromosome_iids("X")
    assert iids == tuple(f"s{i}" for i in range(MIXED.shape[1]))
    np.testing.assert_array_equal(calls, MIXED)


@pytest.mark.parametrize("read", ["adjusted_dosages", "dosages"])
def test_a_store_before_0_3_0_is_refused_naming_its_format(
    read: str, genotype_store: Path
) -> None:
    with closing(GenotypeReader.open(genotype_store)) as reader:
        assert reader.provenance["format_version"] == "0.1.0"
        with pytest.raises(ogquery.ld.InputError, match="format '0.1.0'.*0.3.0"):
            getattr(reader, read)(np.arange(3, dtype=np.int64))
