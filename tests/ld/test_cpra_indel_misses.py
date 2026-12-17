"""Normal anchored insertions and deletions are distinct CPRA keys, never swapped aliases.

Development regression for ogquery 0.16.0. Synthetic keys are planted in a copy of the
committed test panel; no production data, network, genome download or build package is used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr
from test_cpra_store import cpra_store

import ogquery.ld
from ogquery.alid import ReversedSnv
from ogquery.cpra_query import NotNormalCpra
from ogquery.format import _forget_opened_forms
from ogquery.ld.store import StoreReader, layout


def _replace(group: zarr.Group, name: str, values: np.ndarray) -> None:
    old = group[name]
    assert isinstance(old, zarr.Array)
    options = dict(
        shape=values.shape,
        dtype=old.dtype,
        chunks=old.chunks,
        shards=old.shards,
        fill_value=old.fill_value,
        compressors=old.compressors,
        serializer=old.serializer,
    )
    del group[name]
    made = group.create_array(name, **options)
    made[...] = values


def _plant(
    to: Path,
    *,
    both: bool = False,
    mnv: bool = False,
    held_deletion: bool = False,
    alleles: tuple[str, str] | None = None,
) -> tuple[Path, str, str]:
    _forget_opened_forms()
    path = cpra_store(to)
    # cpra_store reads the legacy fixture while rewriting it; this test joins no legacy axis.
    _forget_opened_forms()
    root = zarr.open_group(path, mode="r+")
    variants = root["variants"]
    assert isinstance(variants, zarr.Group)
    with StoreReader.open(path) as reader:
        first_rows = reader.variants(np.array([0, 1], dtype=np.int64))
    chrom = str(first_rows.chrom[0])
    position = int(variants["position"][0])
    # A synthetic GA reference anchor admits two different events at one position:
    # delete A (GA -> G), or insert A (G -> GA). Keys and rows must remain distinct.
    ref, alt = ("AC", "GT") if mnv else (("GA", "G") if held_deletion else ("G", "GA"))
    if alleles is not None:
        ref, alt = alleles
    held = f"{chrom}:{position}:{ref}:{alt}"
    opposite = f"{chrom}:{position}:{alt}:{ref}"
    keys = np.asarray(variants["cpra"][:]).astype(object)
    refs = np.asarray(variants["ref"][:]).astype(object)
    alts = np.asarray(variants["alt"][:]).astype(object)
    positions = np.asarray(variants["position"][:])
    keys[0], refs[0], alts[0] = held, ref, alt
    if both:
        assert str(first_rows.chrom[1]) == chrom
        keys[1], refs[1], alts[1], positions[1] = opposite, alt, ref, position
    variants["cpra"][:] = keys
    variants["ref"][:] = refs
    variants["alt"][:] = alts
    variants["position"][:] = positions
    index = variants["cpra_index"]
    assert isinstance(index, zarr.Group)
    first_keys, rows = layout.alid_keys(np.asarray(keys, dtype=str))
    order = np.argsort(first_keys.view(layout.ALID_KEY_DTYPE).ravel(), kind="stable")
    _replace(index, "cpra", first_keys[order].reshape(-1))
    _replace(index, "row", rows[order].astype(np.int32))
    return path, held, opposite


@pytest.mark.parametrize("held_deletion", [False, True], ids=["insertion-held", "deletion-held"])
def test_one_indel_does_not_turn_the_distinct_absent_indel_into_reversed_snv(
    tmp_path: Path,
    held_deletion: bool,
) -> None:
    path, held, absent = _plant(tmp_path / "one-indel", held_deletion=held_deletion)
    with ogquery.ld.open(path) as store:
        assert store.has([held]).tolist() == [True]
        assert store.has([absent]).tolist() == [False]


def test_both_indels_remain_distinct_present_rows(tmp_path: Path) -> None:
    path, insertion, deletion = _plant(tmp_path / "both", both=True)
    with StoreReader.open(path) as reader:
        assert reader.rows_of([insertion, deletion]).tolist() == [0, 1]
        assert reader.rows_of([deletion, insertion]).tolist() == [1, 0]
    with ogquery.ld.open(path) as store:
        assert store.has([insertion, deletion]).tolist() == [True, True]


def test_nonminimal_indel_still_refused_before_missing_indel_exemption(tmp_path: Path) -> None:
    path, insertion, _ = _plant(tmp_path / "nonminimal")
    chrom, position, _, _ = insertion.split(":")
    with ogquery.ld.open(path) as store, pytest.raises(NotNormalCpra):
        store.has([f"{chrom}:{position}:GAA:GA"])


def test_true_snv_reverse_still_refused(tmp_path: Path) -> None:
    path, _, _ = _plant(tmp_path / "snv")
    with StoreReader.open(path) as reader:
        held = reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64))
    key = next(
        str(key)
        for key, ref, alt in zip(
            held.cpra[2:],
            held.ref[2:],
            held.alt[2:],
            strict=True,
        )
        if len(str(ref)) == len(str(alt)) == 1
    )
    chrom, position, ref, alt = key.split(":")
    with ogquery.ld.open(path) as store, pytest.raises(ReversedSnv):
        store.has([f"{chrom}:{position}:{alt}:{ref}"])


def test_existing_mnv_reverse_policy_is_unchanged(tmp_path: Path) -> None:
    path, _, opposite = _plant(tmp_path / "mnv", mnv=True)
    with ogquery.ld.open(path) as store, pytest.raises(ReversedSnv):
        store.has([opposite])


def test_clump_reports_absent_deletion_without_substituting_insertion(tmp_path: Path) -> None:
    path, insertion, deletion = _plant(tmp_path / "clump")
    with ogquery.ld.open(path) as store:
        result = store.clump([deletion, insertion], [100.0, 1.0], r2=0.5, kb=1000)
    assert result.absent == (deletion,)
    assert list(result.alid) == [insertion]
    assert list(result.lead) == [insertion]
    assert list(result.r) == [1.0]


@pytest.mark.parametrize(
    "held",
    [("AC", "G"), ("G", "AC"), ("AG", "G"), ("G", "AG")],
    ids=["complex-deletion", "complex-insertion", "right-anchored-deletion",
         "right-anchored-insertion"],
)
def test_an_unequal_swap_that_is_not_a_pure_left_anchored_indel_is_still_refused(
    tmp_path: Path, held: tuple[str, str]
) -> None:
    """Controls for opengwas/ogquery#71: a complex unequal-length replacement and a
    right-anchored indel are CPRAs normal by shape whose REF and ALT begin with different
    bases, so the held key and its swap name different reference bases at the position and
    only one can be the reference's: a spelling reversed, refused as `ReversedSnv` like an
    SNV's or an MNV's, never Absent."""
    path, key, opposite = _plant(tmp_path / "unequal", alleles=held)
    with ogquery.ld.open(path) as store:
        assert store.has([key]).tolist() == [True]
        with pytest.raises(ReversedSnv):
            store.has([opposite])
