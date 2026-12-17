"""An LD Store of format 0.3.0 keys its variants by CPRA, r for ALT (opengwas/opengwasdb#462).

The reader takes a store's identity from its version (`ogquery.ld.format.identity`): a 0.3.0 store
names its columns `cpra`, `ref`, `alt` and `alt_frequency`, its index `cpra_index` and its count
`cpras_left_out`, and records a `cpra_normal_form`; a 0.1.0 or 0.2.0 store keeps its sorted names.
The CPRA store here is the Test Store relabelled: its variant table and index rewritten with the
Test Panel's CPRAs (its pvar's `chrom:pos:REF:ALT`, every record already normal), and its r left
as stored, since a reader returns r as its store signs it and never flips it.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from store_copies import TEST_STORE, copy_store

import ogquery.ld
from ogquery.alid import ReversedSnv
from ogquery.cpra_query import NotNormalCpra
from ogquery.format import (
    CpraNormalForm,
    CpraNormalFormMismatch,
    CpraSequence,
    MixedCpraNormalForms,
    _forget_opened_forms,
)
from ogquery.ld.format import InputError, require_ld_joinable
from ogquery.ld.format.identity import SORTED_FORM, cpra_entry
from ogquery.ld.store import CpraVariants, StoreReader, Variants, layout

DIGEST = "263979d2475a76b5396c58dbeee0138d3548cf5011f53f2189662466c789e258"
PVAR = TEST_STORE.parent / "panel.pvar"


def _cpras() -> dict[tuple[str, int, frozenset[str]], tuple[str, str, str]]:
    """Each Test Panel record's CPRA, REF and ALT, by its locus and allele set."""
    out = {}
    for line in PVAR.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        chrom, pos, _, ref, alt = line.split("\t")[:5]
        out[(chrom, int(pos), frozenset((ref, alt)))] = (f"{chrom}:{pos}:{ref}:{alt}", ref, alt)
    return out


def _rewrite(group: zarr.Group, old: str, new: str, values: np.ndarray[Any, Any]) -> None:
    """The array `old` of `group` rewritten as `new` holding `values`, its codecs and shape kept."""
    array = group[old]
    assert isinstance(array, zarr.Array)
    made = group.create_array(
        new,
        shape=array.shape,
        dtype=array.dtype,
        chunks=array.chunks,
        shards=array.shards,
        fill_value=array.fill_value,
        compressors=array.compressors,
        serializer=array.serializer,
    )
    made[...] = values
    del group[old]


def cpra_store(to: Path, *, form: object = None, insertion_at: int | None = None) -> Path:
    """The Test Store relabelled as a 0.3.0 CPRA store at `to` (module docstring). With
    `insertion_at`, that row is relabelled an insertion of `CA` after its REF, so the store holds
    an indel whose swap is the deletion at the same locus."""
    shutil.copytree(TEST_STORE, to)
    root = zarr.open_group(to, mode="a")
    variants = root["variants"]
    assert isinstance(variants, zarr.Group)
    reader = StoreReader.open(TEST_STORE)
    held = reader.variants(np.arange(reader.provenance["n_variants"], dtype=np.int64))
    reader.close()
    assert isinstance(held, Variants)
    known = _cpras()
    rows = [
        known[(str(c), int(p), frozenset((str(a), str(b))))]
        for c, p, a, b in zip(held.chrom, held.position, held.a1, held.a2, strict=True)
    ]
    if insertion_at is not None:
        chrom, pos, ref, _ = rows[insertion_at][0].split(":")
        rows[insertion_at] = (f"{chrom}:{pos}:{ref}:{ref}CA", ref, f"{ref}CA")
    cpra = np.array([r[0] for r in rows])
    flipped = np.array([r[2] != str(a1) for r, a1 in zip(rows, held.a1, strict=True)])
    _rewrite(variants, "alid", "cpra", cpra)
    _rewrite(variants, "a1", "ref", np.array([r[1] for r in rows]))
    _rewrite(variants, "a2", "alt", np.array([r[2] for r in rows]))
    frequency = np.where(flipped, 1 - held.a1_frequency, held.a1_frequency).astype(np.float32)
    _rewrite(variants, "a1_frequency", "alt_frequency", frequency)
    keys, rows_of = cpra_index_of(cpra)
    index = variants.create_group("cpra_index")
    old = root["variants/alid_index"]
    assert isinstance(old, zarr.Group)
    write_like(index, "cpra", keys, like=old["alid"])
    write_like(index, "row", rows_of, like=old["row"])
    del variants["alid_index"]
    shutil.rmtree(to / "variants" / "alid_mmap", ignore_errors=True)
    document = json.loads((to / "zarr.json").read_text(encoding="utf-8"))
    attributes = document["attributes"]
    attributes.pop("alid_mmap", None)
    record = attributes["ld_store"]
    record["format_version"] = "0.3.0"
    record["cpra_normal_form"] = cpra_entry(DIGEST) if form is None else form
    counts = record["counts"]
    counts["cpras_left_out"] = counts.pop("alids_left_out")
    (to / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    return to


def cpra_index_of(cpra: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The CPRA index of an axis whose rows hold `cpra`: each key (`layout.alid_keys`) in
    search order, and the row it names. The one writer of a test Store's index."""
    keys, first = layout.alid_keys(cpra)
    order = np.argsort(keys.view(layout.ALID_KEY_DTYPE).ravel(), kind="stable")
    return keys[order].reshape(-1), first[order].astype(np.int32)


def write_like(group: zarr.Group, name: str, values: np.ndarray[Any, Any], *, like: Any) -> None:
    """`values` as `group`'s array `name`, stored as the array `like` is (dtype, chunks,
    shards, fill value and codecs), in place of any array of that name."""
    assert isinstance(like, zarr.Array)
    options: dict[str, Any] = dict(
        shape=values.shape,
        dtype=like.dtype,
        chunks=like.chunks,
        shards=like.shards,
        fill_value=like.fill_value,
        compressors=like.compressors,
        serializer=like.serializer,
    )
    if name in group:
        del group[name]
    made = group.create_array(name, **options)
    made[...] = values


@pytest.fixture(autouse=True)
def _fresh_registry() -> None:
    _forget_opened_forms()


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return cpra_store(tmp_path_factory.mktemp("cpra") / "store")


def test_a_cpra_store_reads_back_its_cpras_ref_alt_and_alt_frequency(built: Path) -> None:
    store = ogquery.ld.open(built)
    assert store.cpra_normal_form == CpraNormalForm(
        "ref_alt", "alt", "left_aligned", CpraSequence("GRCh38", DIGEST)
    )
    variants = store.variants_in("22", 1, 60_000_000)
    assert isinstance(variants, CpraVariants)
    assert len(variants) > 100
    assert all(
        key == f"{c}:{p}:{r}:{a}"
        for key, c, p, r, a in zip(
            variants.cpra, variants.chrom, variants.position, variants.ref, variants.alt,
            strict=True,
        )
    )
    # Many of the Test Panel's records have a REF that sorts after its ALT: the sorted Test
    # Store keyed them `A1:A2` the other way round, and its A1 frequency is their REF's.
    swapped = [str(k) for k, r, a in zip(variants.cpra, variants.ref, variants.alt, strict=True)
               if r > a]
    assert len(swapped) > 100
    assert store.has(swapped).all()


def test_a_cpra_is_found_and_its_sorted_spelling_is_refused_not_absent(built: Path) -> None:
    store = ogquery.ld.open(built)
    old = ogquery.ld.open(TEST_STORE)
    variants = store.variants_in("22", 1, 60_000_000)
    assert isinstance(variants, CpraVariants)
    snv = next(
        str(k) for k, r, a in zip(variants.cpra, variants.ref, variants.alt, strict=True)
        if len(r) == len(a) == 1 and r > a
    )
    chrom, pos, ref, alt = snv.split(":")
    sorted_spelling = f"{chrom}:{pos}:{alt}:{ref}"
    assert store.has([snv]).tolist() == [True]
    # The swap is held, so refused, not Absent; r there is signed for the held CPRA's ALT.
    with pytest.raises(ReversedSnv, match=rf"{sorted_spelling}.*{snv}.*signed for {alt}\b"):
        store.has([sorted_spelling])
    assert old.has([sorted_spelling]).tolist() == [True]
    # r is read as the store holds it, unflipped: the relabelled store's codes are the Test
    # Store's, so its matrix is the Test Store's for the same rows.
    names = list(variants.cpra[:40])
    sorted_names = [str(n) for n in old.variants_in("22", 1, 60_000_000).alid[:40]]
    np.testing.assert_array_equal(store.matrix(names).r, old.matrix(sorted_names).r)


def test_a_cpra_store_refuses_an_untrimmed_cpra_naming_the_trimmed_one(built: Path) -> None:
    store = ogquery.ld.open(built)
    variants = store.variants_in("22", 1, 60_000_000)
    assert isinstance(variants, CpraVariants)
    chrom, pos, ref, alt = str(variants.cpra[0]).split(":")
    padded = f"{chrom}:{pos}:{ref}A:{alt}A"
    with pytest.raises(NotNormalCpra, match=str(variants.cpra[0])):
        store.has([padded])


def test_a_cpra_store_refuses_the_swapped_cpra_it_holds_and_reports_another_absent(
    built: Path,
) -> None:
    store = ogquery.ld.open(built)
    variants = store.variants_in("22", 1, 60_000_000)
    assert isinstance(variants, CpraVariants)
    held = {str(k) for k in variants.cpra}
    chrom, pos, ref, alt = str(variants.cpra[0]).split(":")
    asked = f"{chrom}:{pos}:{alt}:{ref}"
    held_cpra = f"{chrom}:{pos}:{ref}:{alt}"
    with pytest.raises(ReversedSnv, match=rf"{asked}.*{held_cpra}.*signed for {alt}\b"):
        store.has([asked])
    # A CPRA whose swap the store does not hold is Absent: a locus it has no variant at.
    assert not any(k.startswith("22:1:") for k in held)
    absent = "22:1:C:A"
    assert store.has([absent]).tolist() == [False]


def test_a_cpra_store_reports_the_deletion_absent_where_it_holds_the_insertion(
    tmp_path: Path,
) -> None:
    """An insertion and a deletion of the same bases are two CPRAs, not two spellings of one: a
    store holding only `T:TCA` reports `TCA:T` Absent rather than refusing it as reversed
    (opengwasdb-stores' OGS-00033 clump: `8:19976821:TCA:T` against a panel's `T:TCA`)."""
    path = cpra_store(tmp_path / "store", insertion_at=0)
    store = ogquery.ld.open(path)
    insertion = str(zarr.open_group(path, mode="r")["variants/cpra"][0])
    chrom, pos, ref, alt = insertion.split(":")
    assert len(ref) == 1 and alt == f"{ref}CA"
    assert store.has([insertion]).tolist() == [True]
    assert store.has([f"{chrom}:{pos}:{alt}:{ref}"]).tolist() == [False]


def test_an_old_store_still_reads_as_sorted() -> None:
    store = ogquery.ld.open(TEST_STORE)
    assert store.cpra_normal_form == SORTED_FORM
    assert isinstance(store.variants_in("22", 1, 60_000_000), Variants)


def test_a_cpra_store_without_its_form_is_refused_at_open(tmp_path: Path) -> None:
    path = cpra_store(tmp_path / "store")
    document = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
    del document["attributes"]["ld_store"]["cpra_normal_form"]
    (path / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(InputError, match="cpra_normal_form"):
        ogquery.ld.open(path)


def test_a_cpra_store_with_another_vocabulary_is_refused_at_open(tmp_path: Path) -> None:
    form = {**cpra_entry(DIGEST), "signed_for": "a1"}
    with pytest.raises(InputError, match="signed_for of a store of format '0.3.0' must be 'alt'"):
        ogquery.ld.open(cpra_store(tmp_path / "store", form=form))


def test_a_sorted_store_that_records_a_form_is_refused_at_open(tmp_path: Path) -> None:
    path = copy_store(tmp_path / "store")
    document = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
    document["attributes"]["ld_store"]["cpra_normal_form"] = cpra_entry(DIGEST)
    (path / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(InputError, match="only a CPRA store carries"):
        ogquery.ld.open(path)


class _Release:
    def __init__(self, form: CpraNormalForm, release_id: str) -> None:
        self.cpra_normal_form = form
        self.release_id = release_id


RELEASE_0_4 = _Release(
    CpraNormalForm("ref_alt", "alt", "left_aligned", CpraSequence("GRCh38", DIGEST)), "r4"
)
RELEASE_0_3 = _Release(
    CpraNormalForm("snv_sorted_indel_reference_first", "a1", "as_spelt", None), "r3"
)
RELEASE_0_2 = _Release(CpraNormalForm("sorted", "a1", "as_spelt", None), "r2")


def test_the_join_guard_pairs_each_release_with_its_own_kind_of_store(built: Path) -> None:
    cpra, old = ogquery.ld.open(built), ogquery.ld.open(TEST_STORE)
    require_ld_joinable(RELEASE_0_4, cpra)
    require_ld_joinable(RELEASE_0_3, old)
    require_ld_joinable(RELEASE_0_2, old)
    for release, store in ((RELEASE_0_4, old), (RELEASE_0_3, cpra), (RELEASE_0_2, cpra)):
        with pytest.raises(CpraNormalFormMismatch, match=release.release_id):
            require_ld_joinable(release, store)
    elsewhere = _Release(
        CpraNormalForm("ref_alt", "alt", "left_aligned", CpraSequence("GRCh38", "0" * 64)), "r9"
    )
    with pytest.raises(CpraNormalFormMismatch, match="r9"):
        require_ld_joinable(elsewhere, cpra)


def test_a_release_form_and_an_opened_release_pass_the_clump_join_guard(
    built: Path, tmp_path: Path
) -> None:
    from contract_reader import RELEASES
    from format_0_4 import copy_as_0_4

    from ogquery.ld.format import ReleaseForm
    from ogquery.release import open_release

    cpra, old = ogquery.ld.open(built), ogquery.ld.open(TEST_STORE)
    variants = cpra.variants_in("22", 1, 60_000_000)
    assert isinstance(variants, CpraVariants)
    names = list(variants.cpra[:5])
    score = np.arange(5, dtype=float)
    release = open_release(copy_as_0_4(RELEASES / "dense_observed", tmp_path))
    form = ReleaseForm(release.release_id, release.cpra_normal_form)
    assert release.cpra_normal_form == RELEASE_0_4.cpra_normal_form
    # An opened StoreRelease is a FormHolder as it stands, and answers as its form does.
    by_release = cpra.clump(names, score, r2=0.5, kb=1000, release=release)
    by_form = cpra.clump(names, score, r2=0.5, kb=1000, release=form)
    assert repr(by_release) == repr(by_form)
    wrong = ReleaseForm(RELEASE_0_3.release_id, RELEASE_0_3.cpra_normal_form)
    with pytest.raises(CpraNormalFormMismatch, match="r3"):
        cpra.clump(names, score, r2=0.5, kb=1000, release=wrong)
    with pytest.raises(CpraNormalFormMismatch, match=release.release_id):
        old.clump(names, score, r2=0.5, kb=1000, release=release)
    with pytest.raises(CpraNormalFormMismatch, match=release.release_id):
        old.clump(names, score, r2=0.5, kb=1000, release=form)


def test_opening_a_cpra_store_beside_a_sorted_form_warns(built: Path) -> None:
    from ogquery.format import record_opened

    record_opened(RELEASE_0_3.cpra_normal_form, "r3")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ogquery.ld.open(built)
    assert any(issubclass(w.category, MixedCpraNormalForms) for w in caught)
    # A sorted store is recorded too: a 0.4.0 release opened beside one warns (ADR 0108 §9,
    # item 3), and so does a 0.3 release, whose forms differ though the two join by translation.
    for release in (RELEASE_0_4, RELEASE_0_3):
        _forget_opened_forms()
        record_opened(release.cpra_normal_form, release.release_id)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ogquery.ld.open(TEST_STORE)
        assert any(issubclass(w.category, MixedCpraNormalForms) for w in caught), release


# -- the companion is found by the store's version, never by its directories (ADR 0111 §2) ------


def test_an_extra_cpra_directory_does_not_redirect_a_sorted_store_s_companion(
    tmp_path: Path,
) -> None:
    from test_alid_companion import with_companion

    store = with_companion(copy_store(tmp_path / "store"))
    (store / "variants" / "cpra").mkdir()
    reader = StoreReader.open(store)
    try:
        assert reader._variant_table._mapped_alids() is not None, "the sorted companion is used"
    finally:
        reader.close()


def test_a_cpra_store_s_companion_is_found_under_its_cpra_names(
    built: Path, tmp_path: Path
) -> None:
    from test_alid_companion import with_companion

    store = with_companion(shutil.copytree(built, tmp_path / "store"), layout.CPRA_INDEX)
    assert (store / "variants" / "cpra_mmap").is_dir()
    reader = StoreReader.open(store)
    try:
        mapped = reader._variant_table._mapped_alids()
        assert mapped is not None
        variants = reader.variants(np.arange(40, dtype=np.int64))
        assert isinstance(variants, CpraVariants)
        assert reader.rows_of(list(variants.cpra)).tolist() == list(range(40))
    finally:
        reader.close()


def test_matrix_proxies_and_clump_run_the_join_guard_given_the_release(built: Path) -> None:
    cpra, old = ogquery.ld.open(built), ogquery.ld.open(TEST_STORE)
    variants = cpra.variants_in("22", 1, 60_000_000)
    assert isinstance(variants, CpraVariants)
    names = list(variants.cpra[:5])
    assert len(cpra.proxies(names, r2=0.5, kb=1000, release=RELEASE_0_4).query) >= 0
    cpra.matrix(names, release=RELEASE_0_4)
    for call in (
        lambda: cpra.proxies(names, release=RELEASE_0_3),
        lambda: cpra.matrix(names, release=RELEASE_0_3),
        lambda: cpra.clump(names, np.ones(5), r2=0.5, kb=1000, release=RELEASE_0_3),
        lambda: old.proxies(names, release=RELEASE_0_4),
    ):
        with pytest.raises(CpraNormalFormMismatch):
            call()
