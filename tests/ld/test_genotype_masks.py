"""A Genotype Store of format 0.3.0 holds every chromosome on one sample axis, each chromosome read
from its own sample mask, with its own n and t_far (opengwas/opengwasdb#538).

One Store per ancestry holds the autosomes, X, Y and MT. The sample axis is the ancestry's keep;
a chromosome's mask is the samples it is read from: every sample for X here, the males for Y. A
sample outside a chromosome's mask is never read as a genotype -- no 0, no default -- so the Y pgen
written here holds four females too, with genotypes that would change every r if they were read.

Eight samples, s0-s3 male and s4-s7 female. X is the mixed-sex fixture of
`test_genotype_non_autosomes`, whose worked Pearson r is -1/3, -1/3 and +1/3 (codes ±170 at scale
511); this store signs r for ALT, so those are its answers, unsigned by any A1. Y's four variants,
over the males alone, as one-copy ALT dosages written 0/2 (the haploid copies 1 1 0 0 and so on):

    a = 1 1 0 0    b = 1 1 1 0    c = 0 0 1 1    d = 1 0 1 1

Pearson r: r(a, b) = 0.5 / sqrt(0.75) = 0.5774 (code 295 at scale 511, 0.5774 × 511 = 295.0),
r(a, c) = -1, r(b, c) = -0.5774 (-295), r(a, d) = -0.5774 (-295), r(c, d) = +0.5774 (295) and
r(b, d) = -0.25 / 0.75 = -1/3 (code -170). The CPRA store signs every r for ALT, so these are
the answers. `d` lies 3.8-4.0 Mb from the others, beyond near_bp (3 Mb): it is kept only at the
far floor. Y's recorded t_far is 0.2 (far floor 229, since (229/511)² = 0.2008), so (b, d), r² =
0.111, is not stored on Y, though the store-wide floor of X (85) would keep it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import zarr
from test_genotype_non_autosomes import MIXED, MIXED_SEXES, TEST_STORE, _pin, _write_pgen
from zarr.codecs import ZstdCodec
from zarr.storage import LocalStore

import ogquery.ld
from ogquery.ld.format.identity import cpra_entry

pytestmark = pytest.mark.genotype

N = 8
SCALE = 511
DIGEST = "263979d2475a76b5396c58dbeee0138d3548cf5011f53f2189662466c789e258"
X_POSITIONS = (30_000_000, 30_100_000, 30_200_000)
Y_POSITIONS = (15_000_000, 15_100_000, 15_200_000, 19_000_000)
#: Y's ALT dosages over the eight psam samples: the males' (s0-s3) as the docstring has them, and
#: the females' (s4-s7) planted, 2 2 2 2 or 0 0 0 0, which change r wherever they are read.
Y_DOSAGES = np.array(
    [[2, 2, 0, 0, 2, 2, 2, 2], [2, 2, 2, 0, 0, 0, 0, 0], [0, 0, 2, 2, 2, 2, 2, 2],
     [2, 0, 2, 2, 0, 0, 0, 0]],
    dtype=np.float64,
)
MALES = [0, 1, 2, 3]
X_R = np.array([[SCALE, -170, -170], [-170, SCALE, 170], [-170, 170, SCALE]]) / SCALE
Y_R = np.array([
    [SCALE, 295, -SCALE, -295],
    [295, SCALE, -295, np.nan],
    [-SCALE, -295, SCALE, 295],
    [-295, np.nan, 295, SCALE],
]) / SCALE
#: Y's own Far Threshold and floors, as a 0.3.0 store records them per chromosome.
Y_T_FAR, Y_FAR_FLOOR = 0.2, 229


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _samples_sha256(iids: list[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(iids)) + "\n").encode()).hexdigest()


def _fileset(tree: Path, name: str, dosages: npt.NDArray[np.float64]) -> None:
    _write_pgen(tree / f"{name}.pgen", dosages)
    (tree / f"{name}.psam").write_text(
        "#IID\tSEX\n" + "".join(f"s{i}\t{x}\n" for i, x in enumerate(MIXED_SEXES)),
        encoding="utf-8",
    )
    (tree / f"{name}.pvar").write_text("#CHROM\tPOS\tID\tREF\tALT\n", encoding="utf-8")
    for ext in ("pgen", "psam", "pvar"):  # fixed mtimes: an open refuses a changed one
        os.utime(tree / f"{name}.{ext}", ns=(1_795_726_371_000_000_000,) * 2)


def _write_variants(
    store: Path, cpras: list[str], positions: list[int], *, y: bool = True
) -> None:
    root = zarr.open_group(LocalStore(str(store)), mode="r+")
    group = root.create_group("variants")
    group.attrs["chromosomes"] = [
        {"name": "X", "row_start": 0, "row_stop": 3},
        *([{"name": "Y", "row_start": 3, "row_stop": 7}] if y else []),
    ]
    count = len(cpras)
    group.create_array("position", data=np.asarray(positions, dtype="int64"), chunks=(count,),
                       fill_value=0, compressors=ZstdCodec(level=3))
    group.create_array("alt_frequency", data=np.full(count, 0.5, dtype="float32"),
                       chunks=(count,), fill_value=np.nan, compressors=ZstdCodec(level=3))
    for name, values in (("cpra", cpras), ("ref", ["A"] * count), ("alt", ["C"] * count)):
        group.create_array(name, data=np.array(values, dtype=np.str_), chunks=(count,),
                           compressors=ZstdCodec(level=3))
    order = sorted(range(count), key=lambda i: cpras[i].encode())
    keys = np.zeros((count, 32), dtype=np.uint8)
    for at, i in enumerate(order):
        encoded = cpras[i].encode()
        keys[at, : len(encoded)] = list(encoded)
    index = group.create_group("cpra_index")
    index.create_array("cpra", data=keys.reshape(-1), compressors=ZstdCodec(level=3))
    index.create_array("row", data=np.array(order, dtype=np.int32), fill_value=-1,
                       compressors=ZstdCodec(level=3))


def _adjusted(dosages: npt.NDArray[np.float64], n: int) -> tuple[Any, Any]:
    basis = np.full((n, 1), 1 / np.sqrt(n))
    projection = dosages @ basis
    return projection, np.sqrt((dosages**2).sum(axis=1) - (projection**2).sum(axis=1))


def write_store(tree: Path, *, y_subset: list[int] = MALES) -> Path:
    """The two-chromosome store of the module docstring, beside its X and Y filesets; Y's pgen is
    read for `y_subset`, which a test may set to more than Y's mask."""
    tree.mkdir(parents=True, exist_ok=True)
    _fileset(tree, "x", MIXED)
    _fileset(tree, "y", Y_DOSAGES)
    store = tree / "genotype-store"
    shutil.copytree(TEST_STORE, store)
    for name in ("variants", "genotypes"):
        shutil.rmtree(store / name)
    cpras = [f"X:{p}:A:C" for p in X_POSITIONS] + [f"Y:{p}:A:C" for p in Y_POSITIONS]
    _write_variants(store, cpras, [*X_POSITIONS, *Y_POSITIONS])
    x_projection, x_norm = _adjusted(MIXED, N)
    y_projection, y_norm = _adjusted(Y_DOSAGES[:, MALES], len(MALES))
    arrays = store / "genotypes"
    arrays.mkdir()
    for name, array in {
        "basis": np.vstack([np.full((N, 1), 1 / np.sqrt(N)), np.full((4, 1), 0.5)]),
        "projection": np.vstack([x_projection, y_projection]),
        "norm": np.concatenate([x_norm, y_norm]),
        "sign": np.ones(7),
        "pgen_row": np.array([0, 1, 2, 0, 1, 2, 3], dtype="<i8"),
        "fileset": np.array([0, 0, 0, 1, 1, 1, 1], dtype="<i4"),
    }.items():
        np.save(arrays / f"{name}.npy", array)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    record = document["attributes"]["genotype_store"]
    record.pop("pc_diagnostic", None)
    iids = [f"s{i}" for i in range(N)]
    record.update({
        "format_version": "0.3.0",
        "cpra_normal_form": cpra_entry(DIGEST),
        "n_variants": 7,
        "panel": {"id": "masks", "ancestry": "EUR", "n": N,
                  "samples_sha256": _samples_sha256(iids)},
        "filesets": [
            {"order": None, "panel": "masks", "samples": N, "subset": list(range(N)),
             "mask": 0,
             **{ext: _pin(store, tree / f"x.{ext}") for ext in ("pgen", "psam", "pvar")}},
            {"order": None, "panel": "masks", "samples": N, "subset": y_subset, "mask": 1,
             **{ext: _pin(store, tree / f"y.{ext}") for ext in ("pgen", "psam", "pvar")}},
        ],
        "sample_masks": [
            {"n": N, "samples": list(range(N)), "samples_sha256": _samples_sha256(iids),
             "basis_rows": [0, N]},
            {"n": 4, "samples": MALES, "samples_sha256": _samples_sha256(iids[:4]),
             "basis_rows": [N, N + 4]},
        ],
        "chromosomes": {
            "X": {"mask": 0, "n": N, "males": 4, "females": 4, "t_far": record["t_far"],
                  "far_code_floor": record["far_code_floor"],
                  "partner_code_floor": record["partner_code_floor"]},
            "Y": {"mask": 1, "n": 4, "males": 4, "females": 0, "t_far": Y_T_FAR,
                  "far_code_floor": Y_FAR_FLOOR,
                  "partner_code_floor": record["partner_code_floor"]},
        },
        "inputs": [],
        "arrays": {
            name: {"shape": list(np.load(arrays / f"{name}.npy", mmap_mode="r").shape),
                   "sha256": _sha256(arrays / f"{name}.npy")}
            for name in ("basis", "fileset", "norm", "pgen_row", "projection", "sign")
        },
        "adjustment": {"covariates": [], "k": 0, "k_target": 0, "k_min": None,
                       "pc_file": None, "pc_check": None},
        "counts": {"cpras_left_out": 0},
    })
    document["attributes"].pop("alid_mmap", None)
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    return store


@pytest.fixture
def masked(tmp_path: Path) -> Iterator[Any]:
    with ogquery.ld.open(write_store(tmp_path)) as reader:
        yield reader


def test_the_fixture_s_females_would_change_y_s_r_if_read() -> None:
    """The planted females are not inert: Pearson r over all eight samples differs from Y_R."""
    everyone = np.corrcoef(Y_DOSAGES)
    assert np.abs(everyone[0, 1] - Y_R[0, 1]) > 0.3
    assert (Y_DOSAGES[:, 4:] != 0).any(), "a female read as a genotype would not read as 0"


def test_y_is_read_from_its_males_alone_with_literal_r(masked: Any) -> None:
    alids = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    np.testing.assert_array_equal(masked.matrix(alids).r, Y_R)


def test_x_keeps_every_sample_in_the_same_store(masked: Any) -> None:
    alids = [f"X:{p}:A:C" for p in X_POSITIONS]
    np.testing.assert_array_equal(masked.matrix(alids).r, X_R)


def test_y_s_far_pairs_are_kept_at_y_s_own_floor(masked: Any) -> None:
    """(b, d) is 3.9 Mb apart with r² = 0.111: above X's t_far (0.027) and the r2 asked (0.05),
    below Y's t_far (0.2), so it is no proxy on Y; (a, d) and (c, d), r² = 0.333, are."""
    a, b, c, d = (f"Y:{p}:A:C" for p in Y_POSITIONS)
    found = masked.proxies([d], r2=0.05, kb=5000)
    assert sorted(found.proxy.tolist()) == sorted([a, c])


def test_a_fileset_read_for_more_than_its_chromosome_s_mask_is_refused(tmp_path: Path) -> None:
    """Y's pgen pinned to read all eight samples, its mask four males: the females would be read
    as genotypes, so the store is refused at open, naming the fileset and its mask."""
    store = write_store(tmp_path, y_subset=list(range(N)))
    with pytest.raises(ogquery.ld.InputError, match=r"y\.pgen.*mask"):
        ogquery.ld.open(store)


def test_a_fileset_read_for_other_samples_than_its_mask_is_refused(tmp_path: Path) -> None:
    """Y read for four samples, as many as its mask holds, but one of them a female (s4 in place
    of s3): the count agrees, the samples do not, and the open refuses it."""
    store = write_store(tmp_path, y_subset=[0, 1, 2, 4])
    with pytest.raises(ogquery.ld.InputError, match=r"y\.psam.*mask"):
        ogquery.ld.open(store)


def test_each_chromosome_s_samples_are_read_from_the_record(masked: Any) -> None:
    from ogquery.ld.genotypes.layout import chromosome_samples

    held = chromosome_samples(masked.provenance)
    assert held is not None
    assert (held["X"].n, held["Y"].n) == (N, 4)
    assert (held["Y"].t_far, held["Y"].far_code_floor) == (Y_T_FAR, Y_FAR_FLOOR)
    assert held["Y"].females == 0


def test_a_fileset_whose_chromosome_kept_no_variant_is_still_held_to_its_mask(
    tmp_path: Path,
) -> None:
    """A store whose Y rows were all dropped: Y's fileset and mask are still recorded, and the
    store opens, its X answering; read for a female, the same fileset is refused."""
    for subset, opens in ((MALES, True), ([0, 1, 2, 4], False)):
        store = write_store(tmp_path / str(opens), y_subset=subset)
        document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
        record = document["attributes"]["genotype_store"]
        del record["chromosomes"]["Y"]
        (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
        _drop_y_rows(store)
        if opens:
            with ogquery.ld.open(store) as reader:
                np.testing.assert_array_equal(
                    reader.matrix([f"X:{p}:A:C" for p in X_POSITIONS]).r, X_R
                )
        else:
            with pytest.raises(ogquery.ld.InputError, match=r"y\.psam.*mask"):
                ogquery.ld.open(store)


def _drop_y_rows(store: Path) -> None:
    """The variant table without Y's rows: X's three alone."""
    shutil.rmtree(store / "variants")
    _write_variants(store, [f"X:{p}:A:C" for p in X_POSITIONS], list(X_POSITIONS), y=False)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    document["attributes"]["genotype_store"]["n_variants"] = 3
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
