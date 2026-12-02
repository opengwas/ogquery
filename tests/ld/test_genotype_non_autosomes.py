"""A Genotype Store answers on X, Y and MT as it does on an autosome (opengwas/opengwasdb#519).

The HGDP+1kGP X, Y and MT builds are Genotype Stores (og-dev-hub ADR 0006). Their dosages follow
the engine's ploidy rule (ADR 0109, opengwasdb's): a male's one copy of non-PAR X, of Y and of MT
is stored 0/2, so r is plain Pearson r on the dosages and needs no sex. The reader holds no sex and
no chromosome list: it reads dosages, a norm and a projection per variant, so these tests write a
small store of each chromosome (`write_store`) and hold `matrix` and `proxies` to literal r.

Eight samples, dosages 0 or 2 (a haploid copy written as a homozygote), over three variants:

    a = 2 2 2 2 0 0 0 0      b = 2 2 2 0 0 0 0 0      c = 0 0 0 0 2 2 2 2   (ALT dosages)

Pearson r of two 0/1 vectors is phi: r(a, b) = 12 / sqrt(240) = 0.7746, which at the store's scale
of 511 is the code 396; r(a, c) = -1 (code -511); r(b, c) = -396 / 511 (ALT dosages). A1-signed,
with the alleles spelled as the build spells them (sorted, A1 first): `a` is A>C so its A1 is
REF and its sign -1; `b` is C>A so its A1 is ALT and its sign +1; `c` is A>C, sign -1.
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
from spelling import sorted_identity
from zarr.codecs import ZstdCodec
from zarr.storage import LocalStore

import ogquery.ld

pytestmark = pytest.mark.genotype

TEST_STORE = Path(__file__).resolve().parent / "data" / "test-panel" / "genotype-store"
N = 8
SCALE = 511
CODE = 396  # round(12 / sqrt(240) * 511): 0.7746 * 511 = 395.8

#: ALT dosages of a, b, c over the eight samples (0/2: a haploid copy is a homozygote).
DOSAGES = np.array(
    [[2, 2, 2, 2, 0, 0, 0, 0], [2, 2, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 2, 2, 2]],
    dtype=np.float64,
)
#: REF and ALT of a, b, c.
ALLELES = (("A", "C"), ("C", "A"), ("A", "C"))
#: Where each chromosome's three variants lie: PAR1 is X:10,001-2,781,479, so these are non-PAR.
POSITIONS = {"X": (30_000_000, 30_100_000, 30_200_000), "Y": (15_000_000, 15_100_000, 15_200_000),
             "MT": (3_000, 3_500, 4_000)}
# A1-signed: r(a,b) = (-)(+) 396/511; r(a,c) = (-)(-)(-1) = -1; r(b,c) = (+)(-)(-396/511)
EXPECTED_R = np.array([
    [1.0, -CODE / SCALE, -1.0],
    [-CODE / SCALE, 1.0, CODE / SCALE],
    [-1.0, CODE / SCALE, 1.0],
])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pin(store: Path, path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": os.path.relpath(path, store), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "sha256": _sha256(path)}


def _write_pgen(path: Path, dosages: npt.NDArray[np.float64]) -> None:
    import pgenlib

    with pgenlib.PgenWriter(str(path).encode(), N, len(dosages), False) as writer:
        for row in dosages:
            # 0 and 2 are homozygotes; a 1 is a heterozygote (a female's, never a male's).
            alleles = np.zeros((N, 2), dtype=np.int32)
            alleles[row == 2] = 1
            alleles[row == 1, 1] = 1
            writer.append_alleles(alleles.reshape(-1))


def write_store(
    tree: Path,
    chrom: str,
    sex: str | list[str] = "1",
    dosages: npt.NDArray[np.float64] = DOSAGES,
) -> Path:
    """A Genotype Store of a, b and c on `chrom`, beside the pgen, psam and pvar it pins."""
    tree.mkdir(parents=True, exist_ok=True)
    positions = POSITIONS[chrom]
    pgen, psam, pvar = tree / "panel.pgen", tree / "panel.psam", tree / "panel.pvar"
    _write_pgen(pgen, dosages)
    # Every sample is a male by default: a Y Store holds males only, and a male's X, Y and MT are
    # 0/2. `sex` lets a test say otherwise: one value for all samples, or one per sample.
    sexes = [sex] * N if isinstance(sex, str) else sex
    psam.write_text("#IID\tSEX\n" + "".join(f"s{i}\t{x}\n" for i, x in enumerate(sexes)),
                    encoding="utf-8")
    identities = [sorted_identity(chrom, p, ref, alt)
                  for p, (ref, alt) in zip(positions, ALLELES, strict=True)]
    pvar.write_text(
        "#CHROM\tPOS\tID\tREF\tALT\tFILTER\n"
        + "".join(f"{chrom}\t{p}\t{i.alid}\t{ref}\t{alt}\t.\n"
                  for p, i, (ref, alt) in zip(positions, identities, ALLELES, strict=True)),
        encoding="utf-8",
    )
    store = tree / "genotype-store"
    shutil.copytree(TEST_STORE, store)
    for name in ("variants", "genotypes"):
        shutil.rmtree(store / name)
    for name in ("pgen", "psam", "pvar"):  # fixed mtimes: an open refuses a changed one
        os.utime(tree / f"panel.{name}", ns=(1_795_726_371_000_000_000,) * 2)
    _write_variants(store, chrom, positions, identities)
    _write_arrays(store, identities, dosages)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    record = document["attributes"]["genotype_store"]
    record.pop("pc_diagnostic", None)
    record["n_variants"] = len(dosages)
    record["panel"] = {"id": "ploidy", "ancestry": "EUR", "n": N, "samples_sha256": None}
    record["filesets"] = [{
        "order": None, "panel": "ploidy", "samples": N, "subset": list(range(N)),
        **{name: _pin(store, tree / f"panel.{name}") for name in ("pgen", "psam", "pvar")},
    }]
    record["inputs"] = []
    record["arrays"] = {
        name: {"shape": list(np.load(store / "genotypes" / f"{name}.npy", mmap_mode="r").shape),
               "sha256": _sha256(store / "genotypes" / f"{name}.npy")}
        for name in ("basis", "fileset", "norm", "pgen_row", "projection", "sign")
    }
    record["adjustment"] = {"covariates": [], "k": 0, "k_target": 0, "k_min": None,
                            "pc_file": None, "pc_check": None}
    record["counts"] = {"alids_left_out": 0}
    record["variants_dropped"] = {"duplicate_reversed_indel": 0, "filter": 0, "info": 0,
                                  "mac": 0, "zero_variance": 0}
    record["variant_filters"] = {
        "filter": ["PASS", "."], "mac_min": 10, "info_min": None, "autosomes_only": False,
        "ploidy": {
            "chromosomes": [chrom], "sex_source": "psam SEX (1 male, 2 female)",
            "males": sexes.count("1"), "females": sexes.count("2"), "male_x_coding": "0/2",
            "x_pars_grch38": [[10001, 2781479], [155701383, 156030895]], "mac_min_haploid": 10,
        },
    }
    document["attributes"].pop("alid_mmap", None)
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    return store


def _write_variants(store: Path, chrom: str, positions: tuple[int, ...], identities: Any) -> None:
    write_variant_table(
        store,
        [(chrom, len(positions))],
        list(positions),
        {name: [getattr(i, name) for i in identities] for name in ("alid", "a1", "a2")},
        ("a1_frequency", [0.5, 0.375, 0.5]),
    )


def write_variant_table(
    store: Path,
    chromosomes: list[tuple[str, int]],
    positions: list[int],
    strings: dict[str, list[str]],
    frequency: tuple[str, list[float]],
) -> None:
    """`store`'s variant table: `chromosomes` as (name, rows) in order, `positions`, the string
    columns `strings` -- the key first (`alid` or `cpra`), then its two alleles -- and the
    frequency column, with the key's index (`alid_index` or `cpra_index`)."""
    root = zarr.open_group(LocalStore(str(store)), mode="r+")
    group = root.create_group("variants")
    ranges, start = [], 0
    for name, rows in chromosomes:
        ranges.append({"name": name, "row_start": start, "row_stop": start + rows})
        start += rows
    group.attrs["chromosomes"] = ranges
    count = len(positions)
    group.create_array("position", data=np.asarray(positions, dtype="int64"), chunks=(count,),
                       fill_value=0, compressors=ZstdCodec(level=3))
    group.create_array(frequency[0], data=np.asarray(frequency[1], dtype="float32"),
                       chunks=(count,), fill_value=np.nan, compressors=ZstdCodec(level=3))
    for name, values in strings.items():
        group.create_array(name, data=np.array(values, dtype=np.str_), chunks=(count,),
                           compressors=ZstdCodec(level=3))
    key = next(iter(strings))
    order = sorted(range(count), key=lambda i: strings[key][i].encode())
    keys = np.zeros((count, 32), dtype=np.uint8)
    for at, i in enumerate(order):
        encoded = strings[key][i].encode()
        keys[at, : len(encoded)] = list(encoded)
    index = group.create_group(f"{key}_index")
    index.create_array(key, data=keys.reshape(-1), compressors=ZstdCodec(level=3))
    index.create_array("row", data=np.array(order, dtype=np.int32), fill_value=-1,
                       compressors=ZstdCodec(level=3))


def adjusted(
    dosages: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The intercept-only basis of `dosages`' samples, and each row's projection on it and its
    residual norm: a store's arrays at k = 0, as the engine's build writes them."""
    n = dosages.shape[1]
    basis = np.full((n, 1), 1 / np.sqrt(n))
    projection = dosages @ basis
    return basis, projection, np.sqrt((dosages**2).sum(axis=1) - (projection**2).sum(axis=1))


def _write_arrays(store: Path, identities: Any, dosages: npt.NDArray[np.float64]) -> None:
    arrays = store / "genotypes"
    arrays.mkdir()
    basis, projection, norm = adjusted(dosages)
    sign = np.array([1.0 if i.a1_is_alt else -1.0 for i in identities])
    for name, array in {
        "basis": basis, "projection": projection, "norm": norm, "sign": sign,
        "pgen_row": np.arange(len(dosages), dtype="<i8"),
        "fileset": np.zeros(len(dosages), dtype="<i4"),
    }.items():
        np.save(arrays / f"{name}.npy", array)


@pytest.fixture(params=["X", "Y", "MT"])
def opened(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[Any, str]]:
    chrom: str = request.param
    with ogquery.ld.open(write_store(tmp_path, chrom)) as reader:
        yield reader, chrom


def test_a_genotype_store_answers_r_on_x_y_and_mt_with_literal_values(
    opened: tuple[Any, str],
) -> None:
    reader, chrom = opened
    alids = [f"{chrom}:{p}:A:C" for p in POSITIONS[chrom]]
    np.testing.assert_array_equal(reader.matrix(alids).r, EXPECTED_R)


def test_no_answer_reads_the_sexes(tmp_path: Path) -> None:
    """r is from dosages alone: the same dosages with every sample female answer the same."""
    alids = [f"X:{p}:A:C" for p in POSITIONS["X"]]
    with ogquery.ld.open(write_store(tmp_path / "male", "X")) as male:
        with ogquery.ld.open(write_store(tmp_path / "female", "X", sex="2")) as female:
            np.testing.assert_array_equal(male.matrix(alids).r, female.matrix(alids).r)


def test_a_genotype_store_answers_proxies_on_x_y_and_mt_with_literal_values(
    opened: tuple[Any, str],
) -> None:
    """At r² ≥ 0.5 every pair is a proxy of the other: r² = 0.6005 (396/511 squared) for a-b and
    b-c, 1 for a-c. Each query's proxies come in the order the store answers them."""
    reader, chrom = opened
    a, b, c = (f"{chrom}:{p}:A:C" for p in POSITIONS[chrom])
    found = reader.proxies([a, b, c], r2=0.5, kb=1000)
    assert found.query.tolist() == [a, a, b, b, c, c]
    assert found.proxy.tolist() == [c, b, a, c, a, b]
    np.testing.assert_array_equal(
        found.r, [-1.0, -CODE / SCALE, -CODE / SCALE, CODE / SCALE, -1.0, CODE / SCALE]
    )
    np.testing.assert_allclose(
        found.r2, [1.0, (CODE / SCALE) ** 2, (CODE / SCALE) ** 2, (CODE / SCALE) ** 2, 1.0,
                   (CODE / SCALE) ** 2],
    )
    step = 500 if chrom == "MT" else 100_000  # the variants lie a step apart
    assert found.distance.tolist() == [2 * step, step, step, step, 2 * step, step]
    assert found.absent == ()


#: A mixed-sex X Store: samples 0-3 are males, written 0/2 (their one X copy as a homozygote),
#: samples 4-7 are females, written 0, 1 or 2. Each variant has ALT dosages summing to 8, so
#: its mean is 1 and its centred vector is the dosages minus 1:
#:
#:     a = 2 2 0 0 | 2 1 1 0   centred  1  1 -1 -1 |  1 0 0 -1   sum of squares 6
#:     b = 2 0 2 0 | 0 1 1 2   centred  1 -1  1 -1 | -1 0 0  1   sum of squares 6
#:     c = 0 2 2 0 | 0 1 1 2   centred -1  1  1 -1 | -1 0 0  1   sum of squares 6
#:
#: a·b = -2, a·c = -2, b·c = 2, so Pearson r is -1/3, -1/3 and +1/3, which at scale 511 are the
#: codes -170, -170 and 170 (511 / 3 = 170.33). The A1 signs are -, + and - as above, so the
#: A1-signed r(a, b) = +170/511, r(a, c) = (-)(-)(-170/511) = -170/511 and r(b, c) = -170/511.
MIXED = np.array([[2, 2, 0, 0, 2, 1, 1, 0], [2, 0, 2, 0, 0, 1, 1, 2], [0, 2, 2, 0, 0, 1, 1, 2]],
                 dtype=np.float64)
MIXED_SEXES = ["1"] * 4 + ["2"] * 4
MIXED_R = np.array([[511, 170, -170], [170, 511, -170], [-170, -170, 511]]) / 511


@pytest.fixture
def mixed(tmp_path: Path) -> Iterator[Any]:
    store = write_store(tmp_path, "X", sex=MIXED_SEXES, dosages=MIXED)
    with ogquery.ld.open(store) as reader:
        yield reader


def test_a_mixed_sex_x_store_answers_r_and_proxies_with_literal_values(mixed: Any) -> None:
    a, b, c = (f"X:{p}:A:C" for p in POSITIONS["X"])
    np.testing.assert_array_equal(mixed.matrix([a, b, c]).r, MIXED_R)
    found = mixed.proxies([a, b, c], r2=0.1, kb=1000)  # r² = (170/511)² = 0.1107
    pairs = sorted(zip(found.query.tolist(), found.proxy.tolist(), found.r.tolist(), strict=True))
    assert pairs == sorted([
        (a, b, 170 / 511), (a, c, -170 / 511), (b, a, 170 / 511),
        (b, c, -170 / 511), (c, a, -170 / 511), (c, b, -170 / 511),
    ])
    np.testing.assert_allclose(found.r2, (170 / 511) ** 2)
    assert found.absent == ()
