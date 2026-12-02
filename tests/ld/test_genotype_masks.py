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

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from test_cpra_store import DIGEST
from test_genotype_non_autosomes import (
    MIXED,
    MIXED_SEXES,
    SCALE,
    TEST_STORE,
    _pin,
    _sha256,
    _write_pgen,
    adjusted,
    write_variant_table,
)

import ogquery.ld
from ogquery.ld.format.identity import cpra_entry
from ogquery.ld.genotypes.layout import samples_sha256

pytestmark = pytest.mark.genotype

N = 8
#: X's third variant lies 3.9-4.0 Mb from the others, beyond near_bp: its pairs, r² = 0.111, are
#: kept only at X's far floor, and Y's (0.2) would drop them.
X_POSITIONS = (30_000_000, 30_100_000, 34_000_000)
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
    """X's three variants and, with `y`, Y's four: CPRA keys, every REF A and ALT C."""
    count = len(cpras)
    write_variant_table(
        store,
        [("X", 3), *([("Y", 4)] if y else [])],
        positions,
        {"cpra": cpras, "ref": ["A"] * count, "alt": ["C"] * count},
        ("alt_frequency", [0.5] * count),
    )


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
    x_basis, x_projection, x_norm = adjusted(MIXED)
    y_basis, y_projection, y_norm = adjusted(Y_DOSAGES[:, MALES])
    arrays = store / "genotypes"
    arrays.mkdir()
    for name, array in {
        "basis": np.vstack([x_basis, y_basis]),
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
                  "samples_sha256": samples_sha256(iids)},
        "filesets": [
            {"order": None, "panel": "masks", "samples": N, "subset": list(range(N)),
             "mask": 0,
             **{ext: _pin(store, tree / f"x.{ext}") for ext in ("pgen", "psam", "pvar")}},
            {"order": None, "panel": "masks", "samples": N, "subset": y_subset, "mask": 1,
             **{ext: _pin(store, tree / f"y.{ext}") for ext in ("pgen", "psam", "pvar")}},
        ],
        "sample_masks": [
            {"n": N, "samples": list(range(N)), "samples_sha256": samples_sha256(iids),
             "basis_rows": [0, N]},
            {"n": 4, "samples": MALES, "samples_sha256": samples_sha256(iids[:4]),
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
    """At Y's own t_far, 0.2, (a, d) and (c, d), r² = 0.333 and 3.8-4.0 Mb apart, are proxies of
    d; (b, d), r² = 0.111, is not stored on Y."""
    a, b, c, d = (f"Y:{p}:A:C" for p in Y_POSITIONS)
    found = masked.proxies([d], r2=Y_T_FAR, kb=5000)
    assert sorted(found.proxy.tolist()) == sorted([a, c])
    assert found.t_far == Y_T_FAR, "the result publishes Y's t_far, which its rows are kept at"


@pytest.mark.parametrize("query", ["proxies", "clump"])
def test_a_request_below_a_masked_chromosome_s_t_far_is_refused_naming_it(
    masked: Any, query: str
) -> None:
    """r² 0.05 over 5 Mb: above the Store's t_far (X's, 0.027) and below Y's (0.2), so a Store of
    Y alone would refuse it, and so does the one Store, naming Y and its t_far; the same request
    on X is answered. Judged against the Store's t_far, it would be answered without (b, d)."""
    from ogquery.ld import Refusal, RefusalReason

    y = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    x = [f"X:{p}:A:C" for p in X_POSITIONS]

    def ask(alids: list[str]) -> Any:
        if query == "proxies":
            return masked.proxies(alids, r2=0.05, kb=5000)
        return masked.clump(alids, np.arange(len(alids), 0, -1.0), r2=0.05, kb=5000)

    with pytest.raises(Refusal, match=r"chromosome Y.*t_far=0\.2") as refused:
        ask(y)
    assert refused.value.reason is RefusalReason.THRESHOLD_BELOW_T_FAR
    assert len(ask(x)) > 0, "X, read from the whole axis, is answered at the Store's t_far"


@pytest.mark.parametrize("query", ["proxies", "clump"])
def test_a_restricted_chromosome_at_the_store_s_own_t_far_is_still_judged_first(
    tmp_path: Path, query: str
) -> None:
    """The chromosome-first order is the Store's for holding a restricted mask, not for its
    floors differing (review 538c): at axis n 25,000 and Y n 22,000 both t_far are capped at
    0.001. Here Y's recorded t_far and floor are the Store's own; Y is still read from 4 of the
    8 samples, so a request below that t_far on Y is refused naming chromosome Y."""
    from ogquery.ld import Refusal, RefusalReason

    store = write_store(tmp_path)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    record = document["attributes"]["genotype_store"]
    y = record["chromosomes"]["Y"]
    y["t_far"], y["far_code_floor"] = record["t_far"], record["far_code_floor"]
    assert y["n"] < record["panel"]["n"], "Y's mask is restricted"
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    alids = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    below = record["t_far"] / 2
    with ogquery.ld.open(store) as reader, pytest.raises(Refusal) as refused:
        if query == "proxies":
            reader.proxies(alids, r2=below, kb=5000)
        else:
            reader.clump(alids, np.arange(len(alids), 0, -1.0), r2=below, kb=5000)
    assert refused.value.reason is RefusalReason.THRESHOLD_BELOW_T_FAR
    assert "chromosome Y" in str(refused.value), str(refused.value)


def _ask(reader: Any, query: str, alids: list[str]) -> Any:
    """`query` for `alids` at r² 0.05 over 5 Mb: above the Store's t_far, below Y's."""
    if query == "proxies":
        return reader.proxies(alids, r2=0.05, kb=5000)
    return reader.clump(alids, np.arange(len(alids), 0, -1.0), r2=0.05, kb=5000)


@pytest.mark.parametrize("query", ["proxies", "clump"])
def test_an_absent_key_on_a_masked_chromosome_is_judged_by_that_chromosome(
    masked: Any, query: str
) -> None:
    """`Y:1:A:C` is not in the store. A Store of Y alone refuses r² 0.05 before it looks a key up,
    so the one Store refuses it too, naming Y, alone or beside a present X key: answered, it would
    read as "no proxy" where Y holds no pair below 0.2 to say so."""
    from ogquery.ld import Refusal

    absent = "Y:1:A:C"
    assert masked.matrix([absent]).absent == (absent,), "the key is Absent"
    for alids in ([absent], [absent, f"X:{X_POSITIONS[0]}:A:C"]):
        with pytest.raises(Refusal, match=r"chromosome Y.*t_far=0\.2"):
            _ask(masked, query, alids)


@pytest.mark.parametrize("query", ["proxies", "clump"])
def test_a_request_below_the_store_s_t_far_too_names_the_masked_chromosome_s(
    masked: Any, query: str
) -> None:
    """r² 0.02 is below the Store's t_far (X's, 0.027) as well as Y's (0.2). A Store of Y alone
    refuses it naming 0.2, so the one Store resolves the chromosomes the request names before it
    judges the Store's own t_far, and names Y's, its key present or Absent."""
    from ogquery.ld import Refusal

    assert 0.02 < masked.t_far < Y_T_FAR
    for alids in (["Y:1:A:C"], [f"Y:{Y_POSITIONS[0]}:A:C"]):
        with pytest.raises(Refusal, match=r"chromosome Y.*t_far=0\.2"):
            if query == "proxies":
                masked.proxies(alids, r2=0.02, kb=5000)
            else:
                masked.clump(alids, [1.0], r2=0.02, kb=5000)
    with pytest.raises(Refusal, match=r"t_far=0\.027"):
        masked.proxies([f"X:{X_POSITIONS[0]}:A:C"], r2=0.02, kb=5000)


@pytest.mark.parametrize("query", ["proxies", "clump"])
def test_an_absent_key_on_a_chromosome_the_store_does_not_hold_stays_absent(
    masked: Any, query: str
) -> None:
    """Chromosome 1 is not in the store, which has no t_far of its own for it: the key is Absent,
    and the request is judged by the Store's t_far alone, as before."""
    found = _ask(masked, query, ["1:1000:A:C"])
    assert found.absent == ("1:1000:A:C",) and len(found) == 0


def test_an_empty_region_or_matrix_on_a_masked_chromosome_publishes_its_own_t_far(
    masked: Any,
) -> None:
    """A region of Y holding no variant, and a matrix of an absent Y key, bound every pair they
    could hold by Y's t_far (0.2), not the Store's: their Bound is Y's whether or not a variant is
    there. A region of X does the same with X's."""
    empty = masked.region("Y", 1_000_000, 100_000)
    assert len(empty.variants) == 0, "the region holds no variant"
    assert empty.t_far == Y_T_FAR
    assert masked.matrix(["Y:1:A:C"]).t_far == Y_T_FAR
    assert masked.region("X", 1_000_000, 100_000).t_far == masked.t_far < Y_T_FAR


def test_far_x_pairs_beside_y_are_labelled_by_x_s_own_bound(masked: Any) -> None:
    """X's third variant is beyond near_bp of the others, and their r², 0.111, is above X's t_far
    and below Y's: in a matrix with Y those cells are stored, at X's floor. Labelled or kept by
    Y's t_far, they would be dropped or refused as a number below t_far."""
    x = [f"X:{p}:A:C" for p in X_POSITIONS]
    y = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    assert X_POSITIONS[2] - X_POSITIONS[1] > masked.near_bp, "a far X pair"
    both = masked.matrix([*x, *y])
    np.testing.assert_array_equal(both.r[:3, :3], X_R)
    assert masked.t_far < X_R[0, 2] ** 2 < Y_T_FAR
    kinds = both.kinds()
    assert kinds[0, 2] == "stored" and kinds[1, 2] == "stored"
    assert kinds[4, 6] == "bound", "Y's (b, d) is Y's Bound"


def test_a_matrix_publishes_each_chromosome_s_own_bound(masked: Any) -> None:
    """A matrix of Y alone carries Y's t_far, and one of X and Y labels each NaN by its own
    chromosome's: (b, d) on Y is the Bound r² < 0.2."""
    y = [f"Y:{p}:A:C" for p in Y_POSITIONS]
    x = [f"X:{p}:A:C" for p in X_POSITIONS]
    assert masked.matrix(y).t_far == Y_T_FAR
    assert masked.t_far_of("Y") == Y_T_FAR and masked.t_far_of("X") == masked.t_far
    both = masked.matrix([*x, *y])
    assert both.t_far == Y_T_FAR, "the largest, which bounds every unstored pair"
    assert both.t_far_by_chromosome == {"X": masked.t_far, "Y": Y_T_FAR}
    kinds = both.kinds()
    assert kinds[4, 6] == "bound" and kinds[3, 6] == "stored"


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


def test_a_fileset_whose_samples_and_digest_both_name_a_female_is_refused(
    tmp_path: Path,
) -> None:
    """The review's tampering: Y's selection reads s4 in place of s3, and the mask's
    `samples_sha256` is rewritten to match, its positions on the axis left at s0-s3. The digest
    agrees with the selection, so only the positions can tell: the open refuses, naming the
    fileset, before any call is decoded. Read, s4's calls would flip r(a, b) from +295 to -295."""
    store = write_store(tmp_path, y_subset=[0, 1, 2, 4])
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    mask = document["attributes"]["genotype_store"]["sample_masks"][1]
    mask["samples_sha256"] = samples_sha256(["s0", "s1", "s2", "s4"])
    assert mask["samples"] == MALES, "the mask's positions still name the four males"
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ogquery.ld.InputError, match=r"y\.pgen.*not the axis's samples"):
        ogquery.ld.open(store)


def test_an_axis_permuted_by_its_own_fileset_is_refused(tmp_path: Path) -> None:
    """The review's second tampering: X's fileset, which sets the axis, reads s4 and s0 swapped,
    and Y's selection, subset and digest follow, so Y's mask positions (s0-s3 on the true axis)
    now name s4, a female. Every record agrees with every other; only the psam's own order can
    tell. The axis is the anchor's psam order (ADR 0113, decision 1), so the open refuses the
    anchor's permutation, naming it, before any call is decoded. Read, Y's r(a, b) flips sign."""
    store = write_store(tmp_path)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    record = document["attributes"]["genotype_store"]
    x, y = record["filesets"]
    x["order"] = [4, 1, 2, 3, 0, 5, 6, 7]
    y["subset"], y["order"] = [1, 2, 3, 4], [3, 0, 1, 2]
    record["sample_masks"][1]["samples_sha256"] = samples_sha256(["s4", "s1", "s2", "s3"])
    assert record["panel"]["samples_sha256"] == samples_sha256([f"s{i}" for i in range(N)]), (
        "the axis's digest is of the set, so it cannot see the swap"
    )
    assert record["sample_masks"][1]["samples"] == MALES
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ogquery.ld.InputError, match=r"x\.pgen.*psam's own order"):
        ogquery.ld.open(store)


@pytest.mark.parametrize(
    ("where", "value"),
    [
        ("chromosome mask", -1),  # Python would read masks[-1], Y's own, and agree
        ("fileset mask", -1),
        ("chromosome mask", 1.0),
        ("chromosome n", 4.5),  # int() would read 4, the mask's n, and agree
        ("mask n", 4.0),
        ("chromosome males", 4.5),
        ("chromosome females", False),  # JSON false, which Python would count as 0 females
        ("chromosome far_code_floor", Y_FAR_FLOOR + 0.5),  # int() would read Y's own floor
        ("chromosome partner_code_floor", 0.5),
    ],
)
def test_a_mask_index_or_count_that_is_not_a_whole_number_in_range_is_refused(
    tmp_path: Path, where: str, value: Any
) -> None:
    """A mask's index and a count are whole numbers, and an index names a recorded mask. Read
    loosely, Y's mask -1 is the last mask (Y's own) and its n 4.5 is 4: the store would open as
    if nothing were wrong. So are a chromosome's males and females (or null) and its floors: a
    floor of 229.5 read by `int()` is Y's own 229. Each is refused at open, naming what is
    malformed, as opengwasdb's validation refuses it (review 538b round 2)."""
    store = write_store(tmp_path)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    record = document["attributes"]["genotype_store"]
    target = {
        "chromosome mask": (record["chromosomes"]["Y"], "mask"),
        "fileset mask": (record["filesets"][1], "mask"),
        "chromosome n": (record["chromosomes"]["Y"], "n"),
        "mask n": (record["sample_masks"][1], "n"),
    }.get(where, (record["chromosomes"]["Y"], where.removeprefix("chromosome ")))
    if where == "chromosome partner_code_floor":
        value += record["chromosomes"]["Y"]["partner_code_floor"]
    target[0][target[1]] = value
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ogquery.ld.InputError, match=r"whole number|mask"):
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


@pytest.mark.parametrize(
    ("field", "value"),
    [("subset", -8), ("subset", 8), ("subset", 0.0), ("order", [1, 0, 0, 3]), ("order", [-1])],
)
def test_a_fileset_s_subset_or_order_index_outside_its_range_is_refused_at_open(
    tmp_path: Path, field: str, value: Any
) -> None:
    """Y's subset and order are whole numbers within its psam's samples and its subset's
    positions, judged before any is cast or used (opengwas/opengwasdb#538, review 538c round 2):
    a subset index of −8 reached the uint32 cast and raised OverflowError, not a refusal."""
    store = write_store(tmp_path)
    document = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    y = document["attributes"]["genotype_store"]["filesets"][1]
    assert y["subset"] == MALES and y["samples"] == N
    if field == "subset":
        y["subset"][0] = value
    else:
        y["order"] = value
    (store / "zarr.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ogquery.ld.InputError, match=rf"y\.pgen's {field}"):
        ogquery.ld.open(store)
