r"""`LDStore.clump` takes plink2's `--clump-p1` and `--clump-p2` (opengwas/ogquery#41).

`PLINK2_LEADS_AND_MEMBERS` is plink2 v2.0.0-b.1.4 64-bit (7 Nov 2026)'s answer, run once on the
host, not at test time, in a scratch directory that holds three files made from the Test Panel
(`tests/ld/data/test-panel`):

- `rowid.pvar`: `panel.pvar` with the ID column set to `r<row>`, row the 0-based record number;
- `extract.txt`: `r<row>` of every row with a z in `gwas/z.tsv` (the 1,056 passing rows);
- `gwas.sumstats`: header `ID<TAB>P`, then `r<row><TAB>repr(math.erfc(abs(z) / math.sqrt(2)))`.

The command, as the run log records it, run in that directory::

    PANEL=/data/opengwasdb/work/orchestrate/ogquery-37/wt/41/tests/ld/data/test-panel
    plink2 --pgen $PANEL/panel.pgen --pvar rowid.pvar --psam $PANEL/panel.psam \
      --extract extract.txt --clump gwas.sumstats --clump-p1 1e-3 --clump-p2 1e-2 \
      --clump-r2 0.01 --clump-kb 3000 --clump-unphased --clump-id-field ID \
      --clump-p-field P --out clump_d

(`$PANEL` is the repository's `tests/ld/data/test-panel`, in the worktree it was run from; the
log records `--pgen` and `--psam` as those absolute paths). At p1 = p2 = 5e-8 the same inputs
reproduce the committed
golden `clump_r2_0.01.clumps`. Each key is a lead row (plink2's order, most significant first);
each value is that lead's SP2 column of `clump_d.clumps`, the members with p < p2. At
p1 = p2 = 1e-3 plink2 finds the same leads: p2 changes members only.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import support
from fingerprint import answer_fingerprint
from support import alids, panel_data, passing_rows

import ogquery.ld
from ogquery.ld.format import RefusalReason
from ogquery.stats import p_values_from_z

PLINK2_LEADS_AND_MEMBERS = {
    612: [
        592,
        601,
        602,
        606,
        607,
        608,
        609,
        610,
        611,
        613,
        616,
        617,
        618,
        619,
        620,
        621,
        623,
        625,
        626,
        627,
        629,
        633,
        634,
        636,
        637,
        638,
        639,
        640,
        641,
        646,
    ],
    421: [
        368,
        405,
        409,
        412,
        416,
        418,
        419,
        420,
        424,
        427,
        428,
        429,
        430,
        431,
        432,
        434,
        435,
        442,
        446,
        447,
        450,
        454,
    ],
    774: [668, 688, 768, 769, 770, 772, 775],
    537: [
        496,
        497,
        510,
        512,
        513,
        514,
        516,
        518,
        519,
        522,
        523,
        524,
        525,
        527,
        530,
        531,
        533,
        534,
        535,
        536,
        538,
        539,
        542,
        543,
        561,
        648,
    ],
    353: [349, 350, 351, 354, 355, 357, 358, 361, 362, 363, 365, 367],
    798: [],
    287: [283, 284, 286, 288, 289, 296, 298, 299, 308],
    730: [
        575,
        669,
        672,
        673,
        674,
        675,
        676,
        679,
        682,
        685,
        687,
        689,
        690,
        692,
        693,
        694,
        695,
        702,
        703,
        706,
        707,
        708,
        709,
        710,
        713,
        718,
        719,
        720,
        722,
        723,
        725,
        727,
        733,
        735,
        736,
        738,
        742,
        747,
    ],
    931: [891, 903, 907, 913],
}
P1, P2 = 1e-3, 1e-2


def _inputs() -> tuple[ogquery.ld.LDStore, list[str], np.ndarray, np.ndarray, np.ndarray]:
    store = ogquery.ld.open(support.TEST_STORE_K0)
    assert store.provenance["adjustment"]["k"] == 0
    z = panel_data().gwas().z
    rows = passing_rows()
    return store, alids(rows), np.abs(z[rows]), p_values_from_z(z[rows]), rows


def test_clump_with_p1_and_p2_equals_plink2_leads_and_members_at_k0() -> None:
    store, names, score, p, rows = _inputs()
    got = store.clump(names, score, r2=0.01, kb=3000, p=p, p1=P1, p2=P2)
    row_of = dict(zip(names, rows.tolist(), strict=True))
    leads = [row_of[a] for a in got.leads()]
    assert leads == list(PLINK2_LEADS_AND_MEMBERS)
    for lead, members in PLINK2_LEADS_AND_MEMBERS.items():
        mine = sorted(
            row_of[a]
            for a, led_by in zip(got.alid, got.lead, strict=True)
            if led_by == names[rows.tolist().index(lead)] and a != led_by
        )
        assert mine == members, f"lead {lead}"
    # The tiers: nothing at or above p2 is in the answer, and it is named apart from `absent`.
    assert got.absent == ()
    assert set(got.above_p2) == {a for a, v in zip(names, p, strict=True) if v >= P2}
    assert not set(got.above_p2) & set(got.alid.tolist())
    # A hit with p1 <= p < p2 that no lead reaches has no row, and is named in `unled`.
    clumped = set(got.alid.tolist())
    assert set(got.unled) == {a for a, v in zip(names, p, strict=True) if v < P2} - clumped
    assert got.unled and len(got.alid) + len(got.above_p2) + len(got.unled) == len(names)


def test_a_member_only_hit_never_leads() -> None:
    store, names, score, p, _ = _inputs()
    got = store.clump(names, score, r2=0.01, kb=3000, p=p, p1=P1, p2=P2)
    p_of = dict(zip(names, p.tolist(), strict=True))
    assert all(p_of[a] < P1 for a in got.leads())
    member_only = [a for a in got.alid.tolist() if p_of[a] >= P1]
    assert member_only, "the tier must hold members for this to mean anything"
    assert all(a not in set(got.leads()) for a in member_only)


def test_p_zero_is_accepted_and_ranked_by_score() -> None:
    store, names, score, p, _ = _inputs()
    p = p.copy()
    p[np.argmax(score)] = 0.0
    got = store.clump(names, score, r2=0.01, kb=3000, p=p, p1=P1, p2=P2)
    assert got.leads()[0] == names[int(np.argmax(score))]


def test_an_absent_hit_stays_absent_whatever_its_p() -> None:
    store, names, score, p, _ = _inputs()
    got = store.clump(
        [*names[:5], "1:1:A:T"], [*score[:5], 1.0], r2=0.01, kb=3000, p=[*p[:5], 0.5], p1=P1, p2=P2
    )
    assert got.absent == ("1:1:A:T",)
    assert "1:1:A:T" not in got.above_p2


#: `answer_fingerprint` of the integration tip's (`orch/37-client-ready` at 9ad9b70) answer, every
#: field it had then. Produced by `store.clump([*names, "1:1:A:T"], [*score, 1.0], r2=r2, kb=3000)`
#: on `_inputs()`'s store and rows, run in the clean checkout of that commit (`wt/baseline`, with
#: `ogquery.__file__` under it), and `answer_fingerprint` of `{k: getattr(got, k)}` for `alid`,
#: `chrom`, `position`, `score`, `lead`, `r`, `absent`, `r2`, `window_bp`, as `_fingerprint` does.
TIP_FINGERPRINT = {
    0.01: "702b54a5ed0d61c9561677c0efd041e7e14c824589b52d21259c91de54d6d16e",
    0.1: "ea300ae6790284b4e90e385852270f1d06e67044f9611081553273a933a790ae",
}


def _fingerprint(got: ogquery.ld.Clumps) -> str:
    fields = ("alid", "chrom", "position", "score", "lead", "r", "absent", "r2", "window_bp")
    return answer_fingerprint({k: getattr(got, k) for k in fields})


@pytest.mark.parametrize("r2", [0.01, 0.1])
def test_without_p_the_answer_is_the_integration_tip_s(r2: float) -> None:
    store, names, score, _, _ = _inputs()
    got = store.clump([*names, "1:1:A:T"], [*score, 1.0], r2=r2, kb=3000)
    assert got.absent == ("1:1:A:T",)
    assert _fingerprint(got) == TIP_FINGERPRINT[r2]
    assert got.above_p2 == () and got.unled == ()


@pytest.mark.genotype
def test_a_p_filter_never_hides_a_restricted_chromosome_from_its_judgement() -> None:
    pytest.importorskip("pgenlib")
    from test_genotype_masks import Y_POSITIONS, write_store

    with tempfile.TemporaryDirectory() as tree, ogquery.ld.open(write_store(Path(tree))) as masked:
        y = [f"Y:{p}:A:C" for p in Y_POSITIONS]
        # Every Y hit is at or above p2: filtered out, yet the request is refused, naming Y.
        with pytest.raises(ogquery.ld.Refusal, match=r"chromosome Y.*t_far=0\.2"):
            masked.clump(
                y, np.arange(len(y), 0, -1.0), r2=0.05, kb=5000, p=[0.5] * len(y), p1=P1, p2=P2
            )


def test_one_alid_requested_with_two_p_is_refused_equal_p_is_not() -> None:
    store, names, score, p, _ = _inputs()
    name = names[0]
    with pytest.raises(ogquery.ld.Refusal) as refused:
        store.clump([name, name], [3.0, 9.0], r2=0.01, kb=3000, p=[1e-4, 5e-3], p1=P1, p2=P2)
    assert refused.value.reason is RefusalReason.INVALID
    assert (
        name in str(refused.value)
        and "0.0001" in str(refused.value)
        and "0.005" in str(refused.value)
    )
    got = store.clump([name, name], [3.0, 9.0], r2=0.01, kb=3000, p=[1e-4, 1e-4], p1=P1, p2=P2)
    assert len(got) == 2 and set(got.leads().tolist()) == {name}


@pytest.mark.parametrize(
    ("kwargs", "named"),
    [
        ({"p": [0.1, 0.1, 0.1]}, "p1, p2 missing"),
        ({"p1": 1e-3, "p2": 1e-2}, "p missing"),
        ({"p": [0.1, 0.1, 0.1], "p1": 1e-3}, "p2 missing"),
        ({"p": [0.1, 0.1, 0.1], "p2": 1e-3}, "p1 missing"),
        ({"p": [0.1, math.nan, 0.1], "p1": 1e-3, "p2": 1e-2}, "nan"),
        ({"p": [0.1, -0.5, 0.1], "p1": 1e-3, "p2": 1e-2}, "-0.5"),
        ({"p": [0.1, 1.5, 0.1], "p1": 1e-3, "p2": 1e-2}, "1.5"),
        ({"p": [0.1, 0.1], "p1": 1e-3, "p2": 1e-2}, "(2,)"),
        ({"p": [0.1] * 3, "p1": math.nan, "p2": 1e-2}, "nan"),
        ({"p": [0.1] * 3, "p1": 0.0, "p2": 1e-2}, "p1 must be in (0, 1], not 0.0"),
        ({"p": [0.1] * 3, "p1": -1e-3, "p2": 1e-2}, "-0.001"),
        ({"p": [0.1] * 3, "p1": 1e-3, "p2": 2.0}, "p2 must be in (0, 1], not 2.0"),
        ({"p": [0.1] * 3, "p1": 1e-3, "p2": math.nan}, "nan"),
        ({"p": [0.1] * 3, "p1": 1e-2, "p2": 1e-3}, "p1 0.01, p2 0.001"),
    ],
)
def test_each_bad_p_input_is_refused_naming_it(kwargs: dict[str, object], named: str) -> None:
    store = ogquery.ld.open(support.TEST_STORE)
    with pytest.raises(ogquery.ld.Refusal) as refused:
        store.clump(alids(passing_rows()[:3]), np.array([6.0, 5.0, 4.0]), r2=0.1, kb=1000, **kwargs)  # type: ignore[arg-type]
    assert refused.value.reason is RefusalReason.INVALID
    assert named in str(refused.value)


def test_an_absent_alid_requested_with_two_p_is_refused_too() -> None:
    store, names, score, p, _ = _inputs()
    with pytest.raises(ogquery.ld.Refusal) as refused:
        store.clump(
            [names[0], "1:1:A:T", "1:1:A:T"],
            [3.0, 1.0, 2.0],
            r2=0.01,
            kb=3000,
            p=[1e-4, 1e-4, 5e-3],
            p1=P1,
            p2=P2,
        )
    assert refused.value.reason is RefusalReason.INVALID
    assert "1:1:A:T" in str(refused.value) and "0.005" in str(refused.value)
