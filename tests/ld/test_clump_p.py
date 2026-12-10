"""`LDStore.clump` takes plink2's `--clump-p1` and `--clump-p2` (opengwas/ogquery#41)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import support
from support import alids, panel_data, passing_rows

import ogquery.ld
from ogquery.ld.format import RefusalReason
from ogquery.stats import p_values_from_z

# plink2 v2.0.0-a.6.9LM, run once on the host (not at test time), k = 0, on the Test Panel's
# passing rows with p = erfc(|z| / sqrt 2) and IDs r<row>:
#   plink2 --pgen panel.pgen --pvar <panel.pvar with ID r<row>> --psam panel.psam
#     --extract <passing rows> --clump <ID/P sumstats> --clump-p1 1e-3 --clump-p2 1e-2
#     --clump-r2 0.01 --clump-kb 3000 --clump-unphased --clump-id-field ID --clump-p-field P
# Each key is a lead row (plink2's order, most significant first); each value is its SP2 column,
# the members with p < p2. At p1 = p2 = 1e-3 plink2 finds the same leads: p2 changes members only.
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


def _answer() -> tuple[ogquery.ld.LDStore, list[str], np.ndarray, np.ndarray, np.ndarray]:
    store = ogquery.ld.open(support.TEST_STORE_K0)
    assert store.provenance["adjustment"]["k"] == 0
    z = panel_data().gwas().z
    rows = passing_rows()
    return store, alids(rows), np.abs(z[rows]), p_values_from_z(z[rows]), rows


def test_clump_with_p1_and_p2_equals_plink2_leads_and_members_at_k0() -> None:
    store, names, score, p, rows = _answer()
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
    store, names, score, p, _ = _answer()
    got = store.clump(names, score, r2=0.01, kb=3000, p=p, p1=P1, p2=P2)
    p_of = dict(zip(names, p.tolist(), strict=True))
    assert all(p_of[a] < P1 for a in got.leads())
    member_only = [a for a in got.alid.tolist() if p_of[a] >= P1]
    assert member_only, "the tier must hold members for this to mean anything"
    assert all(a not in set(got.leads()) for a in member_only)


def test_p_zero_is_accepted_and_ranked_by_score() -> None:
    store, names, score, p, _ = _answer()
    p = p.copy()
    p[np.argmax(score)] = 0.0
    got = store.clump(names, score, r2=0.01, kb=3000, p=p, p1=P1, p2=P2)
    assert got.leads()[0] == names[int(np.argmax(score))]


def test_an_absent_hit_stays_absent_whatever_its_p() -> None:
    store, names, score, p, _ = _answer()
    got = store.clump(
        [*names[:5], "1:1:A:T"], [*score[:5], 1.0], r2=0.01, kb=3000, p=[*p[:5], 0.5], p1=P1, p2=P2
    )
    assert got.absent == ("1:1:A:T",)
    assert "1:1:A:T" not in got.above_p2


@pytest.mark.parametrize("r2", [0.01, 0.1])
def test_without_p_the_answer_is_the_one_a_clump_without_p_gave(r2: float) -> None:
    store, names, score, _, _ = _answer()
    got = store.clump(names, score, r2=r2, kb=3000)
    assert got.above_p2 == () and got.unled == ()
    # p1 = p2 = 1 with every p at 0 keeps every hit and lets every hit lead: the same answer.
    same = store.clump(names, score, r2=r2, kb=3000, p=np.zeros(len(names)), p1=1.0, p2=1.0)
    for field in ("alid", "chrom", "position", "score", "lead", "r"):
        np.testing.assert_array_equal(getattr(got, field), getattr(same, field))
    assert (got.absent, got.r2, got.window_bp) == (same.absent, same.r2, same.window_bp)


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
