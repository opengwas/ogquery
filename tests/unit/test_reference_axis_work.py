"""A reference's questions chosen without serial work over the whole axis (opengwas/opengwasdb#599
round 4).

`reference_of` over a variant table's columns sampled the spread variants from a list of every
row index (47 M Python ints on OGS-00011, about 1.7 GB) and measured each key's UTF-8 length
by encoding it alone. The spread is a range sampled; the lengths are the keys' UTF-8 offsets,
encoded together.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from contract_reader import BUNDLES, open_query

from ogquery import digests
from ogquery.variant_keys import VariantKeys

RELEASES = sorted((BUNDLES["0.4.0"] / "releases").iterdir())


class _Unencodable(str):
    """A key that refuses to be encoded alone: only a batched encoding reads it."""

    def encode(self, *args: Any, **kwargs: Any) -> bytes:
        raise AssertionError("a key encoded alone")


@pytest.mark.parametrize("release", RELEASES, ids=[r.name for r in RELEASES])
def test_the_spread_is_sampled_from_a_range(
    release: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No list of every row is made to sample the spread variants, and the reference is the
    one the list gave."""
    with open_query(release) as q:
        variants = digests.variant_columns(q)
        want = digests.reference_of(q, variants)
        spread = digests._spread
        sizes: list[int] = []

        def counted(values: list[Any], count: int) -> list[Any]:
            sizes.append(len(values))
            return spread(values, count)

        monkeypatch.setattr(digests, "_spread", counted)
        got = digests.reference_of(q, variants)
    assert len(variants) != len(q.analyses_table()), "the two lists are told apart"
    assert len(variants) not in sizes, "a list of every row was sampled"
    assert got.to_json() == want.to_json()


@pytest.mark.parametrize("n", [0, 1, 6, 7, 8, 334, 9_999])
def test_a_sampled_range_is_the_list_s_spread(n: int) -> None:
    count = digests.N_VARIANTS_ASKED
    assert digests._spread_range(n, count) == digests._spread(list(range(n)), count)


def test_probed_keys_are_measured_together() -> None:
    """The probes' lengths are the keys' UTF-8 lengths, measured without encoding a key
    alone; a key of several bytes a character is measured in bytes."""
    plain = [f"1:{i}:A:{'C' * (i % 9 + 1)}" for i in range(200)]
    keys = np.empty(len(plain), dtype=object)
    keys[:] = [_Unencodable(k) for k in plain]
    want = digests.probed_alids({i: {"alid": k} for i, k in enumerate(plain)})
    assert digests._probed_columns(keys) == want
    wide = np.asarray(["1:5:A:é", "1:5:A:CC", "1:7:G:T"], dtype=object)
    assert np.array_equal(VariantKeys(wide, [0, 1, 2]).byte_lengths(), [8, 8, 7])
