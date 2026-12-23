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


def test_the_stream_keeps_no_view_of_the_variant_table() -> None:
    """The first row the streamed walk keeps (`_first_rows`, as `_is_cpra` reads it) is a
    copy: once the table is dropped, its arrays are freed, every one."""
    import gc
    import weakref

    from ogquery.variant_columns import VariantColumns

    columns = {
        "cpra": np.asarray(["1:5:A:C", "1:6:G:T", "2:7:C:A"], dtype=object),
        "chromosome": np.asarray(["1", "1", "2"], dtype=object),
        "position": np.asarray([5, 6, 7], dtype=np.int64),
    }
    table = VariantColumns(np.arange(3, dtype=np.int64), columns)
    backing = [weakref.ref(values) for values in [table.index, *table.columns.values()]]
    first = digests._first_rows(table)
    del table, columns
    gc.collect()
    alive = [k for k, ref in enumerate(backing) if ref() is not None]
    assert alive == [], f"arrays {alive} of the dropped table are still held"
    assert digests._is_cpra(first) and first[0]["cpra"] == "1:5:A:C"


@pytest.mark.parametrize("release", RELEASES, ids=[r.name for r in RELEASES])
def test_the_reference_reads_the_axis_s_typed_columns_as_they_are(release: Any) -> None:
    """The keys and chromosomes `reference_of` reads are the axis's own `str` columns, taken
    as they are, with no pass over every row to copy them (47 M rows on OGS-00011)."""
    with open_query(release) as q:
        variants = digests.variant_columns(q)
    key = "cpra" if "cpra" in variants.columns else "alid"
    assert digests._key_column(variants) is variants.columns[key]
    assert digests._sites(variants)[0] is variants.columns["chromosome"]


def test_an_adapter_s_untyped_columns_are_still_made_text() -> None:
    """A table from rows (`VariantColumns.of_table`, an adapter's) is converted as before."""
    from ogquery.variant_columns import VariantColumns

    table = VariantColumns.of_table(
        {0: {"alid": "1:5:A:C", "chromosome": 1, "position": 5},
         1: {"alid": "1:6:G:T", "chromosome": 1, "position": 6}}
    )
    assert digests._sites(table)[0].tolist() == ["1", "1"]
    assert digests._key_column(table).tolist() == ["1:5:A:C", "1:6:G:T"]


ALL_RELEASES = [
    *RELEASES, *sorted((BUNDLES["0.3.0"] / "releases").iterdir())
]


@pytest.mark.parametrize(
    "release", ALL_RELEASES, ids=[f"{r.parent.parent.name}/{r.name}" for r in ALL_RELEASES]
)
def test_a_native_reference_is_read_from_the_key_and_position_sidecars(
    release: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a native release `reference_of(q)` reads every row's key and site from the
    packed key and position sidecars, and whole rows for the variants it samples alone:
    never the table's columns, which split every key in Python (47 M CPRAs on OGS-00011).
    It is the Reference the columns give."""
    from ogquery.variant_axis import VariantAxis

    with open_query(release) as q:
        want = digests.reference_of(q, digests.variant_columns(q))

        def refused(self: Any, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the whole table's columns are read")

        if not q._variant_axis.reads_table:  # a 0.2-series table keeps no sidecars
            monkeypatch.setattr(VariantAxis, "variant_columns", refused)
        got = digests.reference_of(q)
    assert got == want
    assert got.to_json() == want.to_json()
