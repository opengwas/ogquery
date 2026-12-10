"""`LDStore.t_partner` and `LDStore.chromosomes`: the Partner Threshold and the chromosomes held,
public beside `t_far`, `near_bp` and `far_bp`, read from the store's reader (opengwas/ogquery#42).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from store_copies import T_PARTNER, TEST_STORE, unpartnered
from test_partner_row_reads import CHROMOSOMES

import ogquery.ld
from ogquery.ld.format import InputError
from ogquery.ld.store.reader import PartnerRowsMissing


def test_an_ld_store_s_t_partner_and_chromosomes_are_recorded_ones() -> None:
    with ogquery.ld.open(TEST_STORE) as store:
        assert store.t_partner == store.provenance["t_partner"] == T_PARTNER
        assert store.chromosomes == CHROMOSOMES
        assert all(store.t_far_of(chrom) == store.t_far for chrom in store.chromosomes)


def test_a_genotype_store_s_t_partner_and_chromosomes_are_recorded_ones(
    genotype_store: Path,
) -> None:
    with ogquery.ld.open(genotype_store) as store:
        assert store.t_partner == store.provenance["t_partner"] == T_PARTNER
        assert store.chromosomes == CHROMOSOMES


def test_a_store_without_partner_rows_refuses_t_partner_naming_the_component(
    tmp_path: Path,
) -> None:
    with ogquery.ld.open(unpartnered(tmp_path / "store")) as store:
        assert store.chromosomes == CHROMOSOMES
        with pytest.raises(PartnerRowsMissing, match=r"no Partner Rows \(partners/\)") as raised:
            _ = store.t_partner
        assert isinstance(raised.value, InputError), "an InputError, as every caller catches it"
