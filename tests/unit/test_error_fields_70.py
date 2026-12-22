"""Identity and sample-size refusals carry what they refer to (#70)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from contract_reader import open_query
from test_r2_pred_read import _expected, _ids_of

import ogquery.associations.record as record
from ogquery.identity import MalformedIdentity, UnsupportedChromosome


def test_a_malformed_identifier_among_several_is_named(
    built_0_4: Callable[[str], Path],
) -> None:
    with open_query(built_0_4("dense_completed")) as q:
        with pytest.raises(MalformedIdentity) as refused:
            q.lookup(["1:100:A:C", "1:0:A:C"], [])
    assert refused.value.identifier == "1:0:A:C"
    assert refused.value.fields == {
        "reason": "",
        "identifier": "1:0:A:C",
    }


def test_a_bad_allele_and_a_bad_rsid_name_themselves(
    built_0_4: Callable[[str], Path],
) -> None:
    with open_query(built_0_4("dense_completed")) as q:
        for asked in ("1:100:X:C", "rs0"):
            with pytest.raises(MalformedIdentity) as refused:
                q.lookup([asked], [])
            assert refused.value.fields["identifier"] == asked


def test_an_unsupported_chromosome_names_the_identifier(
    built_0_4: Callable[[str], Path],
) -> None:
    with open_query(built_0_4("dense_completed")) as q:
        with pytest.raises(UnsupportedChromosome) as refused:
            q.lookup(["27:100:A:C"], [])
    assert refused.value.identifier == "27:100:A:C"
    assert refused.value.fields == {"chromosome": "27", "identifier": "27:100:A:C"}


def test_a_refusal_raised_without_an_identifier_keeps_its_fields() -> None:
    assert UnsupportedChromosome("27").fields == {"chromosome": "27"}
    assert MalformedIdentity("x").fields == {"reason": ""}


@pytest.mark.parametrize(
    ("layout", "named"),
    [
        ("dense_completed", ["b"]),
        ("hybrid_completed", ["trait_b"]),
        ("ragged_completed", ["a", "b"]),
    ],
)
def test_every_analysis_without_a_sample_size_is_listed(
    copy_built_0_4: Callable[[str], Path], layout: str, named: list[str]
) -> None:
    release = copy_built_0_4(layout)
    variants = sorted({v for v, _ in _expected(release, layout)})
    table = release / "analyses.tsv"
    lines = table.read_text(encoding="utf-8").split("\n")
    columns = lines[0].lstrip("#").split("\t")
    blank = [columns.index(c) for c in ("completion_reference_n", "sample_size") if c in columns]
    assert blank
    for i in range(1, len(lines)):
        if lines[i]:
            cells = lines[i].split("\t")
            for c in blank:
                cells[c] = ""
            lines[i] = "\t".join(cells)
    table.write_text("\n".join(lines), encoding="utf-8")
    with open_query(release) as q:
        ids = [r["analysis_id"] for r in q.analyses_table().values()]
        cpra = _ids_of(q, variants)
        with pytest.raises(record.MissingSampleSize) as refused:
            q.lookup(cpra, ids)
    assert refused.value.analysis_ids == tuple(named)
    assert refused.value.fields == {"analysis_ids": named}
