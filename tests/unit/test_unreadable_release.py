"""A damaged GWAS Store Release raises `UnreadableRelease`, not a bare error (ogquery#69).

Each test damages a private copy of a 0.4.0 contract-bundle Dense release -- a chunk's bytes
or an array's `zarr.json` -- and reads it through `query_release(open_release(path))`, as a
client does. The error is ogquery's, a `ValueError` still, naming the array or file whose read
failed and keeping zarr's or json's own error as its cause. ogquery's own refusals are never
converted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from contract_reader import BUNDLES, open_query
from release_edits import copy_release

from ogquery.opening import UnreadableRelease

DENSE = BUNDLES["0.4.0"] / "releases" / "dense_observed"
FIRST_ANALYSIS = "a"


@pytest.fixture
def release(tmp_path: Path) -> Path:
    return copy_release(DENSE, tmp_path)


def _damage(chunk: Path) -> None:
    """Flip a byte of `chunk`'s shard index, so its checksum no longer matches."""
    data = bytearray(chunk.read_bytes())
    data[-1] ^= 0xFF
    chunk.write_bytes(bytes(data))


def _checksum_mismatch(error: UnreadableRelease) -> bool:
    cause = error.__cause__
    return type(cause) is ValueError and "checksum" in str(cause)


def test_a_damaged_indexed_subset_chunk_is_unreadable(release: Path) -> None:
    _damage(release / "data.zarr/indexed_subsets/contract/z/c/0/0")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS, indexed_subset="contract")
    assert isinstance(raised.value, ValueError)
    assert _checksum_mismatch(raised.value)
    assert "indexed_subsets/contract/z" in raised.value.path
    assert raised.value.fields == {"path": raised.value.path}


def test_a_broken_indexed_subset_zarr_json_is_unreadable(release: Path) -> None:
    metadata = release / "data.zarr/indexed_subsets/contract/z/zarr.json"
    metadata.write_text("{not json", encoding="utf-8")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS, indexed_subset="contract")
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)
    assert "indexed_subsets/contract/z" in raised.value.path


def test_a_damaged_association_chunk_is_unreadable(release: Path) -> None:
    _damage(release / "data.zarr/z/c/0/0")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS)
    assert _checksum_mismatch(raised.value)
    assert "data.zarr/z/c/0/0" in raised.value.path


def test_a_chunk_that_will_not_decompress_is_unreadable(release: Path) -> None:
    """Bytes inside a shard, which no checksum covers: Blosc refuses them (a RuntimeError)."""
    chunk = release / "data.zarr/z/c/0/0"
    data = bytearray(chunk.read_bytes())
    for at in range(20, 60):
        data[at] ^= 0x5A
    chunk.write_bytes(bytes(data))
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS)
    assert type(raised.value.__cause__) is RuntimeError
    assert "data.zarr/z/c/0/0" in raised.value.path


def test_a_damaged_top_hit_chunk_is_unreadable(release: Path) -> None:
    _damage(release / "data.zarr/top_hits/p_5e_08/z/c/0")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.top_hits(threshold=5e-8)
    assert _checksum_mismatch(raised.value)
    assert "top_hits/p_5e_08/z" in raised.value.path


def test_a_damaged_rho_chunk_is_unreadable(release: Path) -> None:
    """A Dense facade reads its Rho Matrix as it opens: the damage is met there."""
    _damage(release / "data.zarr/rho/rho/c/0")
    with pytest.raises(UnreadableRelease) as raised:
        open_query(release).rho_matrix()
    assert _checksum_mismatch(raised.value)
    assert "rho/rho" in raised.value.path


def test_an_unknown_analysis_is_not_converted(release: Path) -> None:
    from ogquery.analyses import UnknownAnalysisError

    with pytest.raises(UnknownAnalysisError):
        open_query(release).analysis("no-such-analysis")


def test_a_value_error_of_ogquery_s_own_is_not_converted(
    release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ogquery.associations.dense import DenseGridReader

    def broken(*_: object, **__: object) -> None:
        raise ValueError("ogquery's own bug")

    monkeypatch.setattr(DenseGridReader, "read", broken)
    with pytest.raises(ValueError, match="ogquery's own bug") as raised:
        open_query(release).analysis(FIRST_ANALYSIS)
    assert type(raised.value) is ValueError
