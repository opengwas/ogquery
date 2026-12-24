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

import numpy as np
import pytest
import zarr
from contract_reader import BUNDLES, open_query
from forking import WORKERS
from release_edits import copy_release

from ogquery import banded
from ogquery.cli import main
from ogquery.opening import UnreadableRelease

RELEASES = BUNDLES["0.4.0"] / "releases"
DENSE = RELEASES / "dense_observed"
FIRST_ANALYSIS = "a"


@pytest.fixture
def release(tmp_path: Path) -> Path:
    return copy_release(DENSE, tmp_path)


def _damage(chunk: Path) -> None:
    """Flip a byte of `chunk`'s shard index, so its checksum no longer matches."""
    data = bytearray(chunk.read_bytes())
    data[-1] ^= 0xFF
    chunk.write_bytes(bytes(data))


def _posix(error: UnreadableRelease) -> str:
    """`error.path` with `/` separators, as on Windows too."""
    return Path(error.path).as_posix()


def _truncate(metadata: Path) -> None:
    """Cut `metadata` in half, so it is no longer JSON."""
    text = metadata.read_bytes()
    metadata.write_bytes(text[: len(text) // 2])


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
    assert "indexed_subsets/contract/z" in _posix(raised.value)
    assert raised.value.fields == {"path": raised.value.path}


def test_a_broken_indexed_subset_zarr_json_is_unreadable(release: Path) -> None:
    metadata = release / "data.zarr/indexed_subsets/contract/z/zarr.json"
    metadata.write_text("{not json", encoding="utf-8")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS, indexed_subset="contract")
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)
    assert "indexed_subsets/contract/z" in _posix(raised.value)


def test_a_damaged_association_chunk_is_unreadable(release: Path) -> None:
    _damage(release / "data.zarr/z/c/0/0")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS)
    assert _checksum_mismatch(raised.value)
    assert "data.zarr/z/c/0/0" in _posix(raised.value)


def test_a_chunk_that_will_not_decompress_is_unreadable(release: Path) -> None:
    """Bytes inside a shard, which no checksum covers: Blosc refuses them (a RuntimeError,
    which numcodecs 0.18 raises as its subclass `DecodeError`)."""
    chunk = release / "data.zarr/z/c/0/0"
    data = bytearray(chunk.read_bytes())
    for at in range(20, 60):
        data[at] ^= 0x5A
    chunk.write_bytes(bytes(data))
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS)
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "data.zarr/z/c/0/0" in _posix(raised.value)


def test_a_damaged_top_hit_chunk_is_unreadable(release: Path) -> None:
    _damage(release / "data.zarr/top_hits/p_5e_08/z/c/0")
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.top_hits(threshold=5e-8)
    assert _checksum_mismatch(raised.value)
    assert "top_hits/p_5e_08/z" in _posix(raised.value)


def test_a_damaged_rho_chunk_is_unreadable(release: Path) -> None:
    """A Dense facade reads its Rho Matrix as it opens: the damage is met there."""
    _damage(release / "data.zarr/rho/rho/c/0")
    with pytest.raises(UnreadableRelease) as raised:
        open_query(release).rho_matrix()
    assert _checksum_mismatch(raised.value)
    assert "rho/rho" in _posix(raised.value)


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


@pytest.mark.parametrize(
    "metadata",
    [
        "manifest.json",
        "data.zarr/zarr.json",
        "data.zarr/top_hits/p_5e_08/zarr.json",
        "data.zarr/indexed_subsets/contract/zarr.json",
    ],
)
def test_metadata_damaged_before_any_read_is_unreadable(release: Path, metadata: str) -> None:
    """Opening a release reads its manifest and enumerates its tiers and subsets: damage there
    is met before the facade's first read."""
    _truncate(release / metadata)
    with pytest.raises(UnreadableRelease) as raised:
        open_query(release)
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)
    assert _posix(raised.value).endswith(metadata.removesuffix("/zarr.json"))


def test_a_hybrid_s_damaged_component_manifest_is_unreadable(tmp_path: Path) -> None:
    release = copy_release(RELEASES / "hybrid_observed", tmp_path)
    _truncate(release / "dense/manifest.json")
    with pytest.raises(UnreadableRelease) as raised:
        open_query(release)
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)
    assert _posix(raised.value).endswith("dense/manifest.json")


def test_info_refuses_a_release_whose_root_metadata_is_damaged(release: Path) -> None:
    """Refused (exit 3), as any release that cannot be opened is, not an internal error."""
    _truncate(release / "data.zarr/zarr.json")
    assert main(["info", "-s", str(release)]) == 3


def test_a_truncated_variant_sidecar_is_unreadable(release: Path) -> None:
    """A release's `.npy` file one byte short: numpy cannot map it. The cause is numpy's
    `ValueError` on POSIX and the `OSError` (WinError 8) Windows' mmap raises."""
    sidecar = release / "variant_cpra_keys.npy"
    sidecar.write_bytes(sidecar.read_bytes()[:-1])
    with pytest.raises(UnreadableRelease) as raised:
        open_query(release)
    assert isinstance(raised.value.__cause__, (ValueError, OSError))
    assert _posix(raised.value).endswith("variant_cpra_keys.npy")


def test_a_manifest_that_is_not_utf_8_is_unreadable(release: Path) -> None:
    manifest = release / "manifest.json"
    manifest.write_bytes(b"\xff" + manifest.read_bytes())
    with pytest.raises(UnreadableRelease) as raised:
        open_query(release)
    assert isinstance(raised.value.__cause__, UnicodeDecodeError)
    assert _posix(raised.value).endswith("manifest.json")
    assert main(["info", "-s", str(release)]) == 3


def _banded_z(release: Path) -> None:
    """The Z plane cut into shards of 80 rows, four bands: a whole Analysis is read by band,
    on forked workers where there are several (`dense_columns.read_columns`)."""
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    old = group["z"]
    values, fill, attributes = np.asarray(old[...]), old.fill_value, dict(old.attrs)
    del group["z"]
    made = group.create_array(
        "z", shape=values.shape, dtype=values.dtype, chunks=(40, values.shape[1]),
        shards=(80, values.shape[1]), fill_value=fill, attributes=attributes,
    )
    made[...] = values


@pytest.mark.parametrize("workers", WORKERS)
def test_a_damaged_band_s_chunk_is_unreadable_on_any_worker(
    release: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """A damaged chunk of a whole Analysis read by band is `UnreadableRelease`, naming the
    chunk and keeping zarr's error as its cause, read in this process or on forked workers:
    a worker classifies its own damage, as a pool carries no traceback to classify."""
    _banded_z(release)
    _damage(release / "data.zarr/z/c/1/0")
    monkeypatch.setattr(banded, "DEFAULT_WORKERS", workers)
    query = open_query(release)
    with pytest.raises(UnreadableRelease) as raised:
        query.analysis(FIRST_ANALYSIS)
    assert _checksum_mismatch(raised.value)
    assert "data.zarr/z/c/1/0" in _posix(raised.value)


@pytest.mark.parametrize("workers", WORKERS)
def test_a_damaged_chunk_in_a_walk_s_grouped_read_is_unreadable(
    release: Path, workers: int
) -> None:
    """The walk reads the Analyses it asks whole in one grouped read before it asks them
    (`dense_columns.holding_analyses`): a damaged chunk met there is `UnreadableRelease`,
    naming it and keeping zarr's error, in this process as on forked workers."""
    from ogquery import digests

    _banded_z(release)
    reference = digests.reference_of(open_query(release))
    _damage(release / "data.zarr/z/c/1/0")
    with pytest.raises(UnreadableRelease) as raised:
        for _ in digests.projected_answers(release, reference, workers=workers):
            pass
    assert _checksum_mismatch(raised.value)
    assert "data.zarr/z/c/1/0" in _posix(raised.value)
