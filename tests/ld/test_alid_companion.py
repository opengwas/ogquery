"""The local ALID companion (ADR 0098) is read wherever the Store was written (ogquery#2).

A companion pins the canonical files it was derived from by their paths relative to the Store,
and a reader compares those pins with the files it finds. opengwasdb derives companions on Linux,
so a published manifest's keys are spelt with `/`. A reader on Windows forms the same relative
paths with `\\`, and compared as strings every pin differed: a valid companion was refused there.
The pins are compared as POSIX paths (`layout.alid_mmap_sources`).

The companion here is written by the test from the Test Store's own ALID index, in the schema
the reader checks (`layout.alid_mmap_manifest`): the payloads are the index's bytes, so no build
code is needed. Windows is reproduced on any platform by making `relative_to` give Windows paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from store_copies import copy_store
from support import TEST_STORE_K0, alids, panel_data, passing_rows
from windows_paths import BackslashRelative, StatShifted

import ogquery.ld
from ogquery.ld.store import layout


def with_companion(store: Path, names: layout.IndexNames = layout.SORTED_INDEX) -> Path:
    """Publish a companion of `store`'s key index, as a Linux derivation publishes one, under
    the names of the store's version (`names`: a sorted store's by default)."""
    root = zarr.open_group(str(store), mode="r")
    keys = np.asarray(root[names.key][:], dtype=np.uint8)
    rows = np.asarray(root[names.row][:]).astype(layout.ALID_MMAP_ROW_DTYPE)
    count = len(rows)
    assert len(keys) == count * layout.ALID_INDEX_WIDTH
    sources = layout.alid_mmap_sources(store, names)
    partial = store / names.mmap / "partial"
    partial.mkdir(parents=True)
    (partial / layout.ALID_MMAP_KEYS).write_bytes(keys.tobytes())
    (partial / layout.ALID_MMAP_ROWS).write_bytes(rows.tobytes())
    payloads = {name: layout.file_sha256(partial / name) for name in (
        layout.ALID_MMAP_KEYS, layout.ALID_MMAP_ROWS
    )}
    raw = layout.json_bytes(layout.alid_mmap_manifest(count, sources, payloads))
    (partial / layout.ALID_MMAP_MANIFEST).write_bytes(raw)
    pointer = layout.alid_mmap_pointer(raw)
    partial.rename(store / names.mmap / layout.alid_mmap_generation(pointer))
    document = json.loads((store / "zarr.json").read_bytes())
    document["attributes"][names.mmap_attr] = pointer
    (store / "zarr.json").write_bytes(layout.json_bytes(document))
    return store


@pytest.fixture
def companion(tmp_path: Path) -> Path:
    store = with_companion(copy_store(tmp_path / "store"))
    manifest = next((store / layout.ALID_MMAP).glob(f"*/{layout.ALID_MMAP_MANIFEST}"))
    pins = json.loads(manifest.read_bytes())["sources"]
    nested = [name for name in pins if "/" in name]
    assert nested and not any("\\" in name for name in pins), "pins spelt as Linux spells them"
    return store


def asked() -> list[str]:
    v = panel_data().variants()
    return alids(np.arange(0, len(v), 3)) + ["22:1:A:C", "x" * 40]


def test_a_companion_answers_as_the_index_does(companion: Path) -> None:
    whole = ogquery.ld.open(companion)
    assert whole._reader._variant_table._has_alid_mmap, "the companion is published"
    found = whole.has(asked())
    assert found.tolist() == ogquery.ld.open(copy_store(companion.parent / "plain")).has(
        asked()
    ).tolist()
    assert whole._reader._variant_table._alid_mmap is not None, "and it answered"
    assert found.sum() == len(set(passing_rows()) & set(range(0, len(panel_data().variants()), 3)))


def test_a_companion_written_with_slashes_is_read_where_paths_use_backslashes(
    companion: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only `layout`'s own Path: every path it pins a companion's files by derives from it.
    monkeypatch.setattr(layout, "Path", BackslashRelative)
    spelt = BackslashRelative("/a/b/c").relative_to("/a")
    assert str(spelt) == "b\\c", "relative paths as Windows spells them"
    assert not isinstance(Path("/a/b/c"), BackslashRelative), "nothing else sees it"
    store = ogquery.ld.open(companion)
    found = store.has(asked())
    assert store._reader._variant_table._alid_mmap is not None, "the companion answered"
    assert found.any()


def test_a_companion_is_read_where_a_path_s_stat_and_a_handle_s_differ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On Windows with Python 3.14 (CI run 45664832290), a valid companion was refused "changed
    # before mapping": its payloads' identity was recorded from a path's stat and compared with
    # the opened file's fstat, and there the two disagree. Here a path's stat reports another
    # ctime; the reader records and compares descriptors' identities alone (opengwas/ogquery#2).
    # Only `layout`'s own Path, which every path to a companion's payload derives from.
    monkeypatch.setattr(layout, "Path", StatShifted)
    store = ogquery.ld.open(TEST_STORE_K0)
    assert store.has(asked()).any()
    assert store._reader._variant_table._alid_mmap is not None, "the companion answered"
