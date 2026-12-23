"""`VariantKeys`: a Reference's ALID -> `variant_index` map, compact (opengwasdb#599).

OGS-00011's reference holds 47 M variants: as a dict of str, 10 GB. `VariantKeys` holds the
keys' UTF-8 and the indices in arrays, and answers as the dict built from the same pairs
would: its order, its last value for a repeated key, and its absences.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from contract_reader import BUNDLES, open_query

from ogquery import digests
from ogquery.variant_keys import VariantKeys

KEYS = ["1:10:A:C", "1:12:G:T", "X:5:A:AT", "1:10:A:C", "2:7:C:G", "6:1:ä:ö", "", "1:12:G:TT"]
VALUES = [0, 1, 2, 3, 4, 5, 6, 7]


def _dict() -> dict[str, int]:
    return dict(zip(KEYS, VALUES, strict=True))


def test_the_keys_answer_as_the_dict_of_the_same_pairs() -> None:
    keys = VariantKeys(np.array(KEYS, dtype=object), np.array(VALUES))
    want = _dict()
    assert list(keys.items()) == list(want.items())
    assert len(keys) == len(want) and list(keys) == list(want)
    assert keys.as_dict() == want and list(keys.as_dict()) == list(want)
    for key in [*KEYS, "1:11:A:C", "1:10:A:", "1:10:A:CC", "ä"]:
        assert keys.get(key, -1) == want.get(key, -1), key
        assert (key in keys) == (key in want)
    with pytest.raises(KeyError):
        keys["1:11:A:C"]
    asked = np.array([*KEYS, "1:11:A:C", "1:12:G:", "x" * 40], dtype=object)
    assert keys.lookup(asked).tolist() == [want.get(k, -1) for k in asked]


@pytest.mark.parametrize("seed", range(3))
def test_many_keys_answer_as_their_dict(seed: int) -> None:
    rng = np.random.default_rng(seed)
    keys = [f"{c}:{p}:{a}:{b}" for c, p, a, b in zip(
        rng.integers(1, 23, 5000), rng.integers(1, 400, 5000),
        rng.choice(["A", "C", "GT"], 5000), rng.choice(["T", "AAC", "G"], 5000), strict=True,
    )]  # fmt: skip
    values = rng.permutation(5000)
    want = dict(zip(keys, values.tolist(), strict=True))
    got = VariantKeys(np.array(keys, dtype=object), values)
    assert list(got.items()) == list(want.items())
    asked = np.array(keys[::7] + [k + "A" for k in keys[:300]], dtype=object)
    assert got.lookup(asked).tolist() == [want.get(k, -1) for k in asked]


def test_keys_pickled_to_another_hash_seed_still_answer(tmp_path: Path) -> None:
    """The index is by `hash`, which each process salts: a copy read in another process
    rebuilds it, rather than miss every key."""
    keys = VariantKeys(np.array(KEYS, dtype=object), np.array(VALUES))
    keys.get("1:10:A:C")
    (tmp_path / "keys.pkl").write_bytes(pickle.dumps(keys))
    probe = (
        "import pickle, sys, json; k = pickle.load(open(sys.argv[1], 'rb')); "
        "print(json.dumps([k.get(x, -1) for x in json.loads(sys.argv[2])]))"
    )
    env = {**os.environ, "PYTHONHASHSEED": "4242"}
    out = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path / "keys.pkl"), json.dumps(KEYS)],
        env=env, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert json.loads(out.stdout) == [_dict()[k] for k in KEYS]


def test_a_reference_s_json_is_the_dict_s() -> None:
    """`reference_of` reads its variants into `VariantKeys`; its JSON is what the dict's was,
    key order included, and reads back equal."""
    release = BUNDLES["0.4.0"] / "releases" / "hybrid_completed"
    with open_query(release) as q:
        reference = digests.reference_of(q)
        rows = digests.reference_of(q, q.variants_table())
    assert isinstance(reference.variants, VariantKeys)
    assert json.dumps(reference.to_json()) == json.dumps(rows.to_json())
    again = digests.Reference.from_json(json.loads(json.dumps(reference.to_json())))
    assert isinstance(again.variants, VariantKeys)
    assert json.dumps(again.to_json()) == json.dumps(reference.to_json())
    assert again == reference


def test_keys_sharing_a_hash_are_told_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys whose hashes collide -- here every key of one byte length -- are compared byte
    for byte: each finds its own value, and an absent key of the same hash finds none."""
    import ogquery.variant_keys as module

    monkeypatch.setattr(module, "_hashes", lambda data, offsets: np.diff(offsets) % 3)
    keys = VariantKeys(np.array(KEYS, dtype=object), np.array(VALUES))
    want = _dict()
    assert list(keys.items()) == list(want.items())
    asked = np.array([*KEYS, "1:10:A:G", "9:99:A:C", "x"], dtype=object)
    assert keys.lookup(asked).tolist() == [want.get(k, -1) for k in asked]


def test_keys_are_hashed_and_encoded_in_bounded_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Built from a 47 M-key column, the map makes no Python call per key -- no `hash`, no
    `len` -- and no list of every key: the keys are encoded a window at a time, and hashed
    from their bytes with numpy. Lookups are hashed the same way."""
    import builtins

    import ogquery.variant_keys as module

    def per_key(*_: object) -> int:
        raise AssertionError("a Python call per key")

    monkeypatch.setattr(module, "hash", per_key, raising=False)
    monkeypatch.setattr(
        module, "len", lambda x: per_key() if isinstance(x, str) else builtins.len(x), raising=False
    )
    monkeypatch.setattr(module, "_WINDOW", 3)
    encoded: list[int] = []
    real = module._utf8

    def spy(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        encoded.append(builtins.len(keys))
        return real(keys)

    monkeypatch.setattr(module, "_utf8", spy)
    keys = VariantKeys(np.array(KEYS, dtype=object), np.array(VALUES))
    assert encoded and max(encoded) <= 3
    want = _dict()
    assert list(keys.items()) == list(want.items())
    asked = np.array([*KEYS, "1:10:A:G", "x"], dtype=object)
    assert keys.lookup(asked).tolist() == [want.get(k, -1) for k in asked]


def test_packed_keys_are_looked_up_as_their_text_is() -> None:
    """Keys asked as a sidecar packs them -- UTF-8 end to end, with offsets -- answer as the
    same keys asked as text: held, repeated, absent, empty and non-ASCII alike."""
    keys = VariantKeys(KEYS, VALUES)
    asked = ["6:1:ä:ö", "absent", "1:10:A:C", "", "1:12:G:TT", "1:12:G:T", "9:9:ö:ä"]
    encoded = [key.encode("utf-8") for key in asked]
    offsets = np.zeros(len(asked) + 1, dtype=np.int64)
    np.cumsum([len(key) for key in encoded], out=offsets[1:])
    data = np.frombuffer(b"".join(encoded), dtype=np.uint8)
    assert keys.lookup_packed(data, offsets).tolist() == keys.lookup(asked).tolist()
