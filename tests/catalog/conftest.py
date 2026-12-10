"""The catalogue tests' settings: this directory and the contract bundle's on `sys.path`, the
test catalogue placed once a session under a root with and without the registry's tables
(`catalog_fixture`), and no release open between tests (as `tests/unit/conftest.py`)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

for _directory in (".", "../contract"):
    _path = str((Path(__file__).resolve().parent / _directory).resolve())
    if _path not in sys.path:
        sys.path.append(_path)

import catalog_fixture  # noqa: E402 -- found through the path set above

from ogquery.format import _forget_opened_forms  # noqa: E402


@pytest.fixture(autouse=True)
def _no_release_open() -> Iterator[None]:
    _forget_opened_forms()
    yield
    _forget_opened_forms()


@pytest.fixture(autouse=True)
def _no_root_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test names its root, or sets `OGQUERY_ROOT` itself: the host's never leaks in."""
    monkeypatch.delenv("OGQUERY_ROOT", raising=False)


@pytest.fixture(scope="session")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An Artifact Root whose catalogue holds the registry's tables."""
    return catalog_fixture.build(tmp_path_factory.mktemp("root"), registry=True)


@pytest.fixture(scope="session")
def bare_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A root whose catalogue holds no registry table or column (ADR 0005, decision 10)."""
    return catalog_fixture.build(tmp_path_factory.mktemp("bare-root"), registry=False)
