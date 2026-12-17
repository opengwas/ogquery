"""Edits a unit test makes to its own copy of a fixture release: the one owner of each.

Every edit writes a copy (`copy_release`), never the contract bundle or a session-built
release (`conftest.built_0_4`), and writes what a damaged or older release would hold:
an `analyses.tsv` cell changed (`set_analysis`), cut short (`cut_row`) or a column removed
(`drop_column`), `completion_reference_n` recorded for every row (`record_reference_n`), and
a Dense or Hybrid release's per-variant N removed (`drop_n`).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any


def copy_release(release: Path, tmp_path: Path) -> Path:
    """A private copy of `release`, under `tmp_path`, by its own name."""
    return Path(shutil.copytree(release, tmp_path / release.name))


def _rows(release: Path) -> list[list[str]]:
    text = (release / "analyses.tsv").read_text(encoding="utf-8")
    return [line.split("\t") for line in text.split("\n") if line]


def _write(release: Path, rows: list[list[str]]) -> None:
    text = "\n".join("\t".join(cells) for cells in rows) + "\n"
    (release / "analyses.tsv").write_text(text, encoding="utf-8")


def set_analysis(release: Path, analysis_id: str, **values: str) -> None:
    """`analysis_id`'s `analyses.tsv` row with each named column set to its value."""
    rows = _rows(release)
    columns = rows[0]
    for cells in rows[1:]:
        if cells[columns.index("analysis_id")] == analysis_id:
            for column, value in values.items():
                cells[columns.index(column)] = value
    _write(release, rows)


def record_reference_n(release: Path, reference_n: list[str]) -> None:
    """`analyses.tsv` with `completion_reference_n` set, one value per row in row order: the
    column is appended where the table has none, or its values replaced."""
    rows = _rows(release)
    if "completion_reference_n" not in rows[0]:
        rows = [[*rows[0], "completion_reference_n"], *[[*cells, ""] for cells in rows[1:]]]
    at = rows[0].index("completion_reference_n")
    for cells, n in zip(rows[1:], reference_n, strict=True):
        cells[at] = n
    _write(release, rows)


def cut_row(release: Path, analysis_id: str, before: str) -> None:
    """`analysis_id`'s row cut short before column `before`: a row with fewer cells than
    the header, which `csv.DictReader` reads as no value (None) for each missing one."""
    rows = _rows(release)
    at, ids = rows[0].index(before), rows[0].index("analysis_id")
    for i, cells in enumerate(rows[1:], start=1):
        if cells[ids] == analysis_id:
            rows[i] = cells[:at]
    _write(release, rows)


def drop_column(release: Path, column: str, *, scopes: str | None = None) -> None:
    """`analyses.tsv` without `column` (and, with `scopes`, every `sample_size_scope` set to
    it): as a release written before the column was, or stripped of it."""
    rows = _rows(release)
    drop, scope = rows[0].index(column), rows[0].index("sample_size_scope")
    for i, cells in enumerate(rows):
        if i and scopes is not None:
            cells[scope] = scopes
        del cells[drop]
    _write(release, rows)


def manifest_encoding(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    """The manifest at `path` with its `encoding` block put through `edit`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data["encoding"])
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def drop_n(release: Path) -> None:
    """A Dense or Hybrid release with its per-variant N removed, declared and stored."""
    if (release / "dense").is_dir():
        manifest_encoding(release / "manifest.json", lambda e: e.pop("n"))
        manifest_encoding(release / "dense" / "manifest.json", lambda e: e.pop("n_grid"))
        for array in ("dense/data.zarr/n", "data.zarr/ragged/n", "data.zarr/ragged/by_variant/n"):
            shutil.rmtree(release / array)
    else:
        manifest_encoding(release / "manifest.json", lambda e: e.pop("n_grid"))
        shutil.rmtree(release / "data.zarr" / "n")
