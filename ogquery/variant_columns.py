"""`variants_table()` as columns: one array per column, not one Python record per row.

A whole-axis variant table is what a digest walk reads first (`ogquery.digests`): the key of
every row, to project the release onto a reference, and every column, as an answer. Built row
by row (`VariantAxis.variants_table`) it is one record and one dict per variant -- on
OGS-00011, 24.4 M of each, about 10 minutes and 20+ GB (opengwas/opengwasdb#599).
`VariantAxis.variant_columns` names the same rows from the same sidecars, a window of rows at a
time, into arrays (`VariantColumns`).

`VariantColumns` is also a read-only `Mapping` of `variant_index` to the row dict
`variants_table()` gives, built on demand, so a caller written against the table reads either
form; the values are the same objects' equals, column by column (`row`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np


def _value(value: Any) -> Any:
    """An array element as the table's row holds it: a numpy scalar as its Python value."""
    return value.item() if isinstance(value, np.generic) else value


class VariantColumns(Mapping[int, dict[str, Any]]):
    """A variant table by column: `index` (each row's `variant_index`, ascending) and, per
    column in the table's own order, one array of its values, row `i` at position `i`.

    A row (`self[variant_index]`) is the dict `variants_table()` holds for it, made on demand.
    """

    def __init__(
        self,
        index: np.ndarray,
        columns: dict[str, np.ndarray],
        *,
        text: Iterable[str] = (),
    ) -> None:
        self.index = np.asarray(index, dtype=np.int64)
        self.columns = dict(columns)
        #: The columns whose every value is a `str`, as their maker knows: a reader takes
        #: them as they are, with no pass over the rows to check or convert them.
        self.text = frozenset(name for name in text if name in self.columns)
        for name, values in self.columns.items():
            if len(values) != len(self.index):
                raise ValueError(
                    f"variant column {name!r} holds {len(values)} rows, not {len(self.index)}"
                )
        if len(self.index) > 1 and not np.all(self.index[1:] > self.index[:-1]):
            raise ValueError("a variant table's index must be ascending and distinct")

    @classmethod
    def of_table(cls, table: Mapping[int, Mapping[str, Any]]) -> VariantColumns:
        """A row table (`variants_table()`) as columns: an adapter that offers no columns.
        Every column any row names, in the order rows name them; a row without one holds
        None there, as `row.get` reads it."""
        if isinstance(table, VariantColumns):
            return table
        keys = sorted(table)
        names: dict[str, None] = {}
        for key in keys:
            names.update(dict.fromkeys(table[key]))
        columns: dict[str, np.ndarray] = {}
        for name in names:
            values = np.empty(len(keys), dtype=object)
            values[:] = [table[key].get(name) for key in keys]
            columns[name] = values
        out = cls(np.asarray(keys, dtype=np.int64), columns)
        out._rows = {key: dict(table[key]) for key in keys}
        return out

    #: The rows of a table this was made from (`of_table`), returned as they were.
    _rows: dict[int, dict[str, Any]] | None = None

    @property
    def names(self) -> tuple[str, ...]:
        """The table's columns, in its order."""
        return tuple(self.columns)

    def position_of(self, variant_index: int) -> int:
        """Where row `variant_index` is in the columns; KeyError for one the table lacks."""
        at = int(np.searchsorted(self.index, int(variant_index)))
        if at >= len(self.index) or int(self.index[at]) != int(variant_index):
            raise KeyError(variant_index)
        return at

    def row(self, at: int) -> dict[str, Any]:
        """The row at position `at`, as `variants_table()` holds it."""
        return {name: _value(values[at]) for name, values in self.columns.items()}

    def __getitem__(self, variant_index: int) -> dict[str, Any]:
        if self._rows is not None:
            return self._rows[variant_index]
        return self.row(self.position_of(variant_index))

    def __iter__(self) -> Iterator[int]:
        indices: list[int] = self.index.tolist()
        return iter(indices)

    def __len__(self) -> int:
        return len(self.index)

    def __contains__(self, variant_index: object) -> bool:
        try:
            self.position_of(int(variant_index))  # type: ignore[call-overload]
        except (KeyError, TypeError, ValueError):
            return False
        return True

    def column(self, name: str) -> np.ndarray:
        """One column's values, in row order; None at every row of a column the table
        lacks (as `row.get` reads it)."""
        values = self.columns.get(name)
        if values is None:
            return np.full(len(self.index), None, dtype=object)
        return values

    def objects(self, name: str) -> np.ndarray:
        """One column as an object array of the values a row holds (a Python `int` for a
        position, not a numpy one)."""
        values = self.column(name)
        if values.dtype == object:
            return values
        out = np.empty(len(values), dtype=object)
        out[:] = values.tolist()
        return out
