"""The tables the store layer hands up: variants, and per-variant partners.

Tables are frozen dataclasses of equal-length one-dimensional numpy arrays, one per
column, so they need no dependency beyond numpy, type-check under mypy --strict, and
convert to a data frame in one call (`pandas.DataFrame(table.columns())`). A string
column is a numpy unicode array (`np.str_`), one string per row.
"""

from __future__ import annotations

from dataclasses import Field, dataclass, fields
from typing import Any, ClassVar, Protocol

import numpy as np
import numpy.typing as npt


class DataclassInstance(Protocol):
    """Any dataclass instance: what `dataclasses.fields` takes. typeshed's own name for it,
    `_typeshed.DataclassInstance`, is stub-only, and ogquery imports nothing outside the
    standard library, numpy, zarr and numcodecs, not even under TYPE_CHECKING."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


def columns_of(table: DataclassInstance) -> dict[str, npt.NDArray[np.generic]]:
    """A table's array columns by name, in declaration order."""
    return {
        f.name: getattr(table, f.name)
        for f in fields(table)
        if isinstance(getattr(table, f.name), np.ndarray)
    }


def check_columns(table: DataclassInstance) -> None:
    """Raise ValueError unless every array column of a table is 1-D and all are one length."""
    shapes = {name: column.shape for name, column in columns_of(table).items()}
    if len(set(shapes.values())) > 1 or any(len(shape) != 1 for shape in shapes.values()):
        raise ValueError(f"{type(table).__name__} columns must be 1-D and equally long: {shapes}")


@dataclass(frozen=True)
class Variants:
    """Rows of the Variant Set (ld-store §2): one per variant, in the order the caller asked."""

    chrom: npt.NDArray[np.str_]
    position: npt.NDArray[np.int64]
    alid: npt.NDArray[np.str_]
    a1: npt.NDArray[np.str_]
    a2: npt.NDArray[np.str_]
    a1_frequency: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        check_columns(self)

    def __len__(self) -> int:
        return len(self.position)

    def columns(self) -> dict[str, npt.NDArray[np.generic]]:
        return columns_of(self)

    @property
    def keys(self) -> npt.NDArray[np.str_]:
        """The key column, `alid`: what a store's index searches, whatever its form."""
        return self.alid


@dataclass(frozen=True)
class CpraVariants:
    """Rows of a CPRA store's Variant Set (ld-store §2, format 0.3.0): one per variant, in the
    order the caller asked. `cpra` is the key, `ref` and `alt` its alleles in full, and
    `alt_frequency` ALT's frequency: r is signed for ALT. A sorted store's rows are `Variants`,
    and a caller holding either tells them apart by type, never by a column that changed meaning.
    """

    chrom: npt.NDArray[np.str_]
    position: npt.NDArray[np.int64]
    cpra: npt.NDArray[np.str_]
    ref: npt.NDArray[np.str_]
    alt: npt.NDArray[np.str_]
    alt_frequency: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        check_columns(self)

    def __len__(self) -> int:
        return len(self.position)

    def columns(self) -> dict[str, npt.NDArray[np.generic]]:
        return columns_of(self)

    @property
    def keys(self) -> npt.NDArray[np.str_]:
        """The key column, `cpra`: what a store's index searches, whatever its form."""
        return self.cpra


#: Either form's rows (`ogquery.ld.format.identity`).
VariantRows = Variants | CpraVariants
