"""A Hybrid Dense Component's Variant Axis: the shared axis seen through `dense_to_shared`.

From format 0.3.0 a Hybrid's nested Dense Component carries no variant identity of
its own (#472, ADR 0102 §4). Its rows are still panel-local, 0..n_panel-1, the rows
of its grid, and `dense_to_shared.npy` names the shared row of each. `PanelVariantAxis`
answers every question a `VariantAxis` answers, in panel rows, by asking the shared
axis and translating:

- **panel row to shared row** is an index into the map;
- **shared row to panel row** is `hybrid.panel_rows`, the one search of the map, which
  the Hybrid query facade asks too. A shared row off the panel is no panel row, and is
  left out of every answer, as the Dense Component's own axis never held it.

So an identifier is resolved once, against the shared sidecars: there is no second
ALID, position or rsID index to disagree with the first (#481). A record's
`variant_index` is its panel row; every other column is the shared row's.

It answers what a `VariantAxis` answers, with the same names, and is not one: it
inherits nothing, so a method `VariantAxis` gains is not silently half-present here, and
a reader typed `AnyVariantAxis` is checked against both. Its `alid_index` is the shared
ALID index seen the same way (`PanelAlidIndex`), for the readers that search ALIDs
without the axis. The component has no other index of its own, so asking it for one
(`rsid_index`, `position_sidecar`, `source_alid_sidecar`), for an index's `problems`, or
for a read of a table it does not carry (`tabix_range`, `written_table_records`) raises
`DenseComponentSharesAxis` rather than answer from the shared axis's rows.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np

from ogquery.alid import ParsedAlid
from ogquery.alid_index import ABSENT, AlidIndex
from ogquery.cpra_query import ParsedCpra, RsidAlias
from ogquery.format import CpraNormalForm
from ogquery.guard import PANEL, IndexSpace, SpaceBound, require_space
from ogquery.hybrid import DenseComponentSharesAxis, panel_rows
from ogquery.npy_sidecar import release_maps
from ogquery.variant_axis import (
    AnyVariantRecord,
    IdentifierResolution,
    VariantAxis,
    absent_reasons_at_positions,
    resolve_cpra_identifiers,
)


class PanelAlidIndex(SpaceBound):
    """The shared ALID index of a 0.3.0 Hybrid, in its Dense Component's panel rows: an
    `AlidIndex` whose rows are the panel's. An ALID of a shared row off the panel is
    `ABSENT` here, as the component holds no such row."""

    FILENAMES: ClassVar[tuple[str, ...]] = ()

    def __init__(self, shared: AlidIndex, dense_to_shared: np.ndarray, n_shared: int) -> None:
        self._shared = shared
        self._dense_to_shared = dense_to_shared
        self._n_shared = n_shared

    def search(self, alids: Sequence[str]) -> np.ndarray:
        rows = np.asarray(self._shared.search(alids), dtype=np.int64)
        held = rows >= 0
        on_panel, panel = panel_rows(self._dense_to_shared, rows[held])
        rows[np.flatnonzero(held)] = np.where(on_panel, panel, ABSENT)
        return rows

    def alids(self, rows: np.ndarray, *, expect_space: IndexSpace | None = None) -> np.ndarray:
        self._require_bound(expect_space, "a panel row")
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        inside = (rows >= 0) & (rows < self._dense_to_shared.size)
        out = np.full(rows.shape, None, dtype=object)
        if inside.any():
            shared = self._dense_to_shared[rows[inside]].astype(np.int64)
            out[inside] = self._shared.alids(shared, expect_space=self._shared.index_space)
        return out

    def unindexed_rows(self, n_rows: int) -> np.ndarray:
        shared = self._shared.unindexed_rows(self._n_shared)
        on_panel, panel = panel_rows(self._dense_to_shared, shared)
        unindexed: np.ndarray = panel[on_panel]
        return unindexed

    def problems(self, table_rows: int, expected_indexed: int) -> Iterator[str]:
        raise DenseComponentSharesAxis(
            "a Hybrid's Dense Component carries no ALID index of its own from format 0.3.0 "
            "(#472): the shared one is judged at the release's root"
        )


class PanelVariantAxis:
    """The shared `VariantAxis` of a 0.3.0 Hybrid, in its Dense Component's panel rows."""

    def __init__(
        self, shared: VariantAxis, dense_to_shared: np.ndarray
    ) -> None:
        #: The shared axis's release, and the numbering of the Dense Component's panel rows:
        #: not the shared axis's (`ogquery.guard`), which numbers every variant.
        self.index_space = IndexSpace(shared.identity, PANEL)
        self._shared = shared
        self._dense_to_shared = np.asarray(dense_to_shared)
        self.store_path = shared.store_path

    # ── the translation ──────────────────────────────────────────────────────
    @property
    def shared(self) -> VariantAxis:
        """The shared axis this one reads."""
        return self._shared

    @property
    def dense_to_shared(self) -> np.ndarray:
        """Each panel row's shared row (`dense_to_shared.npy`)."""
        return self._dense_to_shared

    def _to_shared(self, panel: np.ndarray) -> np.ndarray:
        """The shared row of each panel row; -1 for one outside the panel."""
        rows = np.asarray(panel, dtype=np.int64).reshape(-1)
        inside = (rows >= 0) & (rows < self.n_variants)
        out = np.full(rows.shape, -1, dtype=np.int64)
        out[inside] = self._dense_to_shared[rows[inside]]
        return out

    def _to_panel(self, shared: np.ndarray) -> np.ndarray:
        """The panel row of each shared row, in order, the shared rows off the panel left out."""
        shared = np.asarray(shared, dtype=np.int64).reshape(-1)
        on_panel, rows = panel_rows(self._dense_to_shared, shared)
        panel: np.ndarray = rows[on_panel].astype("int32")
        return panel

    def _record(self, record: AnyVariantRecord | None) -> AnyVariantRecord | None:
        """A shared record renumbered to its panel row; None for one off the panel."""
        if record is None:
            return None
        rows = self._to_panel(np.array([record.variant_index]))
        return replace(record, variant_index=int(rows[0])) if len(rows) else None

    # ── what a VariantAxis answers ───────────────────────────────────────────
    @property
    def n_variants(self) -> int:
        """The panel's rows: one per entry of `dense_to_shared.npy`."""
        return int(self._dense_to_shared.size)

    @property
    def reads_table(self) -> bool:
        """Never: a 0.3.0 axis reads its sidecars (#469)."""
        return False

    def _refused(self, what: str) -> DenseComponentSharesAxis:
        return DenseComponentSharesAxis(
            f"a Hybrid's Dense Component carries no {what} of its own from format 0.3.0 "
            f"(#472): its rows are named by the shared axis at {self._shared.store_path}"
        )

    @property
    def alid_index(self) -> PanelAlidIndex:
        """The shared ALID index in panel rows (`PanelAlidIndex`)."""
        return PanelAlidIndex(
            self._shared.alid_index, self._dense_to_shared, self._shared.n_variants
        ).bind(self.index_space)

    @property
    def rsid_index(self) -> Any:
        raise self._refused("rsID index")

    @property
    def position_sidecar(self) -> Any:
        raise self._refused("position sidecar")

    @property
    def source_alid_sidecar(self) -> Any:
        """Refused: the component's rows give their shared rows' `source_alid`
        (`source_alids_by_indices`, #470), and the sidecar is the shared axis's."""
        raise self._refused("source_alid sidecar")

    def tabix_range(self, chromosome: str, start: int, end: int) -> list[AnyVariantRecord]:
        raise self._refused("Variant Table or tabix index")

    def written_table_records(self) -> Iterator[AnyVariantRecord]:
        raise self._refused("Variant Table")

    def close(self) -> None:
        """Close the shared axis and release `dense_to_shared.npy`'s map
        (`npy_sidecar.release_maps`)."""
        self._shared.close()
        release_maps(self)

    def index_of(self, identifier: str) -> int | None:
        """The lowest panel row `identifier` names, or None (a merged rsid is translated without
        being reported: `indices_by_identifiers`)."""
        rows = self.indices_by_identifiers([identifier])
        return int(rows.min()) if len(rows) else None

    def indices_by_identifiers(self, identifiers: Sequence[str]) -> np.ndarray:
        """The panel rows the identifiers name, in the shared axis's order
        (`VariantAxis.indices_by_identifiers`), those off the panel left out. A merged rsid is
        translated without being reported; `resolve_identifiers` reports it."""
        return self._to_panel(self._shared.indices_by_identifiers(identifiers))

    def _rsids_on_panel(
        self, names: list[str]
    ) -> tuple[list[int], list[RsidAlias], list[str]]:
        """The shared axis's rsid rows (`VariantAxis._rsid_resolution`) in panel rows, those off
        the panel left out; the translations are the shared axis's, whether or not their rows
        are on the panel, and an rsid is absent only if the shared axis lacks it: one it holds
        off the panel is no miss."""
        rows, aliases, absent = self._shared._rsid_resolution(names)
        return self._to_panel(np.array(rows, dtype=np.int64)).tolist(), aliases, absent

    def _absent_from_release(self, asked: list[ParsedCpra]) -> list[str | None]:
        """Why each CPRA that names no panel row, nor its swap, is absent: None where the
        shared axis holds either off the panel, which is answered at the root and so no miss,
        as an rsid held off the panel is not (`_rsids_on_panel`); else the release's reason
        (`absent_reasons_at_positions`), its position judged by the shared axis."""
        rows = self._shared.alid_index.search(
            [spelling for parsed in asked for spelling in (parsed.cpra, parsed.swapped())]
        )
        found = rows.reshape(len(asked), 2) >= 0
        held: list[bool] = (found[:, 0] | found[:, 1]).tolist()
        lacked = [parsed for parsed, h in zip(asked, held, strict=True) if not h]
        reasons = iter(absent_reasons_at_positions(self._shared.sites_held, lacked))
        return [None if h else next(reasons) for h in held]

    def resolve_identifiers(self, identifiers: Sequence[str]) -> IdentifierResolution:
        """`VariantAxis.resolve_identifiers` in panel rows: the shared axis resolves, the
        rows off the panel are left out, and the misses are the shared axis's."""
        if self._shared.keys_are_cpra:
            # Asked of the panel's own CPRA index, so a hit's or a miss's row is a panel row
            # and a variant off the panel is absent here, as the component holds no such row.
            return resolve_cpra_identifiers(
                self.alid_index,
                identifiers,
                release_id=self.index_space.identity.release_id,
                form=self.cpra_normal_form,
                space=self.index_space,
                rsids=self._rsids_on_panel,
                absent_reasons=self._absent_from_release,
            )
        found = self._shared.resolve_identifiers(identifiers)
        return IdentifierResolution(self._to_panel(found.indices), found.misses, found.aliases)

    @property
    def keys_are_cpra(self) -> bool:
        return self._shared.keys_are_cpra

    @property
    def cpra_normal_form(self) -> CpraNormalForm:
        return self._shared.cpra_normal_form

    @property
    def identity_columns(self) -> tuple[str, ...]:
        return self._shared.identity_columns

    @property
    def source_column(self) -> str:
        return self._shared.source_column

    def indices_by_alias(self, alias: str) -> np.ndarray:
        """The panel rows the rsid `alias` names (a merged rsid is translated without being
        reported: `VariantAxis.indices_by_alias`)."""
        return self._to_panel(self._shared.indices_by_alias(alias))

    def range_indices(self, chromosome: str, start: int, end: int) -> np.ndarray:
        return self._to_panel(self._shared.range_indices(chromosome, start, end))

    def identity_by_indices(
        self, variant_index: np.ndarray,
        *,
        expect_space: IndexSpace,
    ) -> dict[str, np.ndarray]:
        require_space(self.index_space, expect_space, "a variant index")
        shared = self._to_shared(variant_index)
        if (shared < 0).any():
            outside = int(np.asarray(variant_index).reshape(-1)[shared < 0][0])
            raise ValueError(f"no variant row at index {outside}")
        return self._shared.identity_by_indices(shared, expect_space=self._shared.index_space)

    def loci_by_indices(
        self, variant_index: np.ndarray, *, expect_space: IndexSpace
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each panel row's chromosome and position (`VariantAxis.loci_by_indices`)."""
        require_space(self.index_space, expect_space, "a variant index")
        shared = self._to_shared(variant_index)
        if (shared < 0).any():
            outside = int(np.asarray(variant_index).reshape(-1)[shared < 0][0])
            raise ValueError(f"no variant row at index {outside}")
        return self._shared.loci_by_indices(shared, expect_space=self._shared.index_space)

    def rsids_by_indices(
        self, variant_index: np.ndarray, *, expect_space: IndexSpace
    ) -> np.ndarray:
        """Each panel row's rsID; None for one that names none or lies outside the panel."""
        require_space(self.index_space, expect_space, "a variant index")
        shared = self._to_shared(variant_index)
        out = np.full(shared.size, None, dtype=object)
        inside = shared >= 0
        if inside.any():
            out[inside] = self._shared.rsids_by_indices(
                shared[inside], expect_space=self._shared.index_space
            )
        return out

    def source_alids_by_indices(
        self,
        variant_index: np.ndarray,
        *,
        expect_space: IndexSpace,
    ) -> np.ndarray:
        """Each panel row's `source_alid`, the shared row's (#470); None for one that has
        none or lies outside the panel."""
        require_space(self.index_space, expect_space, "a variant index")
        shared = self._to_shared(variant_index)
        out = np.full(shared.size, None, dtype=object)
        inside = shared >= 0
        if inside.any():
            out[inside] = self._shared.source_alids_by_indices(
                shared[inside], expect_space=self._shared.index_space
            )
        return out

    def variants_table(self) -> dict[int, dict[str, Any]]:
        """Every panel row's `variants_table()` row: `rows_by_indices` of every row."""
        return self.rows_by_indices(
            np.arange(self.n_variants, dtype=np.int64), expect_space=self.index_space
        )

    def rows_by_indices(
        self,
        rows: np.ndarray,
        *,
        expect_space: IndexSpace,
    ) -> dict[int, dict[str, Any]]:
        """The `variants_table()` rows of panel rows `rows`, keyed by panel row, ascending:
        each its shared row's (`VariantAxis.rows_by_indices`), `source_alid` included. A
        row outside the panel is refused."""
        require_space(self.index_space, expect_space, "a variant index")
        panel = np.unique(np.asarray(rows, dtype=np.int64))
        shared = self._to_shared(panel)
        if (shared < 0).any():
            raise ValueError(f"no variant row at index {int(panel[shared < 0][0])}")
        found = self._shared.rows_by_indices(shared, expect_space=self._shared.index_space)
        return {
            int(row): found[int(shared_row)]
            for row, shared_row in zip(panel.tolist(), shared.tolist(), strict=True)
        }

    # ── the record reads: the shared axis's rows, its `source_alid` included (#470) ──
    def by_index(self, variant_index: int, *, expect_space: IndexSpace) -> AnyVariantRecord | None:
        require_space(self.index_space, expect_space, "a variant index")
        [shared] = self._to_shared(np.array([variant_index])).tolist()
        if shared < 0:
            return None
        return self._record(
            self._shared.by_index(int(shared), expect_space=self._shared.index_space)
        )

    def by_indices(
        self,
        indices: Iterable[int],
        *,
        expect_space: IndexSpace,
    ) -> dict[int, AnyVariantRecord]:
        require_space(self.index_space, expect_space, "a variant index")
        panel = np.array(sorted({int(i) for i in indices}), dtype=np.int64)
        shared = self._to_shared(panel)
        found = self._shared.by_indices(
            shared[shared >= 0].tolist(), expect_space=self._shared.index_space
        )
        out: dict[int, AnyVariantRecord] = {}
        for row, shared_row in zip(panel.tolist(), shared.tolist(), strict=True):
            record = found.get(int(shared_row)) if shared_row >= 0 else None
            if record is not None:
                out[row] = replace(record, variant_index=row)
        return out

    def by_identifier(self, identifier: str) -> AnyVariantRecord | None:
        """The panel row `identifier` names (`index_of`: a merged rsid is translated without
        being reported)."""
        index = self.index_of(identifier)
        return None if index is None else self.by_index(index, expect_space=self.index_space)

    def by_alid(self, parsed: ParsedAlid) -> AnyVariantRecord | None:
        return self._record(self._shared.by_alid(parsed))

    def records(self) -> Iterator[AnyVariantRecord]:
        """Every panel row, streamed in panel order, from one pass of the shared table."""
        wanted = iter(enumerate(self._dense_to_shared.tolist()))
        nxt = next(wanted, None)
        for record in self._shared.records():
            if nxt is None:
                return
            row, shared_row = nxt
            if record.variant_index == shared_row:
                yield replace(record, variant_index=row)
                nxt = next(wanted, None)
        if nxt is not None:
            raise ValueError(
                f"dense_to_shared maps panel row {nxt[0]} to shared row {nxt[1]}, which the "
                "shared Variant Table does not hold in order"
            )

    def all(self) -> list[AnyVariantRecord]:
        return list(self.records())

    def range(self, chromosome: str, start: int, end: int) -> list[AnyVariantRecord]:
        return [
            record
            for record in map(self._record, self._shared.range(chromosome, start, end))
            if record is not None
        ]

    def indices_by_source_alid(self, wanted: Iterable[str]) -> dict[str, int] | None:
        found = self._shared.indices_by_source_alid(wanted)
        if found is None:
            return None
        names = list(found)
        rows = np.array([found[name] for name in names], dtype=np.int64)
        on_panel, panel = panel_rows(self._dense_to_shared, rows)
        return {
            name: int(row)
            for name, hit, row in zip(names, on_panel.tolist(), panel.tolist(), strict=True)
            if hit
        }


#: A release's Variant Axis as `StoreRelease.variant_axis()` gives it: its own, or, for a
#: 0.3.0 Hybrid's Dense Component, the shared one in its panel rows.
AnyVariantAxis = VariantAxis | PanelVariantAxis
