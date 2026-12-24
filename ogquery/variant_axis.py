"""The Store Variant Axis: a Store Release's variants, by index, identifier and position.

A Store's variants are its Store Variant Table, one row per Store-local Variant
Index, and the mmap'd search indexes beside it: the ALID index
(`ogquery.alid_index`: format 0.3.0's sidecar or the 0.2 series'
fixed-width pair), the sorted rsID index (`ogquery.rsid_index`, #109,
#127) and, from format 0.3.0, the position sidecar
(`ogquery.position_sidecar`), which answers a range. `VariantAxis`
answers every variant question a query asks from them.

**From format 0.3.0 the Store Reader never reads the Variant Table** (#469, ADR 0105
§7). A row's chromosome, position and alleles are its ALID's, which the ALID sidecar
names; its rsID is the rsID index's, inverted; its `source_alid` is the `source_alid`
sidecar's (`ogquery.source_alid_sidecar`, #470); the variant count is
the ALID sidecar's. `variants_table()`, the record methods and `identity_by_indices`,
`rsids_by_indices` and `source_alids_by_indices` answer from those, and
`variant_offsets.npy` is not written. The table and its `.tbi` still ship, a convenience
for tabix, bedtools and R that the validator checks against the sidecars (spec §1.1),
and `written_table_records` and `tabix_range`, which the validator alone asks, read it. A
0.3.0 release has no `variant_aliases` either (ADR 0102, #471): an rsID its rsID index
lacks is a miss there.

In format 0.2.x the table itself is read: a BGZF file whose rows `variant_offsets.npy`
locates and whose tabix index answers a 0.2 release's ranges. A Store built before the
rsID index resolves rsIDs through `index.sqlite`'s `variant_aliases` table. Neither
belongs in the Store Reader, which may import neither pysam nor sqlite3 (#464): the
axis asks a `LegacyVariantTable` for those reads, and opengwasdb supplies one
(`opengwasdb.variants.legacy_table.TabixVariantTable`). It opens its files on first use
(#465). On the 0.2 series the record-returning methods (`by_index`, `by_indices`,
`all`, `records`, `range`, `by_identifier`) read the table, which alone holds a row's
`source_alid` there. #476 deletes the legacy seam.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ogquery.alid import ParsedAlid, parse_canonical_alid
from ogquery.alid_index import ABSENT, UNINDEXED, AlidIndex, open_alid_index
from ogquery.alid_sidecar import AlidSidecar
from ogquery.cpra_query import (
    CPRA_ABSENT,
    INDEL_ABSENT,
    POSITION_ABSENT,
    RSID_ABSENT,
    SWAPPED_ALLELES,
    ParsedCpra,
    RsidAlias,
    VariantMiss,
    is_rsid,
    parse_cpra,
    rsid_number,
)
from ogquery.cpra_sidecar import SourceCpraSidecar
from ogquery.format import (
    CpraNormalForm,
    MalformedDbsnpProvenance,
    carries_cpra,
    carries_position_sidecar,
    carries_source_alid_sidecar,
    carries_variant_aliases,
    carries_variant_offsets,
    cpra_normal_form,
    dbsnp_counts,
    dense_component_shares_axis,
)
from ogquery.guard import IndexSpace, ReleaseIdentity, require_space
from ogquery.hybrid import DenseComponentSharesAxis, shared_axis_root
from ogquery.identity import normalise_chromosome
from ogquery.manifest import ReleaseScope, StoreManifest, release_spaces
from ogquery.npy_sidecar import WINDOW_ROWS, load_release_array, release_maps
from ogquery.position_sidecar import MissingPositionSidecar, PositionSidecar
from ogquery.rsid_index import (
    VARIANT_RSID_BYTES_FILENAME,
    VARIANT_RSID_ROWS_FILENAME,
    MalformedRsidIndex,
    MissingRsidIndex,
    RsidIndex,
)
from ogquery.rsid_integer_index import (
    RsidAliasIndex,
    RsidIntegerIndex,
    _map_rsid_indexes,
    require_rsid_support_consistent,
)
from ogquery.source_alid_sidecar import (
    MissingSourceAlidSidecar,
    SourceAlidSidecar,
)
from ogquery.variant_columns import VariantColumns

VARIANT_TABLE_FILENAME = "variants.tsv.gz"
VARIANT_TABIX_FILENAME = "variants.tsv.gz.tbi"
VARIANT_OFFSETS_FILENAME = "variant_offsets.npy"
VARIANT_ALID_BYTES_FILENAME = "variant_alid_bytes.npy"
VARIANT_ALID_ROWS_FILENAME = "variant_alid_rows.npy"

class LegacyVariantTable(Protocol):
    """The 0.2.x Store Variant Table and `variant_aliases` reads, which need pysam and SQLite.

    What a `VariantAxis` asks of a Store's BGZF/tabix Variant Table and of its
    `index.sqlite`, and the only reads of either on the query path. opengwasdb
    implements it (`opengwasdb.variants.axis.LegacyVariantTable`); the Store
    Reader never imports that, and a format without these files needs none.
    Lines are the table's rows as text, header lines excluded, newline kept.
    """

    def fetch(self, chromosome: str, start: int, end: int) -> Iterable[str]:
        """The rows in the half-open, 0-based region; none for a chromosome the table lacks."""
        ...

    def line_at(self, offset: int) -> str:
        """The one row at a BGZF virtual offset from `variant_offsets.npy`."""
        ...

    def rows(self) -> Iterator[str]:
        """Every row, in `variant_index` order."""
        ...

    def alias_index(self, alias: str) -> int | None:
        """The lowest Variant Index `index.sqlite`'s `variant_aliases` gives `alias`, if any."""
        ...

    def close(self) -> None: ...


class VariantTableUnread(RuntimeError):
    """A read of the Variant Table of a release opened without a Variant Table reader."""


class NoVariantTable:
    """The `LegacyVariantTable` of a format 0.3.0 release opened without one.

    No 0.3.0 query reads `variants.tsv.gz`: the ALID, position, rsID and `source_alid`
    sidecars answer every read (ADR 0105 §7, §8). A release opened with no `legacy`
    opener gets this table, whose every read raises `VariantTableUnread` naming the
    read, so a read that did reach the table fails loudly rather than needing pysam.
    """

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path

    def _refused(self, read: str) -> VariantTableUnread:
        return VariantTableUnread(
            f"{self.store_path}: {read} reads the Store Variant Table, and this release "
            "was opened without a reader for it (open_release(..., legacy=...)); no 0.3.0 "
            "query reads it"
        )

    def fetch(self, chromosome: str, start: int, end: int) -> Iterable[str]:
        raise self._refused("fetch")

    def line_at(self, offset: int) -> str:
        raise self._refused("line_at")

    def rows(self) -> Iterator[str]:
        raise self._refused("rows")

    def alias_index(self, alias: str) -> int | None:
        raise self._refused("alias_index")

    def close(self) -> None:
        """Nothing was opened."""


class LegacyTableOpener(Protocol):
    """Opens a Store's `LegacyVariantTable`; `aliases` asks for its `variant_aliases` too."""

    def __call__(self, store_path: Path, *, aliases: bool) -> LegacyVariantTable: ...


# `by_indices()` switchover point between random-access and full-scan
# resolution -- see that method's docstring for the measured costs behind it.
_BULK_SCAN_FRACTION = 0.01

#: A `VariantRecord`'s fields, in order.
RECORD_FIELDS = (
    "variant_index",
    "alid",
    "chromosome",
    "position",
    "effect_allele",
    "other_allele",
    "rsid",
    "source_alid",
)


#: A 0.4.0 `CpraVariantRecord`'s fields, in order: the Variant Table's (spec §4.0), where
#: `ref`, `alt`, `cpra` and `source_cpra` stand where 0.3's `effect_allele`, `other_allele`,
#: `alid` and `source_alid` stood, and the table's `variant_index` and `cpra` columns are
#: placed as the table places them (a `variants_table()` row is every field but the first).
CPRA_RECORD_FIELDS = (
    "variant_index",
    "chromosome",
    "position",
    "ref",
    "alt",
    "cpra",
    "rsid",
    "source_cpra",
)


@dataclass(frozen=True)
class CpraVariantRecord(Mapping[str, Any]):
    """One 0.4.0 variant, named by its CPRA, REF and ALT (spec §4.0): no `effect_allele`, as
    the effect allele of every statistic is ALT."""

    variant_index: int
    chromosome: str
    position: int
    ref: str
    alt: str
    #: ``chromosome:position:ref:alt``, the row's key.
    cpra: str
    #: None where the row has no rsID.
    rsid: str | None
    #: The source's own locus, `chrom:pos:R:A` (spec §4.0); None for a row no source observed.
    source_cpra: str | None = None

    def __getitem__(self, key: str) -> Any:
        if key not in CPRA_RECORD_FIELDS:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(CPRA_RECORD_FIELDS)

    def __len__(self) -> int:
        return len(CPRA_RECORD_FIELDS)


@dataclass(frozen=True)
class VariantRecord(Mapping[str, Any]):
    """One Store Variant Table row."""

    variant_index: int
    #: The row's canonical identity, ``chromosome:position:effect_allele:other_allele``.
    alid: str
    chromosome: str
    position: int
    effect_allele: str
    other_allele: str
    #: None where the table's cell is blank (``.``).
    rsid: str | None
    # Canonical ALID of the source association on the *build* (pre-liftover)
    # assembly that occupies this row — the store's provenance link back to the
    # original dataset. A build writes an unlifted row's as its own ALID. None where
    # several source variants collided onto one lifted ALID (ambiguous), for a row
    # Reference Completion added from the panel, and on a table that predates it.
    # From 0.3.0 the `source_alid` sidecar names it (#470).
    source_alid: str | None = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(RECORD_FIELDS)

    def __len__(self) -> int:
        return len(RECORD_FIELDS)


#: A Variant Axis's record: 0.3 and earlier name a variant by ALID, 0.4.0 by CPRA.
AnyVariantRecord = VariantRecord | CpraVariantRecord


@dataclass(frozen=True)
class IdentifierResolution:
    """The rows a list of identifiers names, and why any named none (`VariantMiss`) or were
    named by another rsid (`RsidAlias`)."""

    indices: np.ndarray
    #: One per identifier asked, in the order asked, for the misses spec §4.0 says are
    #: never bare. Always empty on a release before 0.4.0.
    misses: tuple[VariantMiss, ...] = ()
    #: One per merged rsid asked, in the order asked (spec §4.0). Always empty before 0.4.0.
    aliases: tuple[RsidAlias, ...] = ()


def variant_table_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_TABLE_FILENAME


def variant_tabix_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_TABIX_FILENAME


def variant_offsets_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_OFFSETS_FILENAME


def variant_alid_bytes_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_ALID_BYTES_FILENAME


def variant_alid_rows_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_ALID_ROWS_FILENAME


def variant_rsid_bytes_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_RSID_BYTES_FILENAME


def variant_rsid_rows_path(store_path: str | Path) -> Path:
    return Path(store_path) / VARIANT_RSID_ROWS_FILENAME


class VariantAxis:
    """Read a Store's variants: its search indexes here, its Variant Table through `legacy`."""

    def __init__(
        self,
        store_path: str | Path,
        legacy: LegacyVariantTable,
        *,
        format_version: str,
        identity: ReleaseIdentity | None = None,
        _scope: ReleaseScope | None = None,
        _rsid_support: bool | None = None,
    ):
        self.store_path = Path(store_path)
        #: The space this axis's indices are scoped to (`ogquery.guard`), learned from the
        #: release's manifest (`manifest.release_spaces`); `identity=` is accepted only where
        #: none is reachable. A 0.2 Hybrid's Dense Component's own copy numbers the Hybrid's
        #: panel rows.
        if _scope is None:
            self.index_space = release_spaces(self.store_path, explicit=identity).variant
            shared_root = shared_axis_root(self.store_path, format_version)
        else:
            self.index_space = _scope.spaces.variant
            shared_root = (
                _scope.hybrid_root if dense_component_shares_axis(format_version) else None
            )
        self.identity = self.index_space.identity
        if shared_root is not None:
            raise DenseComponentSharesAxis(
                f"{self.store_path} is a Hybrid's Dense Component at format_version "
                f"{format_version}, which carries no Variant Axis of its own (#472); open "
                "it as a release, whose variant_axis() is the shared one in its panel rows"
            )
        self.table_path = variant_table_path(self.store_path)
        self.tabix_path = variant_tabix_path(self.store_path)
        self.offsets_path = variant_offsets_path(self.store_path)
        # Each row's BGZF offset in the table: the 0.2 series' only. A 0.3.0 release
        # carries none, and its Store Reader never reads the table (#469).
        self._offsets: np.ndarray | None = (
            load_release_array(self.offsets_path)
            if carries_variant_offsets(format_version)
            else None
        )
        self._reads_table = self._offsets is not None
        self._legacy = legacy
        #: Whether the release is of the 0.4 series: keyed by CPRA, signed for ALT. Read
        #: from its `format_version`, never from which files exist (spec §21.5).
        self._cpra = carries_cpra(format_version)
        self._form: CpraNormalForm | None = None
        manifest = None
        if self._cpra:
            manifest = StoreManifest.load(self.store_path) if _scope is None else _scope.manifest
        if manifest is not None:
            # Refused here, not at the first read, where the manifest's entry is not 0.4.0's.
            self._form = cpra_normal_form(manifest)
        # The ALID index the release's `format_version` carries, and no other
        # (`open_alid_index`): format 0.3.0's sidecar or the 0.2 series' fixed-width pair.
        # A release missing it is refused here, never read by scanning the table.
        # Every decoder this axis hands out is bound to its space (`guard.SpaceBound`): a
        # row read through `alid_index`, `rsid_index` or a sidecar names the space it is in.
        self._alid_index = open_alid_index(self.store_path, format_version).bind(
            self.index_space
        )
        self._n_variants = (
            len(self._offsets) if self._offsets is not None else _sidecar_rows(self._alid_index)
        )
        # A 0.2 release may name an rsID only in `index.sqlite`'s `variant_aliases`; a
        # 0.3.0 release carries no such table, and its rsID index is the whole answer.
        self._format_version = format_version
        # One version split decides every read below (`reads_table`): the 0.2 series reads
        # its rows from the Variant Table, 0.3.0 from its sidecars. A 0.3.0 release
        # missing the position sidecar (ADR 0105 §6) or the `source_alid` sidecar (#470)
        # is refused here, never read by tabix or as naming no `source_alid`; each is
        # read on first use, so a malformed one fails only what reads it.
        require_position_sidecar_files(self.store_path, format_version)
        require_source_alid_sidecar_files(self.store_path, format_version)
        self._position_sidecar: PositionSidecar | None = None
        self._source_alid_sidecar: SourceAlidSidecar | None = None
        # A 0.4.0 release's rsid index is dbSNP's integer one and it has an alias index
        # (`rsid_integer_index`, #524): both are required, and refused here if malformed.
        self._alias_index: RsidAliasIndex | None = None
        # The rsID index (`rsid_index`), present on stores built after issue #109.
        # Absent on older 0.2 stores, where rsid lookups find nothing (as they did
        # before that index existed). On 0.3.0 it is also how a row's rsID is named,
        # so a 0.3.0 release without it is refused rather than read as naming none.
        self._rsid_index: RsidIndex | None
        # Only the engine's private validation axis explicitly disables rsID reads.
        self._rsid_reads_disabled = manifest is not None and _rsid_support is False
        if self._rsid_reads_disabled:
            self._rsid_index = None
        elif manifest is not None and self._form is not None:
            # A directly opened axis has no preflight from open_release.
            if _rsid_support is None:
                require_rsid_support_consistent(self.store_path, manifest.provenance)
            self._rsid_index, self._alias_index = _map_rsid_indexes(
                self.store_path, self._n_variants
            )
            _require_dbsnp_counts(manifest, self._form, self._rsid_index, self._alias_index)
        else:
            self._rsid_index = RsidIndex.open(self.store_path)
        if self._rsid_index is not None:
            self._rsid_index.bind(self.index_space)
        if self._rsid_index is None and not self.reads_table and not self._cpra:
            raise MissingRsidIndex(
                f"{self.store_path}: format_version {format_version} names each row's rsID "
                f"from {VARIANT_RSID_BYTES_FILENAME} and {VARIANT_RSID_ROWS_FILENAME}, which "
                "are missing; "
                "the release is incomplete. Rebuild it (spec §1, §4)"
            )

    @property
    def keys_are_cpra(self) -> bool:
        """Whether this release is keyed by CPRA (0.4.0), not by ALID."""
        return self._cpra

    @property
    def cpra_normal_form(self) -> CpraNormalForm:
        """The form this release's keys and signs take (spec §21.2): its manifest's entry
        from 0.4.0, derived from its stamp before."""
        if self._form is None:
            self._form = cpra_normal_form(StoreManifest.load(self.store_path))
        return self._form

    @property
    def identity_columns(self) -> tuple[str, ...]:
        """The identity columns a resolved row carries, in order: `chromosome`, `position`,
        `ref`, `alt`, `cpra` from 0.4.0; `chromosome`, `position`, `alid`, `effect_allele`,
        `other_allele` before."""
        if self._cpra:
            return ("chromosome", "position", "ref", "alt", "cpra")
        return ("chromosome", "position", "alid", "effect_allele", "other_allele")

    @property
    def source_column(self) -> str:
        """The name of the column naming a row's source locus: `source_cpra` from 0.4.0,
        `source_alid` before."""
        return "source_cpra" if self._cpra else "source_alid"

    @property
    def n_variants(self) -> int:
        """How many variants the release holds: the ALID sidecar's rows on 0.3.0, the
        entries of `variant_offsets.npy` on the 0.2 series."""
        return int(self._n_variants)

    @property
    def rsid_index(self) -> RsidIndex | None:
        """The release's rsID index (`rsid_index`); None on a 0.2 release built before it."""
        return self._rsid_index

    @property
    def reads_table(self) -> bool:
        """Whether this release's queries read its Variant Table: the 0.2 series' do,
        0.3.0's never do (#469)."""
        return self._reads_table

    @property
    def alid_index(self) -> AlidIndex:
        """The release's ALID index (`ogquery.alid_index`)."""
        return self._alid_index

    @property
    def position_sidecar(self) -> PositionSidecar | None:
        """The release's position sidecar (format 0.3.0), opened on first use; None on
        the 0.2 series. One whose chromosomes cannot slice its rows is refused
        (`position_sidecar.MalformedPositionSidecar`)."""
        if not self.reads_table and self._position_sidecar is None:
            self._position_sidecar = PositionSidecar.open(self.store_path)
            if self._position_sidecar is None:  # removed since this axis was opened
                raise MissingPositionSidecar(f"{self.store_path}: the position sidecar is gone")
            self._position_sidecar.bind(self.index_space)
        return self._position_sidecar

    @property
    def source_alid_sidecar(self) -> SourceAlidSidecar | None:
        """The release's `source_alid` sidecar (format 0.3.0), opened on first use; None
        on the 0.2 series. One whose offsets cannot slice its bytes is refused
        (`source_alid_sidecar.MalformedSourceAlidSidecar`)."""
        if not self.reads_table and self._source_alid_sidecar is None:
            self._source_alid_sidecar = source_sidecar_kind(self._format_version).open(
                self.store_path
            )
            if self._source_alid_sidecar is None:  # removed since this axis was opened
                raise MissingSourceAlidSidecar(
                    f"{self.store_path}: the source_alid sidecar is gone"
                )
            self._source_alid_sidecar.bind(self.index_space)
        return self._source_alid_sidecar

    def _sources(self) -> SourceAlidSidecar:
        """The `source_alid` sidecar of a 0.3.0 axis, or the `source_cpra` sidecar of a
        0.4.0 one (`source_alid_sidecar`)."""
        sidecar = self.source_alid_sidecar
        assert sidecar is not None, "a 0.3.0 axis is refused without one"
        return sidecar

    def close(self) -> None:
        """Close the Variant Table reader and release every memory map this axis holds
        (`npy_sidecar.release_maps`), so the release's files can be replaced or deleted,
        on Windows too. A read after this raises `npy_sidecar.ReaderClosed`."""
        self._legacy.close()
        release_maps(self)

    def by_identifier(self, identifier: str) -> AnyVariantRecord | None:
        """Resolve one ALID or rsid to a single Store Variant Table row.

        An rsid can legitimately name several rows -- a multi-allelic site, or
        one position stored under both allele orders. This method's contract is
        one record, so it returns the lowest `variant_index` among them, the
        same choice the `variant_aliases` fallback below has always made
        (``ORDER BY variant_index LIMIT 1``). Callers that need every row an
        rsid names want `indices_by_identifiers`, which returns all of them.
        A caller that needs only the row's index wants `index_of`, which reads
        no Variant Table row.

        On a 0.4.0 release a merged rsid is translated to its current one **without being
        reported**: this method returns rows only. A query that must report the translation
        asks `resolve_identifiers`, whose `IdentifierResolution.aliases` carries each
        `RsidAlias`.
        """
        parsed = None if self._cpra else parse_canonical_alid(identifier)
        if parsed is not None:
            return self.by_alid(parsed)
        index = self.index_of(identifier)
        return None if index is None else self.by_index(index, expect_space=self.index_space)

    def index_of(self, identifier: str) -> int | None:
        """The one Variant Index `by_identifier` resolves `identifier` to, or None.

        The lowest row among those `indices_by_identifiers` finds, so it reads no
        Variant Table row a search index could answer.

        On a 0.4.0 release a merged rsid is translated to its current one **without being
        reported**: this method returns rows only. A query that must report the translation
        asks `resolve_identifiers`, whose `IdentifierResolution.aliases` carries each
        `RsidAlias`.
        """
        indices = self.indices_by_identifiers([identifier])
        return int(indices.min()) if len(indices) else None

    def indices_by_alias(self, alias: str) -> np.ndarray:
        """Every Store-local Variant Index the rsid `alias` names, ascending.

        Empty when the store has no rsid index (built before issue #109), when
        the rsid is unknown, or when `alias` is the table's blank marker `.` --
        a row with no rsid is not reachable by asking for one.

        On a 0.4.0 release a merged rsid is translated to its current one **without being
        reported**: this method returns rows only. A query that must report the translation
        asks `resolve_identifiers`, whose `IdentifierResolution.aliases` carries each
        `RsidAlias`.
        """
        # An identifier too long to encode was never indexed (see
        # `_write_rsid_index`), so a truncated query could only ever produce a
        # false match for a different variant: `rows_of` asks no such name.
        if self._cpra:
            # By the one rsid resolver, so a merged rsid finds its variant here too; the
            # translation is `resolve_identifiers`', which is what reports it.
            return np.array(self._rsid_resolution([alias])[0], dtype="int32")
        if self._rsid_index is None:
            return np.empty(0, dtype="int32")
        return self._rsid_index.rows_of(alias)

    def indices_by_identifiers(self, identifiers: Sequence[str]) -> np.ndarray:
        """Resolve many identifiers to Store-local Variant Indices in one
        batched pass, without materialising a `VariantRecord` (and its
        per-call `variants.tsv.gz` BGZF open/seek, see `by_index`) for each
        one -- the fast path dense `lookup()` needs (issue #3).

        Canonical ALIDs are resolved with a single vectorised `searchsorted`
        over the mmap'd ALID index; rsids through the equivalent rsid index
        (issue #109), falling back, on a 0.2 release, to the `variant_aliases`
        SQLite table for stores built before it. Unlike `by_identifier`, an rsid contributes
        *every* row it names, not only the lowest-indexed one. Identifiers that
        don't resolve are dropped, matching `by_identifier()`'s None-on-miss
        semantics.

        The order: the ALIDs' rows first, in the order the ALIDs were asked, then
        the rsids' rows, each rsid's rows ascending, in the order the rsids were
        asked. A Dense `lookup` keeps this order; a Ragged or Hybrid `lookup`
        returns its associations in row order whatever it was asked.

        On a 0.4.0 release a merged rsid is translated to its current one **without being
        reported**: this method returns rows only. A query that must report the translation
        asks `resolve_identifiers`, whose `IdentifierResolution.aliases` carries each
        `RsidAlias`.
        """
        return self.resolve_identifiers(identifiers).indices

    def resolve_identifiers(self, identifiers: Sequence[str]) -> IdentifierResolution:
        """`indices_by_identifiers`, and the diagnostics of the misses that are never bare.

        On a 0.4.0 release (spec §4.0) a CPRA that is not normal by shape is refused
        (`NotNormalCpra`) before any row is looked for, and every identifier that names no
        row is a `VariantMiss`, one per identifier asked, in the order asked
        (`resolve_cpra_identifiers` gives the reasons). A release before 0.4.0 has no such
        miss.
        """
        if self._cpra:
            return self._resolve_cpras(identifiers)
        parsed_pairs, alias_identifiers = _split_identifiers(identifiers)
        indices = self._indices_of_alids(parsed_pairs)
        indices.extend(self._indices_of_aliases(alias_identifiers))
        return IdentifierResolution(np.array(indices, dtype="int32"))

    def _resolve_cpras(self, identifiers: Sequence[str]) -> IdentifierResolution:
        return resolve_cpra_identifiers(
            self._alid_index,
            identifiers,
            release_id=self.identity.release_id,
            form=self.cpra_normal_form,
            space=self.index_space,
            rsids=self._rsid_resolution,
            absent_reasons=partial(absent_reasons_at_positions, self.sites_held),
        )

    def _require_rsid_reads_enabled(self) -> None:
        if self._rsid_reads_disabled:
            raise MissingRsidIndex(
                f"{self.store_path}: rsid reads are disabled on this validation axis"
            )

    def check_rsid_indexes(self) -> None:
        """Read the rsid index and the alias index of a 0.4.0 release through and refuse what
        spec §4.0 does not lay out (`RsidIntegerIndex.check`, `RsidAliasIndex.check`,
        `RsidAliasIndex.check_against`): sorted, rows rising and none twice, every alias's
        current rsid in the index and no merged one. Opening does not (the passes are 0.8 s
        and 5.5 s of OGS-00011's size); the validator runs them (spec §20.0a), and so can a
        caller that wants the answer before trusting the release.

        Raises `TypeError` on a release before 0.4.0, which has no such indexes."""
        self._require_rsid_reads_enabled()
        if not isinstance(self._rsid_index, RsidIntegerIndex) or self._alias_index is None:
            raise TypeError("only a format 0.4.0 release has an integer rsid index to check")
        self._rsid_index.check()
        self._alias_index.check()
        self._alias_index.check_against(self._rsid_index)

    def _rsid_resolution(
        self, identifiers: list[str]
    ) -> tuple[list[int], list[RsidAlias], list[str]]:
        """The rows the rsids of a 0.4.0 release name, in the order asked, and the translation
        of each that dbSNP has merged (spec §4.0): one binary search of the rsid index, else
        one of the alias index and one of the rsid index for the current number. An rsid
        neither holds names no row and is returned third, as absent (a `VariantMiss` of reason
        `rsid_absent`, made by `resolve_cpra_identifiers`); an alias whose current rsid the
        rsid index lacks is a malformed release, not an absent rsid."""
        if not identifiers:
            return [], [], []
        self._require_rsid_reads_enabled()
        assert isinstance(self._rsid_index, RsidIntegerIndex) and self._alias_index is not None
        release_id = self.identity.release_id
        rows: list[int] = []
        aliases: list[RsidAlias] = []
        absent: list[str] = []
        for identifier in identifiers:
            number = rsid_number(identifier)
            found = self._rsid_index.rows_of_number(number)
            if not len(found):
                current = self._alias_index.current_of(number)
                if current is None:
                    absent.append(identifier)
                    continue
                found = self._rsid_index.rows_of_number(current)
                if not len(found):
                    raise MalformedRsidIndex(
                        f"{identifier} is merged into rs{current}, which the release's rsid "
                        "index lacks: the alias index and the rsid index disagree"
                    )
                aliases.append(RsidAlias(identifier, f"rs{current}", release_id))
            rows.extend(int(row) for row in found)
        return rows, aliases, absent

    def _indices_of_alids(self, parsed_pairs: list[tuple[str, ParsedAlid]]) -> list[int]:
        """The rows the ALIDs name, in the order asked: the ALID index first, the exact
        scan for any it cannot be asked about (one too wide for the 0.2 series' slot,
        #127).

        In the order asked on either index: a 0.2 release's scanned rows once came after
        its indexed ones, so a Dense lookup naming a long ALID listed its rows in another
        order than the same lookup of the 0.3.0 release rewritten from it (#467).
        """
        rows = self._alid_index.search([query for query, _ in parsed_pairs])
        indices: list[int] = []
        for (_, parsed), row in zip(parsed_pairs, rows.tolist(), strict=True):
            if row >= 0:
                indices.append(int(row))
            elif row == UNINDEXED:
                record = self._scanned_record(parsed)
                if record is not None:
                    indices.append(record.variant_index)
        return indices

    def _indices_of_aliases(self, aliases: list[str]) -> list[int]:
        """Every row each rsid names, not just the first: a phewas over rs123 at
        a multi-allelic site wants both stored rows.

        That holds for an rsid the sidecar rsid index holds. On a 0.2 release
        without that index (built before issue #109) the `variant_aliases` fallback
        answers, and it is `LIMIT 1`: one row, the lowest. A 0.3.0 release has no
        fallback: an rsID its index lacks names no row (ADR 0102).
        """
        indices: list[int] = []
        for identifier in aliases:
            matched = self.indices_by_alias(identifier)
            if len(matched):
                indices.extend(int(index) for index in matched)
                continue
            if not carries_variant_aliases(self._format_version):
                continue
            index = self._legacy.alias_index(identifier)
            if index is not None:
                indices.append(index)
        return indices

    def by_alid(self, parsed: ParsedAlid) -> AnyVariantRecord | None:
        row = int(self._alid_index.search([_canonical(parsed)])[0])
        if row == UNINDEXED:
            return self._scanned_record(parsed)
        return None if row == ABSENT else self.by_index(row, expect_space=self.index_space)

    def _scanned_record(self, parsed: ParsedAlid) -> AnyVariantRecord | None:
        """The exact scan of the table at the ALID's position, for one the index lacks."""
        for record in self.range(parsed.chromosome, parsed.position, parsed.position):
            if (
                isinstance(record, VariantRecord)
                and record.effect_allele == parsed.effect_allele
                and record.other_allele == parsed.other_allele
            ):
                return record
        return None

    def range(self, chromosome: str, start: int, end: int) -> list[AnyVariantRecord]:
        """The rows at a position in ``[start, end]`` on `chromosome`, in row order, every
        column of each.

        On 0.3.0 the position sidecar finds the rows and the sidecars name them
        (`by_indices`); on the 0.2 series they are one tabix fetch of the Variant Table
        (`tabix_range`). A query asks `range_indices`, which names no row.
        """
        if self.reads_table:
            return self.tabix_range(chromosome, start, end)
        rows = self.range_indices(chromosome, start, end)
        records = self.by_indices(rows.tolist(), expect_space=self.index_space)
        return [records[int(row)] for row in rows]

    def tabix_range(self, chromosome: str, start: int, end: int) -> list[AnyVariantRecord]:
        """`range`, read through the Variant Table's tabix index on any format.

        A 0.2 release's ranges are this. The validator asks it of a 0.3.0 release
        too, whose `variants.tsv.gz.tbi` is a convenience it still checks (spec §1.1).
        """
        chrom = normalise_chromosome(chromosome)
        lines = self._legacy.fetch(chrom, max(0, int(start) - 1), int(end))
        return [parse_variant_line(line, cpra=self._cpra) for line in lines]

    def sites_held(self, sites: Sequence[tuple[str, int]]) -> np.ndarray:
        """Whether the release holds a row at each `(chromosome, position)`, as a bool array
        in their order. On 0.3.0 and later, one binary search of the position sidecar per
        chromosome asked (`PositionSidecar.holds`); on the 0.2 series, `range_indices` per
        site. Chromosomes are normalised."""
        held = np.zeros(len(sites), dtype=bool)
        sidecar = self.position_sidecar
        if sidecar is None:
            for k, (chromosome, position) in enumerate(sites):
                held[k] = len(self.range_indices(chromosome, position, position)) > 0
            return held
        by_chromosome: dict[str, list[int]] = {}
        for k, (chromosome, _) in enumerate(sites):
            by_chromosome.setdefault(normalise_chromosome(chromosome), []).append(k)
        for chromosome, ks in by_chromosome.items():
            held[ks] = sidecar.holds(chromosome, [sites[k][1] for k in ks])
        return held

    def range_indices(self, chromosome: str, start: int, end: int) -> np.ndarray:
        """The Variant Indices at a position in ``[start, end]`` on `chromosome`, ascending,
        as int32, without reading a row.

        On 0.3.0, two binary searches in the chromosome's slice of the position sidecar;
        on the 0.2 series, a tabix fetch. The chromosome is normalised either way, and
        either answers nothing for a range whose end is before its start, or for a
        chromosome the release lacks (`TabixVariantTable.fetch` answers tabix's refusal
        of both with no rows).
        """
        chrom = normalise_chromosome(chromosome)
        sidecar = self.position_sidecar
        if sidecar is not None:
            return sidecar.rows_in(chrom, start, end).astype("int32")
        lines = self._legacy.fetch(chrom, max(0, int(start) - 1), int(end))
        indices = []
        for line in lines:
            # variant_index is the third tab-separated field (index 2)
            fields = line.split("\t", 3)
            indices.append(int(fields[2]))
        return np.array(indices, dtype="int32")

    def by_index(self, variant_index: int, *, expect_space: IndexSpace) -> AnyVariantRecord | None:
        """Row `variant_index`, every column of it; None outside the axis.

        On 0.3.0 from the sidecars (`sidecar_records`), the table unread. The 0.2 series
        seeks the row's BGZF offset in the table.
        """
        require_space(self.index_space, expect_space, "a variant index")
        if variant_index < 0 or variant_index >= self.n_variants:
            return None
        if not self.reads_table:
            [record] = self.sidecar_records(
                np.array([int(variant_index)], dtype=np.int64), expect_space=self.index_space
            )
            return record
        assert self._offsets is not None, "a release that reads its table has its offsets"
        line = self._legacy.line_at(int(self._offsets[int(variant_index)]))
        record = parse_variant_line(line, cpra=self._cpra)
        if record.variant_index != variant_index:
            raise ValueError(
                f"variant offset for row {variant_index} points to row {record.variant_index}"
            )
        return record

    def sidecar_records(
        self, rows: np.ndarray, *, expect_space: IndexSpace
    ) -> list[AnyVariantRecord]:
        """The 0.3.0 rows `rows`, every column, named by the sidecars alone, in `rows`'
        order: identity from the ALID sidecar, rsID from the rsID index, `source_alid`
        from the `source_alid` sidecar. Every row must be in the axis."""
        require_space(self.index_space, expect_space, "a variant index")
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        identity = self.identity_by_indices(rows, expect_space=self.index_space)
        rsids = self.rsids_by_indices(rows, expect_space=self.index_space)
        sources = self.source_alids_by_indices(rows, expect_space=self.index_space)
        positions = identity["position"].tolist()
        if self._cpra:
            return [
                CpraVariantRecord(
                    variant_index=row,
                    chromosome=identity["chromosome"][k],
                    position=positions[k],
                    ref=identity["ref"][k],
                    alt=identity["alt"][k],
                    cpra=identity["cpra"][k],
                    rsid=rsids[k],
                    source_cpra=sources[k],
                )
                for k, row in enumerate(rows.tolist())
            ]
        return [
            VariantRecord(
                variant_index=row,
                alid=identity["alid"][k],
                chromosome=identity["chromosome"][k],
                position=positions[k],
                effect_allele=identity["effect_allele"][k],
                other_allele=identity["other_allele"][k],
                rsid=rsids[k],
                source_alid=sources[k],
            )
            for k, row in enumerate(rows.tolist())
        ]

    def rsids_by_indices(
        self, variant_index: np.ndarray, *, expect_space: IndexSpace
    ) -> np.ndarray:
        """Each row's rsID, as an object array in `variant_index`'s order; None for a row
        that names none (the table's blank, ``.``) or that the axis lacks.

        On 0.3.0 the rsID index, inverted (`RsidIndex.rsids`): the table is not read. On
        the 0.2 series the table's rows (`by_indices`), as it always was.
        """
        require_space(self.index_space, expect_space, "a variant index")
        vi = np.asarray(variant_index, dtype=np.int64).reshape(-1)
        self._require_rsid_reads_enabled()
        if not self.reads_table:
            assert self._rsid_index is not None, "a 0.3.0 or 0.4.0 axis is refused without one"
            return self._rsid_index.rsids(vi, self.n_variants, expect_space=self.index_space)
        return self._table_column(vi, "rsid")

    def source_alids_by_indices(
        self,
        variant_index: np.ndarray,
        *,
        expect_space: IndexSpace,
    ) -> np.ndarray:
        """Each row's `source_alid`, as an object array in `variant_index`'s order; None
        for a row that has none (the table's blank, ``.``) or that the axis lacks.

        On 0.3.0 the `source_alid` sidecar's (#470), which refuses a row outside it: the
        table is not read. On the 0.2 series the table's rows (`by_indices`).
        """
        require_space(self.index_space, expect_space, "a variant index")
        vi = np.asarray(variant_index, dtype=np.int64).reshape(-1)
        if self.reads_table:
            return self._table_column(vi, "source_alid")
        held = (vi >= 0) & (vi < self.n_variants)
        out = np.full(vi.size, None, dtype=object)
        out[held] = self._sources().values(
            vi[held], partial(self._alid_index.alids, expect_space=self.index_space),
            expect_space=self.index_space,
        )
        return out

    def _table_column(self, vi: np.ndarray, column: str) -> np.ndarray:
        """One column of the 0.2 table's rows `vi`, None for a row the axis lacks."""
        records = self.by_indices(vi.tolist(), expect_space=self.index_space)
        out = np.full(vi.size, None, dtype=object)
        for slot, row in enumerate(vi.tolist()):
            record = records.get(int(row))
            out[slot] = None if record is None else record[column]
        return out

    def variants_table(self) -> dict[int, dict[str, Any]]:
        """Every variant keyed by `variant_index`: its ALID, chromosome, position, alleles,
        rsID and `source_alid` (each None where it names none).

        On 0.3.0 from the sidecars: the ALID sidecar names each row, its ALID spells the
        chromosome, position and alleles (`identity_by_indices`), the rsID index names
        its rsID, and the `source_alid` sidecar its `source_alid`. On the 0.2 series from
        the table's rows. The two agree column by column
        (`tests/test_variant_table_off_read_path.py`, `tests/test_source_alid_sidecar.py`).
        It is `rows_by_indices` of every row.
        """
        return self.rows_by_indices(
            np.arange(self.n_variants, dtype=np.int64), expect_space=self.index_space
        )

    def variant_columns(self) -> VariantColumns:
        """`variants_table()` as columns (`VariantColumns`): the same rows, every column, named
        by the same reads a window of rows at a time -- the ALID sidecar's keys, split into
        chromosome, position and alleles; the rsID index; the `source_alid` sidecar -- into
        arrays, never a record per row (opengwas/opengwasdb#599). `position` is int64; every
        other column an object array of the values a row holds. On the 0.2 series the table's
        rows, as columns."""
        return self._variant_columns(None)

    def variant_columns_of(
        self, rows: np.ndarray, *, expect_space: IndexSpace
    ) -> VariantColumns:
        """`variant_columns` of `rows` alone (ascending variant indices, in `expect_space`,
        which must be this axis's), indexed by them: what a projection that keeps only a
        reference's variants reads (`digests._Projector`)."""
        require_space(self.index_space, expect_space, "a variant index")
        return self._variant_columns(np.asarray(rows, dtype=np.int64))

    def _variant_columns(self, rows: np.ndarray | None) -> VariantColumns:
        """`variant_columns`, or `variant_columns_of` `rows`."""
        if self.reads_table:
            if rows is None:
                return VariantColumns.of_table(self.variants_table())
            at = np.asarray(rows, dtype=np.int64)
            return VariantColumns.of_table(self.rows_by_indices(at, expect_space=self.index_space))
        wanted = (
            np.arange(self.n_variants, dtype=np.int64)
            if rows is None
            else np.asarray(rows, dtype=np.int64)
        )
        fields = CPRA_RECORD_FIELDS if self._cpra else RECORD_FIELDS
        parts: dict[str, list[np.ndarray]] = {name: [] for name in fields[1:]}
        for start in range(0, len(wanted), WINDOW_ROWS):
            rows = wanted[start : start + WINDOW_ROWS]
            identity = self.identity_by_indices(rows, expect_space=self.index_space)
            named = {
                **identity,
                "rsid": self.rsids_by_indices(rows, expect_space=self.index_space),
                self.source_column: self.source_alids_by_indices(
                    rows, expect_space=self.index_space
                ),
            }
            for name in parts:
                parts[name].append(named[name])
        columns = {
            name: (
                np.concatenate(pieces)
                if pieces
                else np.empty(0, dtype="int64" if name == "position" else object)
            )
            for name, pieces in parts.items()
        }
        # The identity fields an ALID or CPRA spells are `str` (`_identity_of`), every row.
        text = [name for name in fields[1:] if name in IDENTITY_TEXT]
        return VariantColumns(wanted, columns, text=text)

    def packed_keys(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Every row's key -- its CPRA on the 0.4 series, its ALID on 0.3.0 -- UTF-8 end to
        end as the key sidecar stores it, and each row's offsets in it (int64): no key made a
        `str`. None on the 0.2 series, which keeps no such sidecar."""
        index = self._alid_index
        if self.reads_table or not isinstance(index, AlidSidecar):
            return None
        return np.asarray(index.utf8), np.asarray(index.offsets, dtype=np.int64)

    def sites(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Every row's chromosome (`str`) and position (int64), in row order, from the
        position sidecar: each chromosome's label decoded once and repeated over its rows.
        None on the 0.2 series."""
        sidecar = None if self.reads_table else self.position_sidecar
        if sidecar is None:
            return None
        labels = np.empty(len(sidecar.chromosomes), dtype=object)
        labels[:] = [bytes(label).decode("utf-8") for label in sidecar.chromosomes.tolist()]
        bounds: np.ndarray = np.asarray(sidecar.offsets, dtype=np.int64)
        counts: np.ndarray = bounds[1:] - bounds[:-1]
        return np.repeat(labels, counts), np.asarray(sidecar.positions, dtype=np.int64)

    def rows_by_indices(
        self,
        rows: np.ndarray,
        *,
        expect_space: IndexSpace,
    ) -> dict[int, dict[str, Any]]:
        """The `variants_table()` rows of `rows` alone, keyed by `variant_index`, ascending:
        the one projection of a row every variant read answers with (`VARIANTS_TABLE_COLUMNS`).

        On 0.3.0 from the sidecars; on the 0.2 series from the table's records
        (`by_indices`, which reads the whole table once for many rows). A row outside the
        axis is refused, never left out.
        """
        require_space(self.index_space, expect_space, "a variant index")
        unique = np.unique(np.asarray(rows, dtype=np.int64))
        if not unique.size:
            return {}
        if self.reads_table:
            return self._table_rows(unique)
        return {
            record.variant_index: _table_row(record)
            for record in self.sidecar_records(unique, expect_space=self.index_space)
        }

    def _table_rows(self, unique: np.ndarray) -> dict[int, dict[str, Any]]:
        """`rows_by_indices` on the 0.2 series: the table's records, projected."""
        records = self.by_indices(unique.tolist(), expect_space=self.index_space)
        missing = [row for row in unique.tolist() if row not in records]
        if missing:
            raise ValueError(f"no variant row at index {missing[0]}")
        return {row: _table_row(records[row]) for row in unique.tolist()}

    def by_indices(
        self,
        indices: Iterable[int],
        *,
        expect_space: IndexSpace,
    ) -> dict[int, AnyVariantRecord]:
        """Resolve many Store-local Variant Indices to `VariantRecord`s, every column; a row
        outside the axis is left out.

        On 0.3.0 from the sidecars (`sidecar_records`), the table unread. On the 0.2
        series from the table (`_table_records_by_indices`).
        """
        require_space(self.index_space, expect_space, "a variant index")
        wanted = sorted(set(int(item) for item in indices))
        if not self.reads_table:
            held = np.asarray(wanted, dtype=np.int64)
            held = held[(held >= 0) & (held < self.n_variants)]
            return {
                record.variant_index: record
                for record in self.sidecar_records(held, expect_space=self.index_space)
            }
        return self._table_records_by_indices(wanted)

    def _table_records_by_indices(self, wanted: list[int]) -> dict[int, AnyVariantRecord]:
        """The 0.2 table's rows `wanted` (ascending, distinct), by one of two strategies.

        Adaptively picks between two strategies (issue #104 follow-up,
        measured on the UKB pilot store's ~9.85M-row Store Variant Table):
        a random-access `by_index()` seek costs ~300us/row regardless of
        whether the underlying BGZF handle is reused (the cost is the
        seek-and-decompress-from-the-nearest-block itself, not file-open
        overhead), while one sequential `all()` scan costs ~1-2us/row. The
        two cross over well under 1% of the table, so once a caller wants
        more than `_BULK_SCAN_FRACTION` of it, one full scan beats N random
        seeks by orders of magnitude -- the difference between a
        sub-second dense "query-analysis" resolution and one that never
        finishes in practice.
        """
        if not wanted:
            return {}
        if len(wanted) > self.n_variants * _BULK_SCAN_FRACTION:
            wanted_set = set(wanted)
            return {
                record.variant_index: record
                for record in self.all()
                if record.variant_index in wanted_set
            }
        records: dict[int, AnyVariantRecord] = {}
        for index in wanted:
            if (record := self.by_index(index, expect_space=self.index_space)) is not None:
                records[index] = record
        return records

    def identity_by_indices(
        self,
        variant_index: np.ndarray,
        *,
        expect_space: IndexSpace,
    ) -> dict[str, np.ndarray]:
        """chromosome/position/effect_allele/other_allele/alid for `variant_index`,
        resolved without a table scan.

        An ALID *is* `chromosome:position:effect_allele:other_allele`
        (`parse_canonical_alid`), so the ALID index's row -> ALID answers all five.
        On 0.3.0 the sidecar names every row by two reads. On a 0.2 release the
        fixed-width index inverts its permutation once and leaves out each ALID
        wider than its slot (#127: OGS-00010 carries 115,043); those rows are
        sought one at a time with `by_index()`, bounded by how many a query
        returns. `rsid` is the one identity field this can't produce: it isn't
        part of the ALID, so it's the only reason a caller still needs `by_indices()`.
        """
        require_space(self.index_space, expect_space, "a variant index")
        vi = np.asarray(variant_index, dtype="int64")
        alids = self._alid_index.alids(vi, expect_space=self.index_space)
        for slot in [k for k, alid in enumerate(alids) if alid is None]:
            record = self.by_index(int(vi[slot]), expect_space=self.index_space)
            if record is None:
                raise ValueError(f"no variant row at index {int(vi[slot])}")
            alids[slot] = record.cpra if isinstance(record, CpraVariantRecord) else record.alid
        return _identity_of(alids, cpra=self._cpra)

    def loci_by_indices(
        self, variant_index: np.ndarray, *, expect_space: IndexSpace
    ) -> tuple[np.ndarray, np.ndarray]:
        """`identity_by_indices`'s `chromosome` and `position` alone: from the position sidecar,
        with no key read or parsed, where the release has one (#84)."""
        require_space(self.index_space, expect_space, "a variant index")
        sidecar = self.position_sidecar
        if sidecar is not None:
            return sidecar.loci(variant_index, expect_space=self.index_space)
        identity = self.identity_by_indices(variant_index, expect_space=self.index_space)
        return identity["chromosome"], identity["position"]

    def all(self) -> list[AnyVariantRecord]:
        """Every row, every column, in ``variant_index`` order (`records`, materialised)."""
        return list(self.records())

    def records(self) -> Iterator[AnyVariantRecord]:
        """Every row, streamed in ``variant_index`` order: what `all` materialises.

        On 0.3.0 named by the sidecars, a window of rows at a time (`sidecar_records`);
        on the 0.2 series the Variant Table's rows (`written_table_records`).

        A caller that needs one field per row -- the EAF orientation audit, the
        rsid-index rule -- would otherwise hold tens of millions of records at
        once on the stores it most needs to run on (#473).
        """
        if self.reads_table:
            return self.written_table_records()
        return self._windowed_sidecar_records()

    def _windowed_sidecar_records(self) -> Iterator[AnyVariantRecord]:
        for start in range(0, self.n_variants, WINDOW_ROWS):
            stop = min(start + WINDOW_ROWS, self.n_variants)
            yield from self.sidecar_records(
                np.arange(start, stop, dtype=np.int64), expect_space=self.index_space
            )

    def written_table_records(self) -> Iterator[AnyVariantRecord]:
        """Every row of the Variant Table as it is written, streamed in row order, on
        every version.

        The validator's one read of the table, which it checks the sidecars against
        (ADR 0074): no query asks it, and on 0.3.0 nothing else does.
        """
        return (parse_variant_line(line, cpra=self._cpra) for line in self._legacy.rows())

    def indices_by_source_alid(self, wanted: Iterable[str]) -> dict[str, int] | None:
        """The Variant Index of each `wanted` ALID, as the build assembly spelt it.

        Matched against each row's ``source_alid`` (a blank is none, and matches
        nothing), in one pass that stops once every wanted ALID is found; one the
        release does not hold is absent from the result. Where several rows hold it,
        the first. On 0.3.0 from the `source_alid` sidecar (`SourceAlidSidecar.rows_of`):
        a row naming its own ALID through the ALID index, a lifted row by a scan of the
        lifted rows' text. On the 0.2 series the table's rows, as
        `parse_variant_line` reads them.

        None when the release records no row's ``source_alid``: a 0.2 table that predates
        the column, or a 0.3.0 sidecar whose every state is none, which is what a rewrite
        of such a table writes. The caller can then lift the ALIDs over itself rather
        than read no match as no variant (#473, ADR 0105 §8). `validate --source` does so
        only for a release whose manifest records no lift: on one that records a lift,
        `variant_table.source_alid` (#449) fails first and the fidelity check is skipped.
        """
        if not self.reads_table:
            sidecar = self._sources()
            if not sidecar.sourced(0, sidecar.n_rows, expect_space=self.index_space):
                return None
            return sidecar.rows_of(wanted, self._alid_index.search)
        found: dict[str, int] = {}
        remaining = set(wanted)
        for line in self._legacy.rows():
            if not carries_source_alid(line):
                return None
            record = parse_variant_line(line)
            assert isinstance(record, VariantRecord), "the 0.2 series' table is read by 0.3 names"
            if record.source_alid in remaining:
                found[record.source_alid] = record.variant_index
                remaining.discard(record.source_alid)
                if not remaining:
                    break
        return found


def resolve_cpra_identifiers(
    index: AlidIndex,
    identifiers: Sequence[str],
    *,
    release_id: str,
    form: CpraNormalForm,
    space: IndexSpace,
    rsids: Callable[[list[str]], tuple[list[int], list[RsidAlias], list[str]]],
    absent_reasons: Callable[[list[ParsedCpra]], list[str | None]],
) -> IdentifierResolution:
    """`identifiers` asked of a 0.4.0 axis whose CPRA index is `index`, in the rows `index`
    numbers (the one resolver of both `VariantAxis` and `PanelVariantAxis`, so a hit's or a
    miss's `variant_index` is always the index in the axis asked).

    An rsID (`is_rsid`) is asked of `rsids`, which gives its rows and the translations of
    merged ones, and is refused unless an rsid as dbSNP spells one (`rsid_number`); anything
    else is a CPRA, refused unless
    well-formed (`MalformedIdentity`, `UnsupportedChromosome`) and normal by shape
    (`NotNormalCpra`), all before any row is looked for. Every identifier that names no row is
    a `VariantMiss`, in the order asked: an SNV or substitution whose swapped spelling names a
    row (`SWAPPED_ALLELES`); those whose swap names none, for the reasons `absent_reasons`
    gives them all at once (`absent_reasons_at_positions`; None, a row held elsewhere, is no
    miss); an indel (`INDEL_ABSENT`); and an rsID the release's indexes lack (`RSID_ABSENT`).
    """
    asked: list[tuple[str, ParsedCpra]] = []
    named: list[str] = []
    for identifier in identifiers:
        if is_rsid(identifier):
            rsid_number(identifier)  # refused here, before any row is looked for
            named.append(identifier)
        else:
            asked.append((identifier, parse_cpra(identifier)))
    rows = index.search([parsed.cpra for _, parsed in asked])
    swapped = np.full(len(asked), ABSENT, dtype=np.int64)
    snvs = [k for k, row in enumerate(rows.tolist()) if row < 0 and not asked[k][1].is_indel]
    if snvs:
        swapped[snvs] = index.search([asked[k][1].swapped() for k in snvs])
    cpra_misses: dict[int, VariantMiss] = {}
    bare: list[int] = []
    for k, row in enumerate(rows.tolist()):
        if row >= 0:
            continue
        identifier, parsed = asked[k]
        if parsed.is_indel:
            cpra_misses[k] = VariantMiss(identifier, release_id, INDEL_ABSENT, None, None, form)
        elif swapped[k] >= 0:
            [swapped_cpra] = index.alids(np.array([swapped[k]], dtype=np.int64), expect_space=space)
            cpra_misses[k] = (
                VariantMiss(
                    identifier, release_id, SWAPPED_ALLELES, str(swapped_cpra), int(swapped[k]),
                    form,
                )
            )
        else:
            bare.append(k)
    reasons = absent_reasons([asked[k][1] for k in bare]) if bare else []
    for k, reason in zip(bare, reasons, strict=True):
        if reason is not None:
            cpra_misses[k] = VariantMiss(asked[k][0], release_id, reason, None, None, form)
    indices = [int(row) for row in rows.tolist() if row >= 0]
    rsid_rows, translations, absent = rsids(named)
    indices.extend(rsid_rows)
    misses = _misses_in_order(identifiers, cpra_misses, Counter(absent), release_id, form)
    return IdentifierResolution(
        np.array(indices, dtype="int32"), tuple(misses), tuple(translations)
    )


def absent_reasons_at_positions(
    sites_held: Callable[[Sequence[tuple[str, int]]], np.ndarray], asked: Sequence[ParsedCpra]
) -> list[str | None]:
    """Why each SNV or substitution CPRA that names no row, nor its swap, is absent (spec
    §4.0, opengwasdb#583): `CPRA_ABSENT` where `sites_held` says a row is at its position, the
    release holding other alleles there; `POSITION_ABSENT` where none is."""
    held = sites_held([(parsed.chromosome, parsed.position) for parsed in asked])
    return [CPRA_ABSENT if h else POSITION_ABSENT for h in held.tolist()]


def _misses_in_order(
    identifiers: Sequence[str],
    cpra_misses: dict[int, VariantMiss],
    absent: Counter[str],
    release_id: str,
    form: CpraNormalForm,
) -> list[VariantMiss]:
    """The misses in the order the identifiers were asked: each CPRA's (keyed by its place among
    the CPRAs asked) and each absent rsID's (`absent` counts the names, which repeat alike)."""
    misses: list[VariantMiss] = []
    cpras = 0
    for identifier in identifiers:
        if is_rsid(identifier):
            if absent[identifier] > 0:
                absent[identifier] -= 1
                misses.append(VariantMiss(identifier, release_id, RSID_ABSENT, None, None, form))
        else:
            if cpras in cpra_misses:
                misses.append(cpra_misses[cpras])
            cpras += 1
    return misses


def _require_dbsnp_counts(
    manifest: StoreManifest,
    form: CpraNormalForm,
    index: RsidIntegerIndex,
    aliases: RsidAliasIndex,
) -> None:
    """Refuse a release whose `provenance.dbsnp` is malformed (`dbsnp_counts`) or says other than
    its arrays hold: `named` the rsid index's length, `aliases` the alias index's, and the
    variant counts accounting for the release's variants as the table version says
    (`DbsnpCounts.counted`; spec §4.0, §20.0a `manifest.dbsnp`)."""
    counts = dbsnp_counts(manifest, form)
    if counts.named != len(index) or counts.aliases != len(aliases):
        raise MalformedDbsnpProvenance(
            f"provenance.dbsnp says named={counts.named} and aliases={counts.aliases}, but the "
            f"rsid index holds {len(index)} entries and the alias index {len(aliases)}"
        )
    n_variants = index.n_rows
    if counts.table_version != 1 and counts.disputed > counts.named:
        raise MalformedDbsnpProvenance(
            f"provenance.dbsnp.variants.disputed is {counts.disputed}, more than named "
            f"{counts.named}: under table format_version {counts.table_version} it counts named "
            "variants"
        )
    if counts.counted != n_variants:
        terms = "named + absent + disputed" if counts.table_version == 1 else "named + absent"
        raise MalformedDbsnpProvenance(
            f"provenance.dbsnp.variants {terms} is {counts.counted}, not the release's "
            f"{n_variants} variants (table format_version {counts.table_version})"
        )


def _sidecar_rows(index: AlidIndex) -> int:
    """The variant count of a release without `variant_offsets.npy`: its ALID sidecar's
    rows, one per row of the table (`variant_table.alid_sidecar` holds it to that)."""
    if not isinstance(index, AlidSidecar):
        raise TypeError(
            "a release without variant_offsets.npy counts its variants from the ALID sidecar, "
            f"but its ALID index is a {type(index).__name__}"
        )
    return index.n_rows


#: A `variants_table()` row's columns, in order: a record's but `variant_index`.
VARIANTS_TABLE_COLUMNS = RECORD_FIELDS[1:]


def _table_row(record: AnyVariantRecord) -> dict[str, Any]:
    """One `variants_table()` row from a record, read from the table or named by the
    sidecars: every field of the record but `variant_index`, in the record's order
    (`VARIANTS_TABLE_COLUMNS`; 0.4.0's are `CPRA_RECORD_FIELDS`')."""
    return {name: record[name] for name in list(record)[1:]}


def require_position_sidecar_files(store_path: str | Path, format_version: str) -> None:
    """Refuse a release of `format_version` that carries a position sidecar (0.3.0) whose
    files are missing: it is never read by tabix. The version, not the files present,
    says how a range is answered."""
    if not carries_position_sidecar(format_version):
        return
    if not PositionSidecar.held_in(store_path):
        raise MissingPositionSidecar(
            f"{store_path}: format_version {format_version} carries a position sidecar in "
            f"{', '.join(PositionSidecar.FILENAMES)}, which is missing; the release is "
            "incomplete. Rebuild it, or rewrite it from an intact source (spec §1, §4)"
        )


def source_sidecar_kind(format_version: str) -> type[SourceAlidSidecar]:
    """The `source_alid` sidecar a release of `format_version` carries: the `source_cpra`
    one (`variant_source_cpra_*`) from 0.4.0, else 0.3.0's. By the series, never by the
    files present (spec §21.5)."""
    return SourceCpraSidecar if carries_cpra(format_version) else SourceAlidSidecar


def require_source_alid_sidecar_files(store_path: str | Path, format_version: str) -> None:
    """Refuse a release of `format_version` that carries a `source_alid` sidecar (0.3.0) or
    a `source_cpra` one (0.4.0) whose files are missing: it is never read as naming none,
    or from its table (#470)."""
    if not carries_source_alid_sidecar(format_version):
        return
    kind = source_sidecar_kind(format_version)
    if not kind.held_in(store_path):
        raise MissingSourceAlidSidecar(
            f"{store_path}: format_version {format_version} carries a {kind.WHAT} "
            f"in {', '.join(kind.FILENAMES)}, which is missing; the release is "
            "incomplete. Rebuild it, or rewrite it from an intact source (spec §1, §4)"
        )


#: A Store Variant Table row's fields before the trailing ``source_alid`` column,
#: which a table written before that column ends at.
_FIELDS_BEFORE_SOURCE_ALID = 7


def carries_source_alid(line: str) -> bool:
    """Whether a Store Variant Table row has the ``source_alid`` column."""
    return line.rstrip("\n").count("\t") + 1 > _FIELDS_BEFORE_SOURCE_ALID


def parse_variant_line(line: str, *, cpra: bool = False) -> AnyVariantRecord:
    """One Store Variant Table row, as the table spells it: a `VariantRecord`, or from 0.4.0
    (`cpra`) a `CpraVariantRecord`, whose `ref`, `alt`, `cpra` and `source_cpra` stand where
    0.3's `effect_allele`, `other_allele`, `alid` and `source_alid` did (spec §21.5). A 0.4.0
    row has all eight columns."""
    fields = line.rstrip("\n").split("\t")
    if cpra:
        if len(fields) != len(CPRA_RECORD_FIELDS):
            raise ValueError(
                f"variant row has {len(fields)} fields, a 0.4.0 row has {len(CPRA_RECORD_FIELDS)}"
                " (8 fields)"
            )
        chromosome, position, variant_index, ref, alt, key, rsid, source = fields
        return CpraVariantRecord(
            variant_index=int(variant_index),
            chromosome=chromosome,
            position=int(position),
            ref=ref,
            alt=alt,
            cpra=key,
            rsid=None if rsid in {"", "."} else rsid,
            source_cpra=None if source in {"", "."} else source,
        )
    # 7 fields = pre-source_alid stores; 8 = current (trailing source_alid column).
    if len(fields) == _FIELDS_BEFORE_SOURCE_ALID:
        chromosome, position, variant_index, effect_allele, other_allele, alid, rsid = fields
        source_alid = "."
    elif len(fields) == 8:
        (
            chromosome,
            position,
            variant_index,
            effect_allele,
            other_allele,
            alid,
            rsid,
            source_alid,
        ) = fields
    else:
        raise ValueError(f"variant row has {len(fields)} fields, expected 7 or 8")
    return VariantRecord(
        variant_index=int(variant_index),
        alid=alid,
        chromosome=chromosome,
        position=int(position),
        effect_allele=effect_allele,
        other_allele=other_allele,
        rsid=None if rsid in {"", "."} else rsid,
        source_alid=None if source_alid in {"", "."} else source_alid,
    )


def _split_keys(
    keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chromosome, position and two alleles each `chrom:pos:A:B` key spells (an ALID's or
    a CPRA's): the one decoder of both."""
    if not keys.size:
        empty = np.empty(0, dtype=object)
        return empty, np.empty(0, dtype="int64"), empty, empty
    if not hasattr(np.strings, "partition"):  # numpy before 2.2: a split a key
        parts = np.array([key.split(":") for key in keys], dtype=object)
        return parts[:, 0], parts[:, 1].astype("int64"), parts[:, 2], parts[:, 3]
    # Split in numpy's string loops, not a Python `split` a key: 2.4 times faster, and the
    # same `str` objects in object arrays (opengwas/opengwasdb#599).
    text = np.dtypes.StringDType()
    sep = np.array(":", dtype=text)
    chromosome, _, rest = np.strings.partition(np.asarray(keys).astype(text), sep)
    position, _, rest = np.strings.partition(rest, sep)
    first, _, second = np.strings.partition(rest, sep)
    return (
        chromosome.astype(object),
        position.astype("int64"),
        first.astype(object),
        second.astype(object),
    )


#: The fields `_identity_of` spells as `str`, every row.
IDENTITY_TEXT = frozenset(
    {"chromosome", "ref", "alt", "cpra", "effect_allele", "other_allele", "alid"}
)


def _identity_of(alids: np.ndarray, *, cpra: bool = False) -> dict[str, np.ndarray]:
    """The four identity fields an ALID spells, and the ALID itself, per row; for a 0.4.0
    release (`cpra`) its CPRA's `chromosome`, `position`, `ref`, `alt` and `cpra` (REF and ALT
    are parsed from the CPRA, never stored apart: spec §4.0)."""
    chromosome, position, first, second = _split_keys(alids)
    if cpra:
        return {
            "chromosome": chromosome,
            "position": position,
            "ref": first,
            "alt": second,
            "cpra": alids,
        }
    return {
        "chromosome": chromosome,
        "position": position,
        "effect_allele": first,
        "other_allele": second,
        "alid": alids,
    }


def _canonical(parsed: ParsedAlid) -> str:
    """The ALID as the table and the indexes spell it."""
    return f"{parsed.chromosome}:{parsed.position}:{parsed.effect_allele}:{parsed.other_allele}"


def _split_identifiers(
    identifiers: Sequence[str],
) -> tuple[list[tuple[str, ParsedAlid]], list[str]]:
    """The canonical ALIDs among `identifiers`, each with its canonical spelling,
    and the rest, which are asked of the rsid indexes."""
    parsed_pairs: list[tuple[str, ParsedAlid]] = []
    alias_identifiers: list[str] = []
    for identifier in identifiers:
        parsed = parse_canonical_alid(identifier)
        if parsed is None:
            alias_identifiers.append(identifier)
        else:
            query = (
                f"{parsed.chromosome}:{parsed.position}:"
                f"{parsed.effect_allele}:{parsed.other_allele}"
            )
            parsed_pairs.append((query, parsed))
    return parsed_pairs, alias_identifiers
