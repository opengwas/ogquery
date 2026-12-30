"""Building an Artifact Root's catalogue from the Stores under a directory (ADR 0005, decisions 8,
10 and 11 and the amendment; opengwas/ogquery#55).

`build_catalog(directory, registry)` writes `DIRECTORY/catalog/current/catalog.sqlite` in the
Artifact Root's schema, the DDL below verbatim: what opengwasdb-stores' `build_catalog` wrote
before it called this one, so the catalogue it now builds through ogquery is today's, and
`ogquery.catalog.reader` reads either.

What a Store carries is read from the Store, opened by the library: each GWAS Store at
`DIRECTORY/<OGS-ID>/store.opengwasdb` gives its `stores` row's layout, completion state, coverage
and format version from its manifest, `n_analyses` from its `analyses.tsv`'s rows and
`n_variants` from its Variant Axis's length, and its `analyses` rows' `STORE_ANALYSIS_COLUMNS`
from its `analyses.tsv`; an Analysis with no `analysis_id` is refused. What only the registry
knows is `registry`, given by the caller and never guessed:

- `stores`: by Store ID, each Store's `REGISTRY_STORE_COLUMNS`, `reference_assembly` and
  `n_associations` among them, as today's catalogue has them (the owner, 10 Dec 2026). Its
  Stores are the ones catalogued: one under the directory it does not list (an excluded one) is
  left out, and one it lists that the directory does not hold is refused;
- `analyses`: by catalogue ID (`OGS-…:analysis_id`), each Analysis's `REGISTRY_ANALYSIS_COLUMNS`,
  for exactly the catalogued Stores' Analyses. Where its `label_from_source` is 1, the Analysis's
  label is its `source_label` (its Release Manifest gave none);
- `selection`, `counts` and `ld_resources`: their rows, each every column of its table, written
  in the order given; `catalog_meta`: its keys and values.

Without `registry` (decision 10, settled for #55), every GWAS Store under the directory is
catalogued. Every registry column is NULL, but `listed`, which is 1, so nothing is hidden, and
`reference_assembly` and `n_associations`, which are the manifest's (`n_associations` where its
provenance records one, as a Ragged release's does). Three columns the registry alone fills,
`status`, `trait_class` and `label_from_source`, lose their NOT NULL, and nothing else in the DDL
changes. `catalog_meta` holds `built_at` and the `NO_REGISTRY` marker, by which the reader applies
decision 11. Each LD Store or Genotype Store under the directory, outside the GWAS Stores and
`catalog/`, is opened with `ogquery.ld.open` and is an `ld_resources` row keyed by its label, its
path under the directory less `.store` (`ld/hgdp1kgp-v2-EUR-k10`), unique by construction: its
`kind`, its panel's `ancestry`, its `location`, and its limits `near_bp`, `far_bp`, `t_far` and
`t_partner` (NULL for a store with no Partner Rows). Nothing is a default.

The file is written beside its target and moved over it (`os.replace`), so a reader sees the old
catalogue or the new one. A `catalog/current` that is a symbolic link is opengwasdb-stores'
versioned catalogue, and is refused. A Store that cannot be opened, a value its column cannot
hold, and registry values that do not match the Stores are refused by name, and nothing is
written.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path
from typing import Any, TypedDict

import ogquery.ld
from ogquery.analyses import read_analyses
from ogquery.catalog import (
    CATALOG_FILE,
    NO_REGISTRY,
    CatalogRefusal,
    gwas_location,
    is_gwas_id,
)  # fmt: skip
from ogquery.ld.store.reader import PartnerRowsMissing
from ogquery.release import OPENING_REFUSALS, StoreRelease, open_release

#: The Artifact Root's DDL, verbatim (`sqlite_master` of catalogue version 97f1fcdd64f82b49):
#: its tables, then the search index over the rows, then its indexes and the listing view.
TABLES = (
    """CREATE TABLE stores (
    "store_id" TEXT PRIMARY KEY,
    "label" TEXT,
    "description" TEXT,
    "status" TEXT,
    "superseded_by" TEXT,
    "access_posture" TEXT,
    "layout" TEXT,
    "completion_state" TEXT,
    "reference_assembly" TEXT,
    "association_coverage" TEXT,
    "n_analyses" INTEGER,
    "n_variants" INTEGER,
    "n_associations" INTEGER,
    "store_bytes" INTEGER,
    "has_hm3" INTEGER CHECK (has_hm3 IN (0, 1)),
    "has_rho" INTEGER CHECK (has_rho IN (0, 1)),
    "n_top_hits" TEXT,
    "format_version" TEXT,
    "opengwasdb_version" TEXT,
    "source_snapshot_id" TEXT,
    "accepted_at" TEXT,
    "validated_at" TEXT,
    "notes" TEXT
)""",
    """CREATE TABLE analyses (
    "id" TEXT PRIMARY KEY,
    "store_id" TEXT NOT NULL REFERENCES stores(store_id),
    "analysis_id" TEXT NOT NULL,
    "status" TEXT NOT NULL,
    "listed" INTEGER NOT NULL CHECK (listed IN (0, 1)),
    "analysis_label" TEXT,
    "source_label" TEXT,
    "source_analysis_id" TEXT,
    "trait_ontology_id" TEXT,
    "trait_ontology_label" TEXT,
    "trait_ontology_mapping_method" TEXT,
    "tissue" TEXT,
    "context" TEXT,
    "trait_chr" TEXT,
    "trait_bp" INTEGER,
    "assigned_ancestry" TEXT,
    "ancestry_assignment_method" TEXT,
    "source_ancestry_label" TEXT,
    "sample_size_kind" TEXT,
    "sample_size_scope" TEXT,
    "sample_size" INTEGER,
    "n_cases" INTEGER,
    "n_controls" INTEGER,
    "stored_effect_scale" TEXT,
    "original_effect_scale" TEXT,
    "original_sd" REAL,
    "original_sd_method" TEXT,
    "maf_threshold" REAL,
    "info_score_threshold" REAL,
    "license" TEXT,
    "publication_doi" TEXT,
    "publication_pmid" TEXT,
    "consortium" TEXT,
    "first_author" TEXT,
    "effect_unit" TEXT,
    "effect_type" TEXT,
    "effect_exposure" TEXT,
    "effect_exposure_unit" TEXT,
    "effect_derivation" TEXT,
    "outcome_type" TEXT CHECK (outcome_type IN ('binary', 'continuous')),
    "trait_class" TEXT NOT NULL CHECK (trait_class IN ('phenotype', 'molecular')),
    "ancestry_category" TEXT,
    "label_from_source" INTEGER NOT NULL CHECK (label_from_source IN (0, 1))
)""",
    """CREATE TABLE ld_resources (
    "ld_id" TEXT PRIMARY KEY,
    "label" TEXT,
    "kind" TEXT,
    "provenance" TEXT,
    "status" TEXT,
    "used_for" TEXT,
    "ancestry" TEXT,
    "source_panel" TEXT,
    "n" INTEGER,
    "k" INTEGER,
    "reference_assembly" TEXT,
    "format_version" TEXT,
    "representation" TEXT,
    "n_variants" INTEGER,
    "n_blocks" INTEGER,
    "store_bytes" INTEGER,
    "genotype_bytes" INTEGER,
    "r_scale" INTEGER,
    "near_bp" INTEGER,
    "far_bp" INTEGER,
    "t_far" REAL,
    "t_partner" REAL,
    "created_at" TEXT,
    "build_wall_s" INTEGER,
    "built_with" TEXT,
    "source" TEXT,
    "licence" TEXT,
    "location" TEXT,
    "record" TEXT,
    "issue" TEXT,
    "notes" TEXT,
    "default" INTEGER CHECK ("default" IN (1)),
    "access_posture" TEXT
) WITHOUT ROWID""",
    """CREATE TABLE selection (
    "store_id" TEXT PRIMARY KEY,
    "decision" TEXT NOT NULL CHECK (decision IN ('listed', 'placeholder', 'excluded', 'refused')),
    "reason" TEXT NOT NULL
)""",
    """CREATE TABLE catalog_meta (
    "key" TEXT PRIMARY KEY,
    "value" TEXT
)""",
    """CREATE TABLE counts (
    "dimension" TEXT NOT NULL,
    "value" TEXT,
    "n_analyses" INTEGER NOT NULL
)""",
)  # fmt: skip
SEARCH = (
    "CREATE VIEW listed_search_content AS SELECT rowid AS analysis_rowid, analysis_label, "
    "trait_ontology_label, consortium, first_author, analysis_id, source_analysis_id FROM "
    "analyses WHERE listed = 1",
    "CREATE VIRTUAL TABLE analysis_search USING fts5(analysis_label, trait_ontology_label, "
    "consortium, first_author, analysis_id, source_analysis_id, "
    "content='listed_search_content', content_rowid='analysis_rowid')",
    "INSERT INTO analysis_search(analysis_search) VALUES('rebuild')",
    "INSERT INTO analysis_search(analysis_search) VALUES('optimize')",
)
INDEXES = (
    *(
        f"CREATE INDEX analyses_by_{column} ON analyses ({column}, id) WHERE listed = 1"
        for column in (
            "store_id", "analysis_label", "trait_ontology_label", "assigned_ancestry", "tissue",
            "stored_effect_scale", "sample_size", "ancestry_category", "outcome_type",
            "trait_class",
        )
    ),
    "CREATE INDEX analyses_by_id ON analyses (id) WHERE listed = 1",
    "CREATE INDEX analyses_by_region ON analyses (trait_chr, trait_bp, id) WHERE listed = 1",
    "CREATE INDEX counts_lookup ON counts (dimension, value)",
    "CREATE INDEX analyses_browse_by_label ON analyses (analysis_label, id, store_id, "
    "ancestry_category, sample_size, trait_class, outcome_type, tissue) WHERE listed = 1",
    "CREATE INDEX analyses_browse_by_sample_size ON analyses (sample_size DESC, id DESC, "
    "store_id, analysis_label, ancestry_category, trait_class, outcome_type, tissue) "
    "WHERE listed = 1",
    "CREATE VIEW listed_analyses AS SELECT * FROM analyses WHERE listed = 1",
)  # fmt: skip
#: The NOT NULLs a catalogue built without the registry drops: only the registry fills them.
RELAXED = {
    '"status" TEXT NOT NULL,': '"status" TEXT,',
    '"trait_class" TEXT NOT NULL CHECK': '"trait_class" TEXT CHECK',
    '"label_from_source" INTEGER NOT NULL CHECK': '"label_from_source" INTEGER CHECK',
}

#: The `stores` columns whose values, given a registry, are the registry's: those no manifest
#: carries, and `reference_assembly` and `n_associations`, which today's catalogue reads from the
#: registry and a catalogue built without it from the manifest (module docstring).
REGISTRY_STORE_COLUMNS = (
    "label", "description", "status", "superseded_by", "access_posture", "reference_assembly",
    "n_associations",
    "store_bytes", "has_hm3", "has_rho", "n_top_hits", "opengwasdb_version",
    "source_snapshot_id", "accepted_at", "validated_at", "notes",
)  # fmt: skip
#: The `analyses.tsv` columns an `analyses` row carries, each with its SQLite type. A column a
#: Store's table lacks is NULL.
STORE_ANALYSIS_COLUMNS = {
    "analysis_label": "TEXT", "trait_ontology_id": "TEXT", "trait_ontology_label": "TEXT",
    "tissue": "TEXT", "context": "TEXT", "trait_chr": "TEXT", "trait_bp": "INTEGER",
    "assigned_ancestry": "TEXT", "ancestry_assignment_method": "TEXT",
    "sample_size_kind": "TEXT", "sample_size_scope": "TEXT", "sample_size": "INTEGER",
    "n_cases": "INTEGER", "n_controls": "INTEGER", "stored_effect_scale": "TEXT",
    "original_effect_scale": "TEXT", "original_sd": "REAL", "original_sd_method": "TEXT",
    "license": "TEXT", "publication_doi": "TEXT", "publication_pmid": "TEXT",
    "consortium": "TEXT", "first_author": "TEXT", "effect_unit": "TEXT", "effect_type": "TEXT",
    "effect_exposure": "TEXT", "effect_exposure_unit": "TEXT", "effect_derivation": "TEXT",
}  # fmt: skip
#: The `analyses` columns only the registry knows.
REGISTRY_ANALYSIS_COLUMNS = (
    "status", "listed", "source_label", "source_analysis_id", "trait_ontology_mapping_method",
    "source_ancestry_label", "maf_threshold", "info_score_threshold", "outcome_type",
    "trait_class", "ancestry_category", "label_from_source",
)  # fmt: skip

_INT64 = (-(2**63), 2**63 - 1)
#: Who versions a catalogue whose `catalog/current` is a symbolic link.
VERSIONED_BY = "opengwasdb-stores' `build_catalog`"


class Registry(TypedDict):
    """What only the registry knows, given to `build_catalog` (module docstring)."""

    stores: Mapping[str, Mapping[str, Any]]
    analyses: Mapping[str, Mapping[str, Any]]
    selection: Sequence[Mapping[str, Any]]
    counts: Sequence[Mapping[str, Any]]
    ld_resources: Sequence[Mapping[str, Any]]
    catalog_meta: Mapping[str, str | None]


def build_catalog(directory: str | Path, registry: Registry | None = None) -> Path:
    """Write the catalogue of the Stores under `directory`, with `registry`'s values or without
    them, to `directory/catalog/current/catalog.sqlite`, and return that path (module
    docstring). Refused, writing nothing, where `catalog/current` is a symbolic link, a Store
    cannot be opened or read, or `registry` does not match the Stores."""
    root = Path(directory).absolute()
    if not root.is_dir():
        raise CatalogRefusal(f"{root} is not a directory: give the directory that holds the Stores")
    current = root / Path(CATALOG_FILE).parent
    if current.is_symlink():
        raise CatalogRefusal(
            f"{current} is a symbolic link: that root's catalogue is versioned by "
            f"{VERSIONED_BY}, which builds it; build into a directory of your own"
        )
    found = _gwas_stores(root)
    if registry is None:
        stores = found
    else:
        missing = sorted(set(registry["stores"]) - set(found))
        if missing:
            raise CatalogRefusal(
                f"the registry lists {', '.join(missing)}, which {root} does not hold as "
                "<OGS-ID>/store.opengwasdb"
            )
        stores = {store_id: found[store_id] for store_id in sorted(registry["stores"])}
    store_rows, analysis_rows = _gwas_rows(stores, registry)
    ld_rows = list(_ld_rows(root)) if registry is None else registry["ld_resources"]
    meta: Mapping[str, str | None]
    if registry is None:
        built_at = datetime.now(UTC).isoformat(timespec="microseconds")
        meta = {"built_at": built_at, NO_REGISTRY[0]: NO_REGISTRY[1]}
    else:
        meta = registry["catalog_meta"]
    current.mkdir(parents=True, exist_ok=True)
    target = root / CATALOG_FILE
    handle, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=current)
    os.close(handle)
    try:
        db = sqlite3.connect(temporary)
        try:
            create_tables(db, relaxed=registry is None)
            _insert(db, "stores", store_rows)
            _insert(db, "analyses", analysis_rows)
            _insert(db, "ld_resources", ld_rows, complete=registry is None)
            if registry is not None:
                _insert(db, "selection", registry["selection"])
                _insert(db, "counts", registry["counts"])
            _insert(db, "catalog_meta", [{"key": k, "value": v} for k, v in meta.items()])
            index(db)
            db.commit()
        except sqlite3.IntegrityError as error:
            raise CatalogRefusal(f"a value the catalogue's schema refuses: {error}") from error
        finally:
            db.close()
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def create_tables(db: sqlite3.Connection, *, relaxed: bool = False) -> None:
    """Create the catalogue's tables in `db`, `TABLES`; `relaxed`, a catalogue built without the
    registry, drops the NOT NULLs only the registry fills (`RELAXED`)."""
    for sql in TABLES:
        for before, after in RELAXED.items() if relaxed else ():
            sql = sql.replace(before, after)
        db.execute(sql)


def index(db: sqlite3.Connection) -> None:
    """Build the search index over the rows `db` holds, then the indexes and the listing view:
    `SEARCH` and `INDEXES`, after the rows, as today's builder does."""
    for sql in (*SEARCH, *INDEXES):
        db.execute(sql)


def _insert(
    db: sqlite3.Connection,
    table: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    complete: bool = False,
) -> None:
    """Insert `rows`, each giving exactly `table`'s columns, or, when `complete`, some of them
    and NULL in the rest."""
    columns = [name for (_, name, *_rest) in db.execute(f"PRAGMA table_info({table})")]
    for row in rows:
        unknown, missing = set(row) - set(columns), set(columns) - set(row)
        if unknown or (missing and not complete):
            raise CatalogRefusal(
                f"a {table} row must give exactly the table's columns: {sorted(missing)} "
                f"missing and {sorted(unknown)} not columns, in {dict(row)}"
            )
    names = ", ".join(f'"{column}"' for column in columns)
    marks = ", ".join("?" * len(columns))
    db.executemany(
        f"INSERT INTO {table} ({names}) VALUES ({marks})",
        ([row.get(column) for column in columns] for row in rows),
    )


# -- GWAS Stores ---------------------------------------------------------------------------------


def _gwas_directories(root: Path) -> list[str]:
    """The names of `root`'s `OGS-…` entries, in order."""
    return sorted(name for name in os.listdir(root) if is_gwas_id(name))


def _gwas_stores(root: Path) -> dict[str, Path]:
    """Every GWAS Store the root holds where the reader finds it (`gwas_location`), by its ID."""
    locations = {name: Path(gwas_location(str(root), name)) for name in _gwas_directories(root)}
    return {name: path for name, path in locations.items() if path.is_dir()}


def _open(store_id: str, path: Path) -> StoreRelease:
    try:
        release = open_release(path)
    except OPENING_REFUSALS as error:
        raise CatalogRefusal(f"cannot open {store_id} at {path}: {error}") from error
    if release.manifest.store_id != store_id:
        raise CatalogRefusal(
            f"{path}'s manifest names store {release.manifest.store_id!r}, not {store_id}: a "
            "Store's directory is its OGS ID"
        )
    return release


def _gwas_rows(
    stores: Mapping[str, Path], registry: Registry | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    store_rows: list[dict[str, Any]] = []
    analysis_rows: list[dict[str, Any]] = []
    for store_id, path in stores.items():
        release = _open(store_id, path)
        manifest = release.manifest
        table = read_analyses(release.analyses_path).rows
        store = {
            "store_id": store_id,
            "layout": manifest.primary_layout.value,
            "completion_state": manifest.completion_state.value,
            "association_coverage": manifest.association_coverage.value,
            "n_analyses": len(table),
            "n_variants": release.variant_axis(aliases=False).n_variants,
            "format_version": manifest.format_version,
        }
        given = None if registry is None else registry["stores"][store_id]
        own = _registry_values("stores", store_id, given, REGISTRY_STORE_COLUMNS)
        if given is None:
            own["reference_assembly"] = manifest.reference_assembly
            own["n_associations"] = _recorded_count(store_id, manifest.provenance)
        store_rows.append({**store, **own})
        analysis_rows.extend(_analysis_rows(store_id, release.analyses_path, table, registry))
    if registry is not None:
        catalogued = {row["id"] for row in analysis_rows}
        unknown = sorted(set(registry["analyses"]) - catalogued)
        if unknown:
            raise CatalogRefusal(
                f"the registry gives Analyses no catalogued Store holds: {', '.join(unknown[:5])}"
                + (f" and {len(unknown) - 5} more" if len(unknown) > 5 else "")
            )
    return store_rows, analysis_rows


def _recorded_count(store_id: str, provenance: Mapping[str, Any]) -> int | None:
    """The `n_associations` a manifest's provenance records, None where it records none; one
    that is no count is refused."""
    count = provenance.get("n_associations")
    if count is None:
        return None
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= _INT64[1]:
        raise CatalogRefusal(
            f"{store_id}'s manifest records n_associations {count!r}, which is no count"
        )
    return count


def _registry_values(
    table: str, key: str, given: Mapping[str, Any] | None, columns: tuple[str, ...]
) -> dict[str, Any]:
    """`given`'s values of `columns`, refused unless it gives exactly them; without the registry,
    each None but an Analysis's `listed`, 1."""
    if given is None:
        values: dict[str, Any] = dict.fromkeys(columns)
        if table == "analyses":
            values["listed"] = 1
        return values
    if set(given) != set(columns):
        raise CatalogRefusal(
            f"the registry's {table} values for {key} must be exactly {', '.join(columns)}: "
            f"{sorted(set(columns) - set(given))} missing, {sorted(set(given) - set(columns))} "
            "not registry columns"
        )
    return {column: given[column] for column in columns}


def _analysis_rows(
    store_id: str, source: Path, table: Sequence[Mapping[str, str]], registry: Registry | None
) -> Iterator[dict[str, Any]]:
    for line, row in enumerate(table, start=2):
        analysis_id = (row.get("analysis_id") or "").strip()
        if not analysis_id:
            raise CatalogRefusal(
                f"{store_id}: {source}, line {line}, has no analysis_id, and an Analysis is "
                "catalogued by its ID"
            )
        id_ = f"{store_id}:{analysis_id}"
        given = None
        if registry is not None:
            given = registry["analyses"].get(id_)
            if given is None:
                raise CatalogRefusal(f"the registry gives no values for the Analysis {id_}")
        values = {
            column: _typed(id_, column, kind, row.get(column))
            for column, kind in STORE_ANALYSIS_COLUMNS.items()
        }
        own = _registry_values("analyses", id_, given, REGISTRY_ANALYSIS_COLUMNS)
        if own["label_from_source"] == 1:
            if own["source_label"] is None:
                raise CatalogRefusal(
                    f"the registry gives {id_} label_from_source 1 and no source_label"
                )
            values["analysis_label"] = own["source_label"]
        yield {"id": id_, "store_id": store_id, "analysis_id": analysis_id, **values, **own}


def _typed(id_: str, column: str, kind: str, cell: str | None) -> Any:
    """An `analyses.tsv` cell as its column's type: empty or absent is NULL, never 0 or ''; a
    value the type cannot hold exactly is refused."""
    if cell is None or not cell.strip():
        return None
    text = cell.strip()
    if kind == "TEXT":
        return text
    where = f"{id_}'s {column} {text!r}"
    try:
        number = Decimal(text)
    except InvalidOperation:
        raise CatalogRefusal(f"{where} is not a number") from None
    if not number.is_finite():
        raise CatalogRefusal(f"{where} is not a finite number")
    if kind == "INTEGER":
        if number != number.to_integral_value() or not _INT64[0] <= int(number) <= _INT64[1]:
            raise CatalogRefusal(f"{where} is not an integer SQLite can store")
        return int(number)
    value = float(number)
    if not isfinite(value) or (value == 0.0 and number != 0):
        raise CatalogRefusal(f"{where} is not representable as a REAL")
    return value


# -- LD Stores -----------------------------------------------------------------------------------


def _ld_locations(root: Path) -> Iterator[Path]:
    """Every directory under `root` that holds a `zarr.json`, outside the GWAS Stores and
    `catalog/`, a linked one included; none beneath one."""
    skipped = {root / Path(CATALOG_FILE).parts[0], *map(root.joinpath, _gwas_directories(root))}
    pending = [root]
    while pending:
        directory = pending.pop()
        for entry in sorted(directory.iterdir()):
            if entry in skipped or not entry.is_dir():
                continue
            if (entry / "zarr.json").is_file():
                yield entry
            elif not entry.is_symlink():
                pending.append(entry)


def _ld_rows(root: Path) -> Iterator[dict[str, Any]]:
    for location in sorted(_ld_locations(root)):
        label = location.relative_to(root).as_posix().removesuffix(".store")
        with ogquery.ld.open(str(location)) as store:
            try:
                t_partner: float | None = store.t_partner
            except PartnerRowsMissing:
                t_partner = None
            row = {
                "ld_id": label,
                "label": label,
                "kind": store.kind,
                "ancestry": store.provenance["panel"]["ancestry"],
                "location": str(location),
                "near_bp": store.near_bp,
                "far_bp": store.far_bp,
                "t_far": store.t_far,
                "t_partner": t_partner,
            }
        yield row
