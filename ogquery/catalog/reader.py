"""Reading an Artifact Root's catalogue: what a Store ID names, the LD Store for an ancestry, and
the rows of `ogquery stores`, `catalog` and `analyses` (ADR 0005, decisions 4, 10-12 and the
amendment; opengwas/ogquery#52).

The catalogue is opened read-only. Its schema is the Artifact Root's: `stores`, `analyses` and
its FTS5 index `analysis_search`, `counts` and `catalog_meta`, which ogquery's builder writes, and
the registry's `selection`, `ld_resources` and registry-only columns, which may be absent
(decision 10). An absent table or column reads as None, never a default:

- a GWAS Store is listed from `stores` and `selection` together. Its `status` is its Release
  Status, `stores.status` (`validated`, `superseded`, …), None for a Store in `selection` alone;
  its `reason` its `selection` decision's reason; its `ancestry` the `ancestry_category` values
  of its listed Analyses, joined by `,`; its location `ROOT/<OGS-ID>/store.opengwasdb`;
- an LD resource is an `ld_resources` row. Its `layout` is its `representation`, its `n` its
  panel's, and its `reason`, when it is retired, its `notes`. Without that table the catalogue
  holds no LD resource, so no `OGL` ID and no LD Store for `--ancestry`.

A catalogue `ogquery catalog build` wrote without the registry's values carries `NO_REGISTRY` in
`catalog_meta` (opengwas/ogquery#55): its registry columns are NULL, so NA, `selection` is empty,
hiding nothing, and each LD Store is keyed by its label, which `-s LABEL` names
(`label_location`). `--ancestry` then picks the only `ld_store` for that ancestry, whatever its
status (decision 11).

`resources()` hides what is not servable unless `every`: a GWAS Store whose `selection` decision
is `excluded` or `refused`, and a `retired` LD resource. What is read from the catalogue can be out
of date with the Stores (the amendment): nothing here reads a Store.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

from ogquery.catalog import (
    ANALYSIS_COLUMNS,
    CATALOG_FILE,
    GWAS,
    NO_REGISTRY,
    STORE_COLUMNS,
    CatalogRefusal,
    gwas_location,
)  # fmt: skip
from ogquery.opening import is_http

#: The `selection` decisions and the `ld_resources` status `resources()` hides unless `every`.
HIDDEN_DECISIONS = frozenset({"excluded", "refused"})
HIDDEN_LD_STATUS = "retired"
#: The `catalog_meta` keys `summary()` prints, in order.
META_KEYS = ("version", "built_at", "registry_commit", "builder_version")


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _match(text: str) -> str | None:
    """`text` as an FTS5 query: each word a quoted prefix, all required, so no word is read as
    FTS5 syntax. None where `text` holds no word."""
    words = text.split()
    if not words:
        return None
    return " ".join(_quoted(word) + "*" for word in words)


def _flag(value: object) -> bool | None:
    return None if value is None else bool(value)


class Catalog:
    """The catalogue of the Artifact Root `root`, open read-only until `close`."""

    def __init__(self, root: str) -> None:
        if is_http(root):
            raise CatalogRefusal(
                f"{root}: a catalogue is read from a local root only, for now: give a local "
                "Artifact Root"
            )
        self.root = root.rstrip("/") or "/"
        self.path = f"{self.root.rstrip('/')}/{CATALOG_FILE}"
        if not Path(self.path).is_file():
            raise CatalogRefusal(
                f"no catalogue at {self.path}: give the Artifact Root that holds {CATALOG_FILE}"
            )
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        self._db = sqlite3.connect(uri, uri=True)
        self._db.row_factory = sqlite3.Row
        self._columns: dict[str, tuple[str, ...]] = {}
        for (table,) in self._db.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
            self._columns[table] = tuple(
                row["name"] for row in self._db.execute(f"PRAGMA table_info({_quoted(table)})")
            )
        #: Whether the catalogue was built without the registry's values (module docstring).
        self.without_registry = self._has("catalog_meta") and (
            self._db.execute(
                "SELECT count(*) FROM catalog_meta WHERE key = ? AND value = ?", NO_REGISTRY
            ).fetchone()[0]
            == 1
        )

    def __enter__(self) -> Catalog:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    # -- what the catalogue holds -----------------------------------------------------------

    def _has(self, table: str) -> bool:
        return table in self._columns

    def _select(
        self,
        table: str,
        columns: tuple[str, ...],
        alias: str = "",
        read: dict[str, str] | None = None,
    ) -> str:
        """`columns` of `table` as a select list, each read from its own column or the one
        `read` names for it, and NULL where the table lacks that column."""
        prefix = f"{alias}." if alias else ""
        have = self._columns.get(table, ())
        sources = {column: (read or {}).get(column, column) for column in columns}
        return ", ".join(
            f"{prefix}{_quoted(source)} AS {_quoted(column)}" if source in have
            else f"NULL AS {_quoted(column)}"
            for column, source in sources.items()
        )  # fmt: skip

    def _rows(self, sql: str, parameters: tuple[Any, ...] = ()) -> Iterator[dict[str, Any]]:
        for row in self._db.execute(sql, parameters):
            yield dict(row)

    def _gwas_ids(self) -> list[str]:
        ids = {row["store_id"] for row in self._rows("SELECT store_id FROM stores")}
        if self._has("selection"):
            ids |= {row["store_id"] for row in self._rows("SELECT store_id FROM selection")}
        return sorted(ids)

    def _unknown(self, store_id: str) -> CatalogRefusal:
        return CatalogRefusal(
            f"{store_id} is not in the catalogue at {self.path}: list what it holds with "
            "`ogquery stores --all`"
        )

    def location(self, store_id: str) -> str:
        """Where the store `store_id` names is: `ROOT/<OGS-ID>/store.opengwasdb` for a GWAS
        Store the catalogue holds, an LD resource's `location` for an `OGL` ID. An ID the
        catalogue does not hold is refused."""
        if store_id.startswith("OGS-"):
            if store_id not in self._gwas_ids():
                raise self._unknown(store_id)
            return self._gwas_location(store_id)
        row = self._ld_row(store_id)
        if row is None:
            raise self._unknown(store_id)
        if not row["location"]:
            raise CatalogRefusal(
                f"{store_id} has no location in the catalogue at {self.path}: name the store "
                "by its path with -s PATH"
            )
        return str(row["location"])

    def store_at(self, location: str) -> str | None:
        """The ID of the GWAS Store whose location, `ROOT/<OGS-ID>/store.opengwasdb`, is
        `location`, both resolved to their real paths; None where no catalogue Store is there.
        Only that exact place identifies a Store: a manifest's `store_id` alone never does."""
        target = Path(location).resolve()
        for store_id in self._gwas_ids():
            if Path(self._gwas_location(store_id)).resolve() == target:
                return store_id
        return None

    def _gwas_location(self, store_id: str) -> str:
        return gwas_location(self.root, store_id)

    def _ld_row(self, ld_id: str) -> dict[str, Any] | None:
        if not self._has("ld_resources"):
            return None
        return next(self._rows("SELECT * FROM ld_resources WHERE ld_id = ?", (ld_id,)), None)

    def row(self, store_id: str) -> dict[str, Any]:
        """The catalogue's row for `store_id`: a GWAS Store's `stores` row with its `selection`
        decision and reason, or an LD resource's `ld_resources` row. Refused where it holds
        none."""
        if not store_id.startswith("OGS-"):  # an `OGL` ID, or an LD Store's label
            ld = self._ld_row(store_id)
            if ld is None:
                raise self._unknown(store_id)
            return ld
        found = next(self._rows("SELECT * FROM stores WHERE store_id = ?", (store_id,)), None)
        selected = None
        if self._has("selection"):
            selected = next(self._rows(
                "SELECT decision, reason FROM selection WHERE store_id = ?", (store_id,)
            ), None)  # fmt: skip
        if found is None and selected is None:
            raise self._unknown(store_id)
        return {**(found or {"store_id": store_id}), **(selected or {})}

    # -- the LD Store for an ancestry -------------------------------------------------------

    def ld_store_for(self, ancestry: str) -> str:
        """The `OGL` ID of the LD Store `--ancestry ancestry` names (the amendment): the one
        marked default for it, or else the one `ld_store` that is `served`; in a catalogue built
        without the registry, the label of its one `ld_store` for that ancestry, whatever its
        status (decision 11): a Genotype Store is named with `-s`, as there. With none or
        several, refused, naming the candidates (its LD and Genotype Stores) and `-s`."""
        if not self._has("ld_resources"):
            raise CatalogRefusal(
                f"the catalogue at {self.path} holds no LD resources, so none for --ancestry "
                f"{ancestry}: name the LD Store with -s PATH"
            )
        rows = list(self._rows(
            "SELECT * FROM ld_resources WHERE ancestry = ? AND kind != 'ld_panel' ORDER BY ld_id",
            (ancestry,),
        ))  # fmt: skip
        defaults = [row for row in rows if row["default"] == 1]
        served = [row for row in rows if row["kind"] == "ld_store" and row["status"] == "served"]
        stores = [row for row in rows if row["kind"] == "ld_store"]
        chosen = stores if self.without_registry else defaults if defaults else served
        if len(chosen) == 1:
            return str(chosen[0]["ld_id"])
        if self.without_registry:
            problem = f"{len(chosen)} LD Stores, and no registry," if chosen else "no LD Store"
        elif len(chosen) > 1:
            problem = f"{len(chosen)} {'defaults' if defaults else 'served LD Stores'}"
        else:
            problem = "no default and no served LD Store"
        candidates = ", ".join(
            f"{row['ld_id']} ({row['kind']}"
            + (f", {row['location']})" if self.without_registry else f", {row['status']})")
            for row in rows
        )
        held = f"candidates: {candidates}" if rows else "it holds none for that ancestry"
        fix = "-s PATH" if self.without_registry else "-s OGL-… or -s PATH"
        raise CatalogRefusal(
            f"--ancestry {ancestry}: the catalogue at {self.path} has {problem} for {ancestry} "
            f"({held}): name one with {fix}"
        )

    # -- the catalogue verbs ----------------------------------------------------------------

    def resources(
        self,
        *,
        every: bool = False,
        kind: str | None = None,
        ancestry: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """`ogquery stores`'s rows, under `STORE_COLUMNS` (module docstring): the GWAS Stores in
        ID order, then the LD resources in ID order, filtered by `kind`, `ancestry` and `status`
        exactly, and with what is not servable only when `every`."""
        rows = [*self._gwas_resources(), *self._ld_resources()]
        return [
            {column: row[column] for column in STORE_COLUMNS}
            for row in rows
            if (every or not self._hidden(row))
            and (kind is None or row["kind"] == kind)
            and (status is None or row["status"] == status)
            and (ancestry is None or ancestry in (row["ancestry"] or "").split(","))
        ]

    @staticmethod
    def _hidden(row: dict[str, Any]) -> bool:
        if row["kind"] == GWAS:
            return row["_decision"] in HIDDEN_DECISIONS
        return bool(row["status"] == HIDDEN_LD_STATUS)

    def _gwas_resources(self) -> Iterator[dict[str, Any]]:
        stores = {
            row["store_id"]: row
            for row in self._rows(
                "SELECT store_id, "
                + self._select("stores", ("label", "status", "layout", "n_analyses",
                                          "completion_state", "has_hm3", "has_rho"))
                + " FROM stores"
            )
        }  # fmt: skip
        selection: dict[str, dict[str, Any]] = {}
        if self._has("selection"):
            selection = {
                row["store_id"]: row
                for row in self._rows("SELECT store_id, decision, reason FROM selection")
            }
        ancestries: dict[str, list[str]] = {}
        if "ancestry_category" in self._columns["analyses"]:
            for row in self._rows(
                "SELECT DISTINCT store_id, ancestry_category FROM analyses "
                "WHERE listed = 1 AND ancestry_category IS NOT NULL AND ancestry_category != '' "
                "ORDER BY store_id, ancestry_category"
            ):
                ancestries.setdefault(row["store_id"], []).append(row["ancestry_category"])
        for store_id in self._gwas_ids():
            store = stores.get(store_id, {})
            selected = selection.get(store_id, {})
            yield {
                "id": store_id,
                "kind": GWAS,
                "label": store.get("label"),
                "status": store.get("status"),
                "ancestry": ",".join(ancestries[store_id]) if store_id in ancestries else None,
                "layout": store.get("layout"),
                "n": store.get("n_analyses"),
                "completion_state": store.get("completion_state"),
                "has_hm3": _flag(store.get("has_hm3")),
                "has_rho": _flag(store.get("has_rho")),
                "location": self._gwas_location(store_id),
                "reason": selected.get("reason"),
                "_decision": selected.get("decision"),
            }

    def _ld_resources(self) -> Iterator[dict[str, Any]]:
        if not self._has("ld_resources"):
            return
        for row in self._rows("SELECT * FROM ld_resources ORDER BY ld_id"):
            yield {
                "id": row["ld_id"],
                "kind": row["kind"],
                "label": row["label"],
                "status": row["status"],
                "ancestry": row["ancestry"],
                "layout": row["representation"],
                "n": row["n"],
                "completion_state": None,
                "has_hm3": None,
                "has_rho": None,
                "location": row["location"],
                "reason": row["notes"] if row["status"] == HIDDEN_LD_STATUS else None,
            }

    def summary(self) -> dict[str, Any]:
        """`ogquery catalog`'s record: `catalog_meta`'s version, build time, registry commit and
        builder version, the file's path, how many GWAS Stores, listed Analyses and LD
        resources it holds (None without `ld_resources`), and its `counts` table, as
        `{dimension: [{"value": value, "n_analyses": n}, …]}` in the table's order, each value
        as the table holds it (None, or empty, for Analyses with none)."""
        meta = {row["key"]: row["value"] for row in self._rows("SELECT * FROM catalog_meta")}
        counts: dict[str, list[dict[str, Any]]] = {}
        for row in self._rows("SELECT dimension, value, n_analyses FROM counts ORDER BY rowid"):
            counts.setdefault(row["dimension"], []).append(
                {"value": row["value"], "n_analyses": row["n_analyses"]}
            )
        n_ld = None
        if self._has("ld_resources"):
            n_ld = self._db.execute("SELECT count(*) FROM ld_resources").fetchone()[0]
        return {
            **{key: meta.get(key) for key in META_KEYS},
            "path": self.path,
            "n_stores": self._db.execute("SELECT count(*) FROM stores").fetchone()[0],
            "n_analyses": self._db.execute(
                "SELECT count(*) FROM analyses WHERE listed = 1"
            ).fetchone()[0],
            "n_ld_resources": n_ld,
            "counts": counts,
        }

    def analyses(
        self,
        text: str | None = None,
        *,
        store: str | None = None,
        ancestry: str | None = None,
        trait: str | None = None,
    ) -> list[dict[str, Any]]:
        """`ogquery analyses`'s rows, under `ANALYSIS_COLUMNS`: the listed Analyses whose
        full-text index matches every word of `text` as a prefix, best match first, or every
        listed Analysis in ID order without it. `store` is a GWAS Store's ID, refused where the
        catalogue holds no such GWAS Store; `ancestry` matches `ancestry_category` exactly, and
        `trait` a trait's ontology ID exactly or its label in part, in any case."""
        listed = self._select(
            "analyses", ANALYSIS_COLUMNS, alias="a", read={"ancestry": "ancestry_category"}
        )
        where = ["a.listed = 1"]
        parameters: list[Any] = []
        match = _match(text) if text is not None else None
        source = "analyses a"
        if match is not None:
            source = "analysis_search s JOIN analyses a ON a.rowid = s.rowid"
            where.append("analysis_search MATCH ?")
            parameters.append(match)
        if store is not None:
            if not store.startswith("OGS-") or store not in self._gwas_ids():
                raise CatalogRefusal(
                    f"{store} is no GWAS Store in the catalogue at {self.path}: list them "
                    "with `ogquery stores --kind gwas`"
                )
            where.append("a.store_id = ?")
            parameters.append(store)
        if ancestry is not None:
            where.append("a.ancestry_category = ?")
            parameters.append(ancestry)
        if trait is not None:
            where.append("(a.trait_ontology_id = ? OR instr(lower(a.trait_ontology_label), ?))")
            parameters.extend([trait, trait.lower()])
        order = "rank, a.id" if match is not None else "a.id"
        sql = f"SELECT {listed} FROM {source} WHERE {' AND '.join(where)} ORDER BY {order}"
        return list(self._rows(sql, tuple(parameters)))


def label_location(root: str, name: str) -> str | None:
    """Where the LD Store labelled `name` is, in the catalogue `root` holds where it was built
    without the registry (decision 11: an LD Store is named by its label or its path). None where
    the root holds no catalogue, the catalogue has the registry's IDs, or no store has that
    label: `name` is then a path, for its opener to refuse."""
    if is_http(root) or not Path(f"{root.rstrip('/')}/{CATALOG_FILE}").is_file():
        return None
    with Catalog(root) as catalog:
        if not catalog.without_registry:
            return None
        row = catalog._ld_row(name)
    return None if row is None else str(row["location"])
