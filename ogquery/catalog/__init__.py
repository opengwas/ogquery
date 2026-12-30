"""`ogquery.catalog`: an Artifact Root's catalogue, which names every GWAS Store and LD resource by
its ID (ADR 0005, decisions 4, 8, 10-12 and the amendment; opengwas/ogquery#52, #55).

The catalogue is SQLite, `ROOT/catalog/current/catalog.sqlite`. `ogquery.catalog.reader` reads it
and `ogquery.catalog.build` writes it (`build_catalog`), with the standard library's `sqlite3`:
`ogquery/catalog/` is the one package that may import it (ADR 0005, decision 32). This module
imports no `sqlite3`, so the command line names its refusal and recognises an ID without loading
it; `import ogquery`, opening a Store Release and reading one load none.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ogquery.catalog.build import Registry

#: Where an Artifact Root holds its catalogue, under the root.
CATALOG_FILE = "catalog/current/catalog.sqlite"
#: The environment variable naming the root when no `--root` is given (ADR 0005, decision 4).
ROOT_VARIABLE = "OGQUERY_ROOT"
#: The root on IEU hosts, named in a refusal as an example.
IEU_ROOT = "/data/opengwasdb/stores-0.4.0"

#: The columns of `ogquery stores`, in order (decision 12).
STORE_COLUMNS = (
    "id", "kind", "label", "status", "ancestry", "layout", "n", "completion_state", "has_hm3",
    "has_rho", "location", "reason",
)  # fmt: skip
#: The columns of `ogquery analyses`, in order: `ancestry` is the catalogue's `ancestry_category`,
#: and the last five are opengwasdb's effect labels (its ADR 0128), blank where not known.
ANALYSIS_COLUMNS = (
    "id", "store_id", "analysis_id", "analysis_label", "trait_ontology_id",
    "trait_ontology_label", "ancestry", "sample_size", "n_cases", "n_controls",
    "stored_effect_scale", "consortium", "first_author", "publication_pmid",
    "effect_unit", "effect_type", "effect_exposure", "effect_exposure_unit", "effect_derivation",
)  # fmt: skip
#: The `catalog_meta` key and value of a catalogue built without the registry's values (#55).
NO_REGISTRY = ("registry", "none")
#: The `kind` of a GWAS Store; an LD resource's is its `ld_resources.kind`.
GWAS = "gwas"
#: The kinds an LD resource is (decision 12).
LD_KINDS = ("ld_store", "genotype_store", "ld_panel")

_ID = re.compile(r"OG[SL]-[0-9]+")


class CatalogRefusal(Exception):
    """A request the catalogue cannot answer as asked: an ID it does not hold, a root with no
    catalogue, or an ancestry with no one LD Store. The message names the problem and the fix."""


def is_catalog_id(name: str) -> bool:
    """Whether `name` is a catalogue ID, `OGS-…` for a GWAS Store or `OGL-…` for an LD
    resource, rather than a path."""
    return _ID.fullmatch(name) is not None


def is_gwas_id(name: str) -> bool:
    """Whether `name` is a GWAS Store's catalogue ID, `OGS-…`."""
    return is_catalog_id(name) and name.startswith("OGS-")


def gwas_location(root: str, store_id: str) -> str:
    """Where the root `root` holds the GWAS Store `store_id`: `ROOT/<OGS-ID>/store.opengwasdb`."""
    return f"{root.rstrip('/')}/{store_id}/store.opengwasdb"


def build_catalog(directory: str | Path, registry: Registry | None = None) -> Path:
    """Write the catalogue of the Stores under `directory` to
    `directory/catalog/current/catalog.sqlite`, with the registry's values or without them, and
    return its path: `ogquery.catalog.build.build_catalog`, imported, with `sqlite3`, only when
    called."""
    from ogquery.catalog import build

    return build.build_catalog(directory, registry)
