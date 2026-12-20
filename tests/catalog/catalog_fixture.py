"""The test catalogue (`catalog.sql`, in the Artifact Root's schema) placed under a root, with or
without the registry's tables and columns (ADR 0005, decision 10; opengwas/ogquery#52).

`build` writes `ROOT/catalog/current/catalog.sqlite`, `catalog.sql`'s rows in the builder's
schema (`fill`), copies each OGS ID's contract-bundle release to `ROOT/<OGS-ID>/store.opengwasdb`,
and points OGL-90001 at the LD Test Store. Without the registry it drops `selection`,
`ld_resources`, the registry-only columns of `stores`, `analyses.license` and `catalog_meta`'s
`registry_commit`: a catalogue with the registry's tables absent, which the reader still reads
(decision 10). What ogquery's own builder
writes without the registry, the same DDL with NULLs, is `test_catalog_build.py`'s
(opengwas/ogquery#55). Tests use the standard library's `sqlite3` to build it; the package reads
it only through `ogquery.catalog`.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from ogquery.catalog import build as builder

HERE = Path(__file__).resolve().parent
SQL = HERE / "catalog.sql"
RELEASES = HERE.parent / "contract" / "releases"
LD_TEST_STORE = HERE.parent / "ld" / "data" / "test-panel" / "store"
#: The contract-bundle release each GWAS Store's ID names.
PLACED = {
    "OGS-90001": "dense_ranges",
    "OGS-90002": "hybrid_completed",
    "OGS-90003": "ragged_observed",
}
#: The columns of `stores` only the registry knows.
REGISTRY_STORE_COLUMNS = (
    "label", "description", "status", "superseded_by", "access_posture", "source_snapshot_id",
    "accepted_at", "validated_at", "notes",
)  # fmt: skip


def fill(db: sqlite3.Connection) -> None:
    """`catalog.sql`'s rows in the builder's schema: its tables, the rows, then its search index
    and indexes (`ogquery.catalog.build`), as the builder writes them."""
    builder.create_tables(db)
    db.executescript(SQL.read_text(encoding="utf-8"))
    builder.index(db)
    db.commit()


def build(root: Path, *, registry: bool) -> Path:
    """Place the test catalogue and its GWAS Stores under `root`, and return `root`."""
    path = root / "catalog" / "current" / "catalog.sqlite"
    path.parent.mkdir(parents=True)
    db = sqlite3.connect(path)
    try:
        fill(db)
        db.execute(
            "UPDATE ld_resources SET location = ? WHERE ld_id = 'OGL-90001'", (str(LD_TEST_STORE),)
        )
        if not registry:
            db.execute("DROP TABLE selection")
            db.execute("DROP TABLE ld_resources")
            for column in REGISTRY_STORE_COLUMNS:
                db.execute(f'ALTER TABLE stores DROP COLUMN "{column}"')
            db.execute("ALTER TABLE analyses DROP COLUMN license")
            db.execute("DELETE FROM catalog_meta WHERE key = 'registry_commit'")
        db.commit()
    finally:
        db.close()
    for store_id, release in PLACED.items():
        shutil.copytree(RELEASES / release, root / store_id / "store.opengwasdb")
    return root
