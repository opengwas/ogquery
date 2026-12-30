"""`ogquery.catalog.build_catalog` and `ogquery catalog build DIR`: a catalogue built from the
Stores under a directory, with or without the registry's values (ADR 0005, decisions 8, 10 and
11 and the amendment; opengwas/ogquery#55).

The schema is pinned against `artifact_root_schema.json`, a copy of the Artifact Root
catalogue's `sqlite_master` (`/data/opengwasdb/stores-0.4.0/catalog/current/catalog.sqlite`,
version 97f1fcdd64f82b49). The Stores are contract-bundle releases placed under OGS IDs; the
registry's values are `catalog.sql`'s rows. `test_the_artifact_root_s_rows_are_reproduced` reads
the Artifact Root itself, on an IEU host only.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from catalog_fixture import LD_TEST_STORE, PLACED, RELEASES, fill

import ogquery.ld
from ogquery.catalog import CatalogRefusal, build_catalog
from ogquery.catalog.reader import Catalog
from ogquery.cli import main
from ogquery.render import ANSWERED, REFUSED

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

HERE = Path(__file__).resolve().parent
SCHEMA = HERE / "artifact_root_schema.json"
ARTIFACT_ROOT = Path("/data/opengwasdb/stores-0.4.0")
WINDOWS = sys.platform == "win32"

#: The columns of `stores` whose values, given a registry, are the registry's. No manifest carries
#: them, but for `reference_assembly` and, in a Ragged release, `n_associations`, which are the
#: manifest's without a registry.
REGISTRY_STORE_COLUMNS = (
    "label", "description", "status", "superseded_by", "access_posture", "reference_assembly",
    "n_associations",
    "store_bytes", "has_hm3", "has_rho", "n_top_hits", "opengwasdb_version",
    "source_snapshot_id", "accepted_at", "validated_at", "notes",
)  # fmt: skip
#: The columns of `analyses` only the registry knows: no Store's `analyses.tsv` carries them.
REGISTRY_ANALYSIS_COLUMNS = (
    "status", "listed", "source_label", "source_analysis_id", "trait_ontology_mapping_method",
    "source_ancestry_label", "maf_threshold", "info_score_threshold", "outcome_type",
    "trait_class", "ancestry_category", "label_from_source",
)  # fmt: skip

#: Each placed Store's `stores` columns, as its manifest and its library open them.
STORE_ROWS = {
    "OGS-90001": {
        "layout": "dense", "completion_state": "observed_only", "association_coverage": "gwas",
        "n_analyses": 1, "n_variants": 8, "format_version": "0.3.0",
    },
    "OGS-90002": {
        "layout": "hybrid", "completion_state": "reference_completed",
        "association_coverage": "gwas", "n_analyses": 2, "n_variants": 400,
        "format_version": "0.3.0",
    },
    "OGS-90003": {
        "layout": "ragged", "completion_state": "observed_only", "association_coverage": "cis",
        "n_analyses": 2, "n_variants": 600, "format_version": "0.3.0",
    },
}  # fmt: skip
#: What each placed Store's manifest gives without a registry, in place of the registry's.
MANIFEST_ROWS = {
    "OGS-90001": {"reference_assembly": "GRCh38", "n_associations": None},
    "OGS-90002": {"reference_assembly": "GRCh38", "n_associations": None},
    "OGS-90003": {"reference_assembly": "GRCh38", "n_associations": 1196},
}
#: The `analyses.tsv` columns the catalogue carries, and each placed Analysis's values in them.
STORE_ANALYSIS_COLUMNS = (
    "analysis_label", "trait_ontology_id", "trait_ontology_label", "tissue", "context",
    "trait_chr", "trait_bp", "assigned_ancestry", "ancestry_assignment_method",
    "sample_size_kind", "sample_size_scope", "sample_size", "n_cases", "n_controls",
    "stored_effect_scale", "original_effect_scale", "original_sd", "original_sd_method",
    "license", "publication_doi", "publication_pmid", "consortium", "first_author",
    "effect_unit", "effect_type", "effect_exposure", "effect_exposure_unit", "effect_derivation",
)  # fmt: skip
_SD = {"stored_effect_scale": "sd", "original_sd_method": "declared_standardised"}
ANALYSIS_ROWS = {
    "OGS-90001:bmi_irn": {"analysis_label": "BMI_IRN", "sample_size": 500000, **_SD},
    "OGS-90002:trait_a": {"analysis_label": "Trait A", "sample_size": 1000, **_SD},
    "OGS-90002:trait_b": {"analysis_label": "Trait B", "sample_size": 1000, **_SD},
    "OGS-90003:a": {"trait_chr": "1", "trait_bp": 1020000, "sample_size": 50000, **_SD},
    "OGS-90003:b": {"trait_chr": "1", "trait_bp": 1020000, "sample_size": 50000, **_SD},
}
#: `analyses`' DDL without the registry: the Artifact Root's, less the NOT NULLs of `status`,
#: `trait_class` and `label_from_source`.
RELAXED_ANALYSES = """CREATE TABLE analyses (
    "id" TEXT PRIMARY KEY,
    "store_id" TEXT NOT NULL REFERENCES stores(store_id),
    "analysis_id" TEXT NOT NULL,
    "status" TEXT,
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
    "trait_class" TEXT CHECK (trait_class IN ('phenotype', 'molecular')),
    "ancestry_category" TEXT,
    "label_from_source" INTEGER CHECK (label_from_source IN (0, 1))
)"""


# -- placing Stores and reading catalogues ---------------------------------------------------


def _place(directory: Path, *, ld: dict[str, Path] | None = None, own_ids: bool = True) -> Path:
    """Copy each placed release to `directory/<OGS-ID>/store.opengwasdb`, its manifest's
    `store_id` made that ID (a contract release's is its own), and each LD Store in `ld` to
    `directory/<its relative path>`."""
    for store_id, release in PLACED.items():
        target = directory / store_id / "store.opengwasdb"
        shutil.copytree(RELEASES / release, target)
        if own_ids:
            manifest = target / "manifest.json"
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["store_id"] = store_id
            manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for relative, store in (ld or {}).items():
        shutil.copytree(store, directory / relative)
    return directory


@contextmanager
def _connect(path: Path, *, mode: str = "ro") -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(path.resolve().as_uri() + f"?mode={mode}", uri=True)
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


def _rows(db: sqlite3.Connection, sql: str, *parameters: object) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute(sql, parameters)]


def _schema(db: sqlite3.Connection) -> list[dict[str, Any]]:
    return sorted(
        _rows(db, "SELECT type, name, tbl_name, sql FROM sqlite_master"),
        key=lambda row: (row["type"], row["name"]),
    )


def _pinned_schema() -> list[dict[str, Any]]:
    rows = json.loads(SCHEMA.read_text(encoding="utf-8"))
    return sorted(rows, key=lambda row: (row["type"], row["name"]))


@pytest.fixture(scope="module")
def fixture_catalogue() -> Iterator[sqlite3.Connection]:
    """`catalog.sql` in memory: the registry's values and the rows they sit in."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    fill(db)
    yield db
    db.close()


def _registry_of(db: sqlite3.Connection, store_ids: list[str]) -> dict[str, Any]:
    """A catalogue's registry values for `store_ids`, in the shape `build_catalog` takes."""
    marks = ",".join("?" * len(store_ids))
    return {
        "stores": {
            row["store_id"]: {column: row[column] for column in REGISTRY_STORE_COLUMNS}
            for row in _rows(db, f"SELECT * FROM stores WHERE store_id IN ({marks})", *store_ids)
        },
        "analyses": {
            row["id"]: {column: row[column] for column in REGISTRY_ANALYSIS_COLUMNS}
            for row in _rows(db, f"SELECT * FROM analyses WHERE store_id IN ({marks})", *store_ids)
        },
        "selection": _rows(
            db, f"SELECT * FROM selection WHERE store_id IN ({marks}) ORDER BY rowid", *store_ids
        ),
        "counts": _rows(db, "SELECT * FROM counts ORDER BY rowid"),
        "ld_resources": _rows(db, "SELECT * FROM ld_resources ORDER BY ld_id"),
        "catalog_meta": {
            row["key"]: row["value"] for row in _rows(db, "SELECT * FROM catalog_meta")
        },
    }


def _catalogue(directory: Path) -> Path:
    return directory / "catalog" / "current" / "catalog.sqlite"


# -- with the registry's values ----------------------------------------------------------------


def test_with_the_registry_the_schema_is_the_artifact_root_s_verbatim(
    tmp_path: Path, fixture_catalogue: sqlite3.Connection
) -> None:
    directory = _place(tmp_path / "root")
    written = build_catalog(directory, _registry_of(fixture_catalogue, list(PLACED)))
    assert written == _catalogue(directory)
    with _connect(written) as db:
        assert _schema(db) == _pinned_schema()


def test_with_the_registry_each_row_is_the_store_s_and_the_registry_s(
    tmp_path: Path, fixture_catalogue: sqlite3.Connection
) -> None:
    """Every column a Store carries is the Store's, every other the registry's; `selection`,
    `counts`, `ld_resources` and `catalog_meta` are the registry's as given. An Analysis whose
    label is its Source Label (`label_from_source`) is labelled so."""
    directory = _place(tmp_path / "root")
    registry = _registry_of(fixture_catalogue, list(PLACED))
    written = build_catalog(directory, registry)
    with _connect(written, mode="rw") as db:  # the check is an INSERT, though it writes nothing
        db.execute("INSERT INTO analysis_search(analysis_search) VALUES ('integrity-check')")
    with _connect(written) as db:
        stores = _rows(db, "SELECT * FROM stores ORDER BY store_id")
        analyses = _rows(db, "SELECT * FROM analyses ORDER BY rowid")
        assert _rows(db, "SELECT * FROM selection ORDER BY rowid") == registry["selection"]
        assert _rows(db, "SELECT * FROM counts ORDER BY rowid") == registry["counts"]
        assert _rows(db, "SELECT * FROM ld_resources ORDER BY ld_id") == registry["ld_resources"]
        assert {row["key"]: row["value"] for row in _rows(db, "SELECT * FROM catalog_meta")} == (
            registry["catalog_meta"]
        )
    assert stores == [
        {"store_id": store_id, **registry["stores"][store_id], **STORE_ROWS[store_id]}
        for store_id in PLACED
    ]
    # The registry's, not the manifest's (1196, GRCh38): `catalog.sql`'s rows say so.
    assert (stores[2]["n_associations"], stores[2]["reference_assembly"]) == (60, None)
    expected = []
    for id_, own in ANALYSIS_ROWS.items():
        given = registry["analyses"][id_]
        store_id, analysis_id = id_.split(":")
        row = {
            "id": id_, "store_id": store_id, "analysis_id": analysis_id, **given,
            **{column: own.get(column) for column in STORE_ANALYSIS_COLUMNS},
        }  # fmt: skip
        expected.append(row)
    expected[3]["analysis_label"] = "Expression of A"  # OGS-90003:a, label_from_source = 1
    assert [{key: row[key] for key in sorted(row)} for row in analyses] == [
        {key: row[key] for key in sorted(row)} for row in expected
    ]


def test_with_the_registry_an_ld_resource_s_access_posture_is_the_registry_s(
    tmp_path: Path, fixture_catalogue: sqlite3.Connection
) -> None:
    """`ld_resources.access_posture` is the registry's as given, and NULL where the registry
    gives NULL: nothing infers it (opengwas/ogquery#66)."""
    directory = _place(tmp_path / "root")
    registry = _registry_of(fixture_catalogue, list(PLACED))
    rows = [dict(row) for row in registry["ld_resources"]]
    rows[0]["access_posture"] = "public"
    rows[2]["access_posture"] = "a posture no reader knows"
    for row in rows[1:2] + rows[3:]:
        row["access_posture"] = None
    registry["ld_resources"] = rows
    with _connect(build_catalog(directory, registry)) as db:
        written = _rows(db, "SELECT ld_id, access_posture FROM ld_resources ORDER BY ld_id")
    assert written == [
        {"ld_id": "OGL-90001", "access_posture": "public"},
        {"ld_id": "OGL-90002", "access_posture": None},
        {"ld_id": "OGL-90003", "access_posture": "a posture no reader knows"},
        *({"ld_id": f"OGL-9000{n}", "access_posture": None} for n in range(4, 10)),
    ]


def test_a_registry_ld_resource_without_access_posture_is_refused(
    tmp_path: Path, fixture_catalogue: sqlite3.Connection
) -> None:
    """A registry row must give every `ld_resources` column, `access_posture` too: one that
    leaves it out is refused, not filled with NULL (opengwas/ogquery#66)."""
    directory = _place(tmp_path / "root")
    registry = _registry_of(fixture_catalogue, list(PLACED))
    rows = [dict(row) for row in registry["ld_resources"]]
    rows[0] = {key: value for key, value in rows[0].items() if key != "access_posture"}
    registry["ld_resources"] = rows
    with pytest.raises(CatalogRefusal, match=r"ld_resources row .*\['access_posture'\] missing"):
        build_catalog(directory, registry)
    assert not (directory / "catalog" / "current" / "catalog.sqlite").exists()


def test_a_registry_that_misses_an_analysis_is_refused(
    tmp_path: Path, fixture_catalogue: sqlite3.Connection
) -> None:
    directory = _place(tmp_path / "root")
    registry = _registry_of(fixture_catalogue, list(PLACED))
    del registry["analyses"]["OGS-90002:trait_b"]
    with pytest.raises(CatalogRefusal, match="OGS-90002:trait_b"):
        build_catalog(directory, registry)
    assert not (directory / "catalog").exists()


def test_an_analysis_with_no_id_is_refused_naming_its_store_and_line(tmp_path: Path) -> None:
    directory = _place(tmp_path / "root")
    table = directory / "OGS-90002" / "store.opengwasdb" / "analyses.tsv"
    lines = table.read_text(encoding="utf-8").splitlines(keepends=True)
    cells = lines[2].split("\t")
    cells[1] = " "
    lines[2] = "\t".join(cells)
    table.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(CatalogRefusal, match=r"OGS-90002.*line 3.*analysis_id"):
        build_catalog(directory)
    assert not (directory / "catalog").exists()


def test_the_registry_s_stores_alone_are_catalogued(
    tmp_path: Path, fixture_catalogue: sqlite3.Connection
) -> None:
    """A Store under DIR the registry does not list (an excluded one) is left out; one it lists
    that DIR does not hold is refused."""
    directory = _place(tmp_path / "root")
    with _connect(build_catalog(directory, _registry_of(fixture_catalogue, ["OGS-90002"]))) as db:
        assert _rows(db, "SELECT store_id FROM stores") == [{"store_id": "OGS-90002"}]
    shutil.rmtree(directory / "OGS-90002")
    with pytest.raises(CatalogRefusal, match="OGS-90002"):
        build_catalog(directory, _registry_of(fixture_catalogue, list(PLACED)))


# -- without the registry ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The placed Stores and the LD Test Store, built with no registry input."""
    directory = _place(
        tmp_path_factory.mktemp("built"), ld={"ld/test-EUR.store": LD_TEST_STORE}
    )
    build_catalog(directory)
    return directory


def test_without_the_registry_the_ddl_differs_by_the_three_relaxed_not_nulls(
    built: Path,
) -> None:
    pinned = _pinned_schema()
    with _connect(_catalogue(built)) as db:
        schema = _schema(db)
    assert [row["name"] for row in schema] == [row["name"] for row in pinned]
    for row, expected in zip(schema, pinned, strict=True):
        if row["name"] != "analyses":
            assert row == expected
            continue
        assert row["sql"] == RELAXED_ANALYSES
        assert expected["sql"].count("NOT NULL") == RELAXED_ANALYSES.count("NOT NULL") + 3


def test_without_the_registry_every_store_column_is_the_store_s_and_the_rest_null(
    built: Path,
) -> None:
    with _connect(_catalogue(built)) as db:
        stores = _rows(db, "SELECT * FROM stores ORDER BY store_id")
        analyses = _rows(db, "SELECT * FROM analyses ORDER BY rowid")
        assert _rows(db, "SELECT * FROM selection") == []
        assert _rows(db, "SELECT * FROM counts") == []
        assert _rows(db, "SELECT key, value FROM catalog_meta WHERE key != 'built_at'") == [
            {"key": "registry", "value": "none"}
        ]
    assert stores == [
        {
            "store_id": store_id, **dict.fromkeys(REGISTRY_STORE_COLUMNS),
            **STORE_ROWS[store_id], **MANIFEST_ROWS[store_id],
        }
        for store_id in PLACED
    ]  # fmt: skip
    assert [row["id"] for row in analyses] == list(ANALYSIS_ROWS)
    for row in analyses:
        own = ANALYSIS_ROWS[row["id"]]
        assert {column: row[column] for column in STORE_ANALYSIS_COLUMNS} == {
            column: own.get(column) for column in STORE_ANALYSIS_COLUMNS
        }
        assert {column: row[column] for column in REGISTRY_ANALYSIS_COLUMNS} == {
            **dict.fromkeys(REGISTRY_ANALYSIS_COLUMNS), "listed": 1
        }


def test_without_the_registry_an_ld_store_is_a_row_keyed_by_its_label(built: Path) -> None:
    with _connect(_catalogue(built)) as db:
        (row,) = _rows(db, "SELECT * FROM ld_resources")
    given = {key: value for key, value in row.items() if value is not None}
    assert given == {
        "ld_id": "ld/test-EUR", "label": "ld/test-EUR", "kind": "ld_store", "ancestry": "EUR",
        "location": str(built / "ld" / "test-EUR.store"), "near_bp": 3000000,
        "far_bp": 10000000, "t_far": 0.027421052631578947, "t_partner": 0.01,
    }  # fmt: skip


def test_a_store_whose_manifest_names_another_id_is_refused(tmp_path: Path) -> None:
    directory = _place(tmp_path / "root", own_ids=False)
    with pytest.raises(CatalogRefusal, match="OGS-90001"):
        build_catalog(directory)


# -- where it writes ---------------------------------------------------------------------------


def test_a_rebuild_replaces_the_catalogue(tmp_path: Path) -> None:
    directory = _place(tmp_path / "root")
    first = build_catalog(directory)
    inode = first.stat().st_ino
    shutil.rmtree(directory / "OGS-90003")
    second = build_catalog(directory)
    assert second == first
    assert second.stat().st_ino != inode
    assert list(second.parent.iterdir()) == [second]
    with Catalog(str(directory)) as catalog:
        assert [row["id"] for row in catalog.resources()] == ["OGS-90001", "OGS-90002"]


@pytest.mark.skipif(WINDOWS, reason="a symbolic link needs a privilege on Windows")
def test_a_symlinked_current_is_refused_naming_build_catalog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = _place(tmp_path / "root")
    version = directory / "catalog" / "versions" / "v1"
    version.mkdir(parents=True)
    (version / "catalog.sqlite").write_bytes(b"the registry's")
    (directory / "catalog" / "current").symlink_to("versions/v1", target_is_directory=True)
    with pytest.raises(CatalogRefusal, match="build_catalog"):
        build_catalog(directory)
    assert main(["catalog", "build", str(directory)]) == REFUSED
    err = capsys.readouterr().err
    assert "build_catalog" in err
    assert err.count("\n") == 1
    assert (version / "catalog.sqlite").read_bytes() == b"the registry's"
    assert os.listdir(version) == ["catalog.sqlite"]


# -- the command line, and #52's reader on what it built --------------------------------------

STORES_HEADER = (
    "id\tkind\tlabel\tstatus\tancestry\tlayout\tn\tcompletion_state\thas_hm3\thas_rho\t"
    "location\treason"
)
ANALYSES_HEADER = (
    "id\tstore_id\tanalysis_id\tanalysis_label\ttrait_ontology_id\ttrait_ontology_label\t"
    "ancestry\tsample_size\tn_cases\tn_controls\tstored_effect_scale\tconsortium\tfirst_author\t"
    "publication_pmid\teffect_unit\teffect_type\teffect_exposure\teffect_exposure_unit\t"
    "effect_derivation"
)


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> list[str]:
    assert main(list(argv)) == ANSWERED
    out = capsys.readouterr()
    assert out.err == ""
    return out.out.splitlines()


def test_catalog_build_prints_what_it_built(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = _place(tmp_path / "root", ld={"ld/test-EUR.store": LD_TEST_STORE})
    record = json.loads(
        "\n".join(_run(capsys, "catalog", "build", str(directory), "--format", "json"))
    )
    assert record["path"] == str(_catalogue(directory))
    assert (record["n_stores"], record["n_analyses"], record["n_ld_resources"]) == (3, 5, 1)
    assert record["version"] is None
    assert record["registry_commit"] is None


def test_root_on_the_built_directory_answers_stores(
    capsys: pytest.CaptureFixture[str], built: Path
) -> None:
    assert _run(capsys, "stores", "--root", str(built)) == [
        STORES_HEADER,
        f"OGS-90001\tgwas\tNA\tNA\tNA\tdense\t1\tobserved_only\tNA\tNA\t"
        f"{built}/OGS-90001/store.opengwasdb\tNA",
        f"OGS-90002\tgwas\tNA\tNA\tNA\thybrid\t2\treference_completed\tNA\tNA\t"
        f"{built}/OGS-90002/store.opengwasdb\tNA",
        f"OGS-90003\tgwas\tNA\tNA\tNA\tragged\t2\tobserved_only\tNA\tNA\t"
        f"{built}/OGS-90003/store.opengwasdb\tNA",
        "ld/test-EUR\tld_store\tld/test-EUR\tNA\tEUR\tNA\tNA\tNA\tNA\tNA\t"
        f"{built / 'ld' / 'test-EUR.store'}\tNA",
    ]


def test_root_on_the_built_directory_answers_analyses_text(
    capsys: pytest.CaptureFixture[str], built: Path
) -> None:
    assert _run(capsys, "analyses", "trait", "--root", str(built)) == [
        ANALYSES_HEADER,
        "OGS-90002:trait_a\tOGS-90002\ttrait_a\tTrait A\tNA\tNA\tNA\t1000\tNA\tNA\tsd\tNA\tNA\tNA"
        "\tNA\tNA\tNA\tNA\tNA",
        "OGS-90002:trait_b\tOGS-90002\ttrait_b\tTrait B\tNA\tNA\tNA\t1000\tNA\tNA\tsd\tNA\tNA\tNA"
        "\tNA\tNA\tNA\tNA\tNA",
    ]


def test_root_on_the_built_directory_answers_an_id(
    capsys: pytest.CaptureFixture[str], built: Path
) -> None:
    record = json.loads(
        "\n".join(_run(capsys, "info", "-s", "OGS-90002", "--root", str(built), "--format", "json"))
    )
    assert record["store_id"] == "OGS-90002"
    assert record["primary_layout"] == "hybrid"
    assert record["catalog"]["store_id"] == "OGS-90002"
    assert record["catalog"]["status"] is None


def _keys() -> list[str]:
    with ogquery.ld.open(str(LD_TEST_STORE)) as store:
        return list(store.variants_in("22", 1, 3_000_000_000).alid.tolist()[:3])


def test_ancestry_picks_the_only_ld_store_for_it(
    capsys: pytest.CaptureFixture[str], built: Path
) -> None:
    keys = _keys()
    assert main(["ld", "--root", str(built), "--ancestry", "EUR", *keys]) == ANSWERED
    by_ancestry = capsys.readouterr()
    assert main(["ld", "-s", str(LD_TEST_STORE), *keys]) == ANSWERED
    by_path = capsys.readouterr()
    assert (by_ancestry.out, by_ancestry.err) == (by_path.out, by_path.err)
    assert len(by_ancestry.out.splitlines()) == 4
    with Catalog(str(built)) as catalog:
        assert catalog.ld_store_for("EUR") == "ld/test-EUR"
        with pytest.raises(CatalogRefusal, match="AFR"):
            catalog.ld_store_for("AFR")


def test_an_ld_store_is_named_by_its_label(
    capsys: pytest.CaptureFixture[str], built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the registry, `-s LABEL` names the LD Store with that label (decision 11), where
    LABEL is no path."""
    monkeypatch.chdir(built.parent)
    keys = _keys()
    assert main(["ld", "--root", str(built), "-s", "ld/test-EUR", *keys]) == ANSWERED
    by_label = capsys.readouterr()
    assert main(["ld", "-s", str(LD_TEST_STORE), *keys]) == ANSWERED
    by_path = capsys.readouterr()
    assert (by_label.out, by_label.err) == (by_path.out, by_path.err)
    assert len(by_label.out.splitlines()) == 4
    # `variants`, which takes several Stores' `-s`, names an LD Store by its label too (#54)
    assert main(["variants", "--root", str(built), "-s", "ld/test-EUR", *keys]) == ANSWERED
    by_label = capsys.readouterr()
    assert main(["variants", "-s", str(LD_TEST_STORE), *keys]) == ANSWERED
    assert by_label.out == capsys.readouterr().out
    assert by_label.out.splitlines()[1:] == [f"{key}\ttrue" for key in keys]


def test_info_names_an_ld_store_by_its_label(
    capsys: pytest.CaptureFixture[str], built: Path
) -> None:
    """`Catalog.row` finds an LD Store by its label, as `Catalog.location` does, so `info -s
    LABEL` prints the catalogue's row."""
    with Catalog(str(built)) as catalog:
        assert catalog.row("ld/test-EUR")["location"] == catalog.location("ld/test-EUR")
    assert main(["info", "--root", str(built), "-s", "ld/test-EUR", "--format", "json"]) == ANSWERED
    assert json.loads(capsys.readouterr().out)["catalog"]["ld_id"] == "ld/test-EUR"


@pytest.mark.genotype
def test_ancestry_passes_over_a_genotype_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The LD Store and the Genotype Store are both EUR, and a Genotype Store is no candidate:
    `--ancestry EUR` is the LD Store, as the registry's rule picks an `ld_store`."""
    import genotype_answers  # tests/ld's: a copy beside the inputs it pins

    directory = _place(tmp_path / "root", ld={"ld/test-EUR.store": LD_TEST_STORE})
    genotype_answers.place(directory / "genotypes")
    build_catalog(directory)
    with Catalog(str(directory)) as catalog:
        kinds = {row["id"]: row["kind"] for row in catalog.resources()}
        assert catalog.ld_store_for("EUR") == "ld/test-EUR"
    assert kinds["genotypes/genotype-store"] == "genotype_store"
    keys = _keys()
    assert main(["ld", "--root", str(directory), "--ancestry", "EUR", *keys]) == ANSWERED
    by_ancestry = capsys.readouterr()
    assert main(["ld", "-s", str(LD_TEST_STORE), *keys]) == ANSWERED
    assert by_ancestry.out == capsys.readouterr().out


def test_two_ld_stores_with_one_name_build_and_ancestry_refuses_naming_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As the published EUR LD Store and Genotype Store share `hgdp1kgp-v2-EUR-k10.store`: each
    is labelled by its path under DIR. Two EUR LD Stores leave `--ancestry EUR` to `-s`."""
    directory = _place(
        tmp_path / "root",
        ld={"a/test-EUR.store": LD_TEST_STORE, "b/test-EUR.store": LD_TEST_STORE},
    )
    build_catalog(directory)
    with Catalog(str(directory)) as catalog:
        assert [row["id"] for row in catalog.resources(kind="ld_store")] == [
            "a/test-EUR", "b/test-EUR",
        ]  # fmt: skip
    assert main(["ld", "--root", str(directory), "--ancestry", "EUR", *_keys()]) == REFUSED
    err = capsys.readouterr().err
    assert "a/test-EUR (ld_store" in err
    assert "b/test-EUR (ld_store" in err
    assert "-s" in err
    assert err.count("\n") == 1


# -- the Artifact Root (IEU hosts) -------------------------------------------------------------

#: Two published Stores, a Hybrid and a Dense one whose labels are their Source Labels, whose
#: Store Releases are those the Artifact Root's catalogue was built from.
PUBLISHED = ["OGS-00011", "OGS-00012"]


@pytest.mark.skipif(
    not (ARTIFACT_ROOT / "catalog" / "current" / "catalog.sqlite").is_file(),
    reason=f"an IEU-host test: reads the Artifact Root at {ARTIFACT_ROOT}, absent here",
)
def test_the_artifact_root_s_rows_are_reproduced(tmp_path: Path) -> None:
    """With the registry's values for two published Stores, the builder writes the Artifact
    Root catalogue's schema and its rows for them, whole."""
    directory = tmp_path / "root"
    for store_id in PUBLISHED:  # linked, not copied: a Store is gigabytes, and IEU hosts are Linux
        (directory / store_id).mkdir(parents=True)
        (directory / store_id / "store.opengwasdb").symlink_to(
            ARTIFACT_ROOT / store_id / "store.opengwasdb", target_is_directory=True
        )
    with _connect(ARTIFACT_ROOT / "catalog" / "current" / "catalog.sqlite") as published:
        registry = _registry_of(published, PUBLISHED)
        marks = ",".join("?" * len(PUBLISHED))
        want_stores = _rows(
            published, f"SELECT * FROM stores WHERE store_id IN ({marks}) ORDER BY store_id",
            *PUBLISHED,
        )  # fmt: skip
        want_analyses = _rows(
            published, f"SELECT * FROM analyses WHERE store_id IN ({marks}) ORDER BY rowid",
            *PUBLISHED,
        )  # fmt: skip
        want_schema = _schema(published)
    assert want_schema == _pinned_schema()
    with _connect(build_catalog(directory, registry)) as db:
        assert _schema(db) == want_schema
        stores = _rows(db, "SELECT * FROM stores ORDER BY store_id")
        analyses = _rows(db, "SELECT * FROM analyses ORDER BY rowid")
        assert _rows(db, "SELECT * FROM selection ORDER BY rowid") == registry["selection"]
    assert stores == want_stores
    assert len(analyses) == 3317 + 1669
    assert analyses == want_analyses
    with Catalog(str(directory)) as built_, Catalog(str(ARTIFACT_ROOT)) as artifact:
        for store_id in PUBLISHED:
            ours = {row["id"] for row in built_.analyses("hemoglobin", store=store_id)}
            theirs = {row["id"] for row in artifact.analyses("hemoglobin", store=store_id)}
            assert ours == theirs


def test_effect_labels_reach_the_catalogue_and_both_listings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An Analysis's labels, as its Store's `analyses.tsv` holds them; blank is not known, and
    an Analysis with a label is listed as any other (opengwasdb ADR 0128)."""
    root = _place(tmp_path / "root")
    table = root / "OGS-90002" / "store.opengwasdb" / "analyses.tsv"
    header, first, *rest = table.read_text(encoding="utf-8").splitlines()
    labels = ("effect_unit", "effect_type", "effect_exposure", "effect_exposure_unit",
              "effect_derivation")  # fmt: skip
    given = ("", "interaction", "current smoking", "yes or no", "mtag")
    assert not set(labels) & set(header.split("\t")), "fixture: a Store without the columns"
    table.write_text("\n".join([
        "\t".join([header, *labels]), "\t".join([first, *given]),
        *("\t".join([row, *[""] * len(labels)]) for row in rest), "",
    ]), encoding="utf-8")  # fmt: skip
    build_catalog(root)
    for where in (("-s", "OGS-90002", "--root", str(root)), ("-s", str(table.parent))):
        lines = _run(capsys, "analyses", *where, "--format", "tsv")
        assert lines[0] == ANALYSES_HEADER
        assert [line.split("\t")[-5:] for line in lines[1:]] == [
            ["NA", *given[1:]], ["NA"] * 5], where  # fmt: skip
