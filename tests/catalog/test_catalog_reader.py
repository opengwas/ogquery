"""`ogquery.catalog.reader.Catalog` against the test catalogue, with and without the registry's
tables (ADR 0005, decisions 4, 10-12 and the amendment; opengwas/ogquery#52).

Every expected value is a literal read off `catalog.sql`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from catalog_fixture import LD_TEST_STORE

from ogquery.catalog import CatalogRefusal, is_catalog_id
from ogquery.catalog.reader import Catalog


def _ids(rows: list[dict[str, object]]) -> list[object]:
    return [row["id"] for row in rows]


def test_an_id_is_ogs_or_ogl_and_digits() -> None:
    assert is_catalog_id("OGS-00009")
    assert is_catalog_id("OGL-00001")
    assert not is_catalog_id("ogs-00009")
    assert not is_catalog_id("OGS-00009/store.opengwasdb")
    assert not is_catalog_id("/data/OGS-00009")


def test_an_ogs_id_names_its_directory_under_the_root(root: Path, bare_root: Path) -> None:
    for where in (root, bare_root):
        with Catalog(str(where)) as catalog:
            assert catalog.path == f"{where}/catalog/current/catalog.sqlite"
            assert catalog.location("OGS-90001") == f"{where}/OGS-90001/store.opengwasdb"


def test_an_excluded_store_is_still_named_by_its_id(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert catalog.location("OGS-90004") == f"{root}/OGS-90004/store.opengwasdb"


def test_an_ogl_id_names_its_ld_resource_s_location(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert catalog.location("OGL-90001") == str(LD_TEST_STORE)
        assert catalog.location("OGL-90003") == "/stores/ld/test-AMR-1.store"


@pytest.mark.parametrize("store_id", ["OGS-99999", "OGL-99999"])
def test_an_id_the_catalogue_does_not_hold_is_refused_by_name(root: Path, store_id: str) -> None:
    with Catalog(str(root)) as catalog, pytest.raises(CatalogRefusal, match=store_id) as caught:
        catalog.location(store_id)
    assert "ogquery stores --all" in str(caught.value)


def test_without_the_registry_no_ogl_id_is_held(bare_root: Path) -> None:
    with Catalog(str(bare_root)) as catalog, pytest.raises(CatalogRefusal, match="OGL-90001"):
        catalog.location("OGL-90001")


def test_a_root_with_no_catalogue_is_refused_naming_the_file(tmp_path: Path) -> None:
    with pytest.raises(CatalogRefusal, match=r"no catalogue at .*catalog/current/catalog\.sqlite"):
        Catalog(str(tmp_path))


def test_an_http_root_is_refused_until_it_is_read(root: Path) -> None:
    with pytest.raises(CatalogRefusal, match="https://example.org/root"):
        Catalog("https://example.org/root")


@pytest.mark.parametrize(
    ("ancestry", "ld_id"),
    [("EUR", "OGL-90001"), ("SAS", "OGL-90006")],  # the one served; the default over two served
)
def test_ancestry_picks_the_default_or_else_the_one_served_ld_store(
    root: Path, ancestry: str, ld_id: str
) -> None:
    with Catalog(str(root)) as catalog:
        assert catalog.ld_store_for(ancestry) == ld_id


@pytest.mark.parametrize(
    ("ancestry", "named"),
    [
        ("AMR", ["OGL-90003", "OGL-90004"]),  # two served
        ("EAS", ["OGL-90005"]),  # none served: a built Genotype Store
        ("AFR", ["OGL-90002"]),  # none served: a retired one
        ("XYZ", []),  # none at all
    ],
)
def test_ancestry_with_none_or_several_served_is_refused_naming_the_candidates_and_s(
    root: Path, ancestry: str, named: list[str]
) -> None:
    with Catalog(str(root)) as catalog, pytest.raises(CatalogRefusal) as caught:
        catalog.ld_store_for(ancestry)
    message = str(caught.value)
    assert ancestry in message
    assert "-s" in message
    for ld_id in named:
        assert ld_id in message
    assert "OGL-90009" not in message, "an ld_panel is no candidate"


def test_without_the_registry_ancestry_finds_no_ld_store(bare_root: Path) -> None:
    with Catalog(str(bare_root)) as catalog, pytest.raises(CatalogRefusal, match="-s"):
        catalog.ld_store_for("EUR")


def test_resources_hide_excluded_and_retired_unless_all(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert _ids(catalog.resources()) == [
            "OGS-90001", "OGS-90002", "OGS-90003", "OGL-90001", "OGL-90003", "OGL-90004",
            "OGL-90005", "OGL-90006", "OGL-90007", "OGL-90008", "OGL-90009",
        ]  # fmt: skip
        every = catalog.resources(every=True)
        assert _ids(every)[:4] == ["OGS-90001", "OGS-90002", "OGS-90003", "OGS-90004"]
        assert "OGL-90002" in _ids(every)
        excluded = every[3]
        assert excluded["status"] == "excluded"
        assert excluded["reason"] == "Trial Store Release"
        assert excluded["location"] == f"{root}/OGS-90004/store.opengwasdb"


def test_resources_filter_by_kind_ancestry_and_status(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert _ids(catalog.resources(kind="gwas")) == ["OGS-90001", "OGS-90002", "OGS-90003"]
        assert _ids(catalog.resources(kind="ld_panel")) == ["OGL-90009"]
        assert _ids(catalog.resources(ancestry="AFR")) == ["OGS-90002"]
        assert _ids(catalog.resources(ancestry="AFR", every=True)) == ["OGS-90002", "OGL-90002"]
        assert _ids(catalog.resources(status="placeholder")) == ["OGS-90003"]
        assert _ids(catalog.resources(kind="ld_store", status="served", ancestry="SAS")) == [
            "OGL-90006", "OGL-90007",
        ]  # fmt: skip


def test_a_gwas_store_s_row(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert catalog.resources(kind="gwas")[1] == {
            "id": "OGS-90002", "kind": "gwas", "label": "completed-hybrid", "status": "listed",
            "ancestry": "AFR,META", "layout": "hybrid", "n": 2,
            "completion_state": "reference_completed", "has_hm3": True, "has_rho": True,
            "location": f"{root}/OGS-90002/store.opengwasdb",
            "reason": "Release Status is validated, Access Posture is public",
        }  # fmt: skip


def test_without_the_registry_the_registry_s_columns_are_none_and_nothing_is_hidden(
    bare_root: Path,
) -> None:
    with Catalog(str(bare_root)) as catalog:
        rows = catalog.resources()
        assert rows == catalog.resources(every=True)
        assert _ids(rows) == ["OGS-90001", "OGS-90002", "OGS-90003"]
        assert rows[0] == {
            "id": "OGS-90001", "kind": "gwas", "label": None, "status": None,
            "ancestry": "EUR", "layout": "dense", "n": 1, "completion_state": "observed_only",
            "has_hm3": False, "has_rho": None,
            "location": f"{bare_root}/OGS-90001/store.opengwasdb", "reason": None,
        }  # fmt: skip


def test_the_summary(root: Path, bare_root: Path) -> None:
    with Catalog(str(root)) as catalog:
        summary = catalog.summary()
    assert summary == {
        "version": "fixture0000000001",
        "built_at": "2026-12-08T08:20:08.568631+00:00",
        "registry_commit": "590b89a93802e1e9faebde113126ba33395026a0",
        "builder_version": "1",
        "path": f"{root}/catalog/current/catalog.sqlite",
        "n_stores": 3,
        "n_analyses": 5,
        "n_ld_resources": 9,
        "counts": {
            "store": {"OGS-90001": 1, "OGS-90002": 2, "OGS-90003": 2},
            "ancestry": {"NA": 0, "AFR": 1, "EUR": 3, "META": 1},
        },
    }
    with Catalog(str(bare_root)) as catalog:
        bare = catalog.summary()
    assert bare["registry_commit"] is None
    assert bare["n_ld_resources"] is None


@pytest.mark.parametrize("where", ["root", "bare_root"])
def test_analyses_search_the_full_text_index(where: str, request: pytest.FixtureRequest) -> None:
    with Catalog(str(request.getfixturevalue(where))) as catalog:
        assert sorted(_ids(catalog.analyses("BMI"))) == ["OGS-90001:bmi_irn", "OGS-90003:b"]
        assert sorted(_ids(catalog.analyses("body mass"))) == [
            "OGS-90001:bmi_irn",
            "OGS-90002:trait_a",
        ]
        assert sorted(_ids(catalog.analyses("body-mass"))) == [
            "OGS-90001:bmi_irn",
            "OGS-90002:trait_a",
        ]
        assert _ids(catalog.analyses('"unbalanced')) == []
        assert len(catalog.analyses()) == 5


def test_analyses_filter_by_store_ancestry_and_trait(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert _ids(catalog.analyses(store="OGS-90002")) == [
            "OGS-90002:trait_a",
            "OGS-90002:trait_b",
        ]
        assert _ids(catalog.analyses(ancestry="META")) == ["OGS-90002:trait_b"]
        assert _ids(catalog.analyses(trait="body mass")) == [
            "OGS-90001:bmi_irn",
            "OGS-90002:trait_a",
        ]
        assert _ids(catalog.analyses(trait="EFO_0004340")) == ["OGS-90001:bmi_irn"]
        assert _ids(catalog.analyses("BMI", store="OGS-90003")) == ["OGS-90003:b"]


def test_an_analysis_row(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        assert catalog.analyses(store="OGS-90001") == [{
            "id": "OGS-90001:bmi_irn", "store_id": "OGS-90001", "analysis_id": "bmi_irn",
            "analysis_label": "Body mass index (BMI)", "trait_ontology_id": "EFO_0004340",
            "trait_ontology_label": "body mass index", "ancestry": "EUR", "sample_size": 450000,
            "n_cases": None, "n_controls": None, "stored_effect_scale": "sd",
            "consortium": "UKB", "first_author": "Smith", "publication_pmid": "12345",
        }]  # fmt: skip


@pytest.mark.parametrize("store", ["OGS-99999", "OGL-90001"])
def test_analyses_of_a_store_that_is_no_gwas_store_in_the_catalogue_are_refused(
    root: Path, store: str
) -> None:
    with Catalog(str(root)) as catalog, pytest.raises(CatalogRefusal, match=store):
        catalog.analyses(store=store)


def test_a_store_s_catalogue_row(root: Path) -> None:
    with Catalog(str(root)) as catalog:
        gwas = catalog.row("OGS-90001")
        assert gwas["label"] == "ranges-dense"
        assert gwas["status"] == "validated"
        assert gwas["decision"] == "listed"
        assert gwas["notes"] == "a note\nover two lines"
        assert catalog.row("OGS-90004") == {
            "store_id": "OGS-90004",
            "decision": "excluded",
            "reason": "Trial Store Release",
        }
        assert catalog.row("OGL-90006")["default"] == 1
        with pytest.raises(CatalogRefusal, match="OGS-99999"):
            catalog.row("OGS-99999")
