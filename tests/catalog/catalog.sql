-- A test catalogue's rows, in the Artifact Root's schema (ADR 0005, decisions 10-12;
-- opengwas/ogquery#52, #55).
--
-- The schema is the builder's, `ogquery.catalog.build`'s DDL (decision 10: one owner), which
-- `catalog_fixture.fill` creates before these rows and indexes after them. The rows are
-- hand-written over contract-bundle releases (tests/contract/releases/); `catalog_fixture.py`
-- places each OGS ID's release under a root. The registry's tables and columns are present
-- here; `catalog_fixture.build(registry=False)` drops them.

INSERT INTO catalog_meta VALUES
    ('version', 'fixture0000000001'),
    ('built_at', '2026-12-08T08:20:08.568631+00:00'),
    ('registry_commit', '590b89a93802e1e9faebde113126ba33395026a0'),
    ('builder_version', '1');

-- OGS-90001 is dense_ranges, OGS-90002 hybrid_completed, OGS-90003 ragged_observed (a
-- placeholder: superseded), and OGS-90004 is excluded, in `selection` alone.
INSERT INTO stores (store_id, label, description, status, superseded_by, access_posture, layout,
    completion_state, reference_assembly, association_coverage, n_analyses, n_variants,
    n_associations, store_bytes, has_hm3, has_rho, n_top_hits, format_version, opengwasdb_version,
    source_snapshot_id, accepted_at, validated_at, notes) VALUES
    ('OGS-90001', 'ranges-dense', 'Dense, one Analysis', 'validated', NULL, 'public', 'dense',
     'observed_only', 'GRCh38', 'gwas', 1, 100, 100, 286720, 0, NULL, NULL, '0.3.0', '0.33.0',
     NULL, NULL, '2026-12-01T00:00:00Z', 'a note
over two lines'),
    ('OGS-90002', 'completed-hybrid', 'Hybrid, two Analyses', 'validated', NULL, 'public',
     'hybrid', 'reference_completed', 'GRCh38', 'gwas', 2, 200, 400, 831488, 1, 1, NULL, '0.3.0',
     '0.33.0', NULL, NULL, '2026-12-01T00:00:00Z', NULL),
    ('OGS-90003', 'observed-ragged', 'Ragged, two Analyses', 'superseded', 'OGS-90001', 'public',
     'ragged', 'observed_only', NULL, 'cis', 2, 50, 60, 471040, 0, 0, NULL, '0.3.0',
     '0.33.0', NULL, NULL, NULL, NULL);

INSERT INTO selection VALUES
    ('OGS-90001', 'listed', 'Release Status is validated, Access Posture is public'),
    ('OGS-90002', 'listed', 'Release Status is validated, Access Posture is public'),
    ('OGS-90003', 'placeholder', 'Release Status is superseded or withdrawn'),
    ('OGS-90004', 'excluded', 'Trial Store Release');

INSERT INTO analyses (id, store_id, analysis_id, status, listed, analysis_label,
    trait_ontology_id, trait_ontology_label, assigned_ancestry, sample_size, n_cases, n_controls,
    stored_effect_scale, license, consortium, first_author, publication_pmid, outcome_type,
    trait_class, ancestry_category, label_from_source) VALUES
    ('OGS-90001:bmi_irn', 'OGS-90001', 'bmi_irn', 'validated', 1, 'Body mass index (BMI)',
     'EFO_0004340', 'body mass index', 'EUR', 450000, NULL, NULL, 'sd', 'CC-BY-4.0', 'UKB',
     'Smith', '12345', 'continuous', 'phenotype', 'EUR', 0),
    ('OGS-90002:trait_a', 'OGS-90002', 'trait_a', 'validated', 1, 'Trait A', NULL,
     'body mass index', 'AFR', 1000, 400, 600, 'log_or', NULL, NULL, NULL, NULL, 'binary',
     'phenotype', 'AFR', 0),
    ('OGS-90002:trait_b', 'OGS-90002', 'trait_b', 'validated', 1, 'Trait B', NULL,
     'height', NULL, 2000, NULL, NULL, 'sd', NULL, NULL, NULL, NULL, 'continuous', 'phenotype',
     'META', 0),
    ('OGS-90003:a', 'OGS-90003', 'a', 'superseded', 1, 'Expression of A', NULL, NULL, 'EUR', 30,
     NULL, NULL, 'sd', NULL, NULL, NULL, NULL, 'continuous', 'molecular', 'EUR', 0),
    ('OGS-90003:b', 'OGS-90003', 'b', 'superseded', 1, 'Expression of BMI', NULL, NULL, 'EUR',
     30, NULL, NULL, 'sd', NULL, NULL, NULL, NULL, 'continuous', 'molecular', 'EUR', 0);
-- OGS-90003:a's label is its Source Label: its release gives none (`label_from_source`).
UPDATE analyses SET source_label = 'Expression of A', label_from_source = 1
    WHERE id = 'OGS-90003:a';

-- EUR: one served ld_store (OGL-90001), beside a reference ld_store and an ld_panel.
-- AFR: one retired ld_store. AMR: two served ld_stores. EAS: one built genotype_store.
-- SAS: two served ld_stores, one of them marked the default.
INSERT INTO ld_resources (ld_id, label, kind, status, ancestry, representation, n, location,
    near_bp, far_bp, t_far, t_partner, licence, "default", notes) VALUES
    ('OGL-90001', 'test-EUR', 'ld_store', 'served', 'EUR', 'pairwise r (Near Band, Far Pairs)',
     100, '/stores/ld/test-EUR.store', 250000, 8000000, 0.1, 0.8, 'CC-BY-4.0', NULL, NULL),
    ('OGL-90002', 'test-AFR', 'ld_store', 'retired', 'AFR', 'pairwise r (Near Band, Far Pairs)',
     90, '/stores/ld/test-AFR.store', NULL, NULL, NULL, NULL, NULL, NULL,
     'Retired 2026-11-30: superseded by a Genotype Store'),
    ('OGL-90003', 'test-AMR-1', 'ld_store', 'served', 'AMR', 'pairwise r', 80,
     '/stores/ld/test-AMR-1.store', NULL, NULL, NULL, NULL, NULL, NULL, NULL),
    ('OGL-90004', 'test-AMR-2', 'ld_store', 'served', 'AMR', 'pairwise r', 81,
     '/stores/ld/test-AMR-2.store', NULL, NULL, NULL, NULL, NULL, NULL, NULL),
    ('OGL-90005', 'test-EAS', 'genotype_store', 'built', 'EAS', 'pgen + sidecar', 70,
     '/stores/ld/test-EAS.store', NULL, NULL, NULL, NULL, NULL, NULL, NULL),
    ('OGL-90006', 'test-SAS-default', 'ld_store', 'served', 'SAS', 'pairwise r', 60,
     '/stores/ld/test-SAS-1.store', NULL, NULL, NULL, NULL, NULL, 1, NULL),
    ('OGL-90007', 'test-SAS', 'ld_store', 'served', 'SAS', 'pairwise r', 61,
     '/stores/ld/test-SAS-2.store', NULL, NULL, NULL, NULL, NULL, NULL, NULL),
    ('OGL-90008', 'test-EUR (Partner Rows)', 'ld_store', 'reference', 'EUR', 'pairwise r', 100,
     '/stores/ld/test-EUR-partner.store', NULL, NULL, NULL, NULL, NULL, NULL, NULL),
    ('OGL-90009', 'test-panel-EUR', 'ld_panel', 'available', 'EUR', 'per-block eigendecomposition',
     50, '/reference/ld/EUR', NULL, NULL, NULL, NULL, NULL, NULL, NULL);

INSERT INTO counts VALUES
    ('store', 'OGS-90001', 1), ('store', 'OGS-90002', 2), ('store', 'OGS-90003', 2),
    ('ancestry', NULL, 0), ('ancestry', 'AFR', 1), ('ancestry', 'EUR', 3), ('ancestry', 'META', 1),
    ('tissue', '', 5);
