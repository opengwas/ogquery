-- A test catalogue in the Artifact Root's schema (ADR 0005, decisions 10-12; opengwas/ogquery#52).
--
-- The DDL is `sqlite3 /data/opengwasdb/stores-0.4.0/catalog/current/catalog.sqlite .schema`
-- (catalogue version 9d839832983a0a34, built 2026-12-08) verbatim, less the four shadow tables
-- FTS5 creates for itself. The rows are hand-written over contract-bundle releases
-- (tests/contract/releases/); `catalog_fixture.py` places each OGS ID's release under a root.
-- The registry's tables and columns are present here; `catalog_fixture.build(registry=False)`
-- drops them.

CREATE TABLE stores (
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
);
CREATE TABLE analyses (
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
    "outcome_type" TEXT CHECK (outcome_type IN ('binary', 'continuous')),
    "trait_class" TEXT NOT NULL CHECK (trait_class IN ('phenotype', 'molecular')),
    "ancestry_category" TEXT,
    "label_from_source" INTEGER NOT NULL CHECK (label_from_source IN (0, 1))
);
CREATE TABLE ld_resources (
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
    "default" INTEGER CHECK ("default" IN (1))
) WITHOUT ROWID;
CREATE TABLE selection (
    "store_id" TEXT PRIMARY KEY,
    "decision" TEXT NOT NULL CHECK (decision IN ('listed', 'placeholder', 'excluded', 'refused')),
    "reason" TEXT NOT NULL
);
CREATE TABLE catalog_meta (
    "key" TEXT PRIMARY KEY,
    "value" TEXT
);
CREATE TABLE counts (
    "dimension" TEXT NOT NULL,
    "value" TEXT,
    "n_analyses" INTEGER NOT NULL
);
CREATE INDEX analyses_by_store_id ON analyses (store_id, id) WHERE listed = 1;
CREATE INDEX analyses_by_analysis_label ON analyses (analysis_label, id) WHERE listed = 1;
CREATE INDEX analyses_by_trait_ontology_label ON analyses (trait_ontology_label, id) WHERE listed = 1;
CREATE INDEX analyses_by_assigned_ancestry ON analyses (assigned_ancestry, id) WHERE listed = 1;
CREATE INDEX analyses_by_tissue ON analyses (tissue, id) WHERE listed = 1;
CREATE INDEX analyses_by_stored_effect_scale ON analyses (stored_effect_scale, id) WHERE listed = 1;
CREATE INDEX analyses_by_sample_size ON analyses (sample_size, id) WHERE listed = 1;
CREATE INDEX analyses_by_ancestry_category ON analyses (ancestry_category, id) WHERE listed = 1;
CREATE INDEX analyses_by_outcome_type ON analyses (outcome_type, id) WHERE listed = 1;
CREATE INDEX analyses_by_trait_class ON analyses (trait_class, id) WHERE listed = 1;
CREATE INDEX analyses_by_id ON analyses (id) WHERE listed = 1;
CREATE INDEX analyses_by_region ON analyses (trait_chr, trait_bp, id) WHERE listed = 1;
CREATE INDEX counts_lookup ON counts (dimension, value);
CREATE INDEX analyses_browse_by_label ON analyses (analysis_label, id, store_id, ancestry_category, sample_size, trait_class, outcome_type, tissue) WHERE listed = 1;
CREATE INDEX analyses_browse_by_sample_size ON analyses (sample_size DESC, id DESC, store_id, analysis_label, ancestry_category, trait_class, outcome_type, tissue) WHERE listed = 1;
CREATE VIEW listed_analyses AS SELECT * FROM analyses WHERE listed = 1
/* listed_analyses(id,store_id,analysis_id,status,listed,analysis_label,source_label,source_analysis_id,trait_ontology_id,trait_ontology_label,trait_ontology_mapping_method,tissue,context,trait_chr,trait_bp,assigned_ancestry,ancestry_assignment_method,source_ancestry_label,sample_size_kind,sample_size_scope,sample_size,n_cases,n_controls,stored_effect_scale,original_effect_scale,original_sd,original_sd_method,maf_threshold,info_score_threshold,license,publication_doi,publication_pmid,consortium,first_author,outcome_type,trait_class,ancestry_category,label_from_source) */;
CREATE VIEW listed_search_content AS SELECT rowid AS analysis_rowid, analysis_label, trait_ontology_label, consortium, first_author, analysis_id, source_analysis_id FROM analyses WHERE listed = 1
/* listed_search_content(analysis_rowid,analysis_label,trait_ontology_label,consortium,first_author,analysis_id,source_analysis_id) */;
CREATE VIRTUAL TABLE analysis_search USING fts5(analysis_label, trait_ontology_label, consortium, first_author, analysis_id, source_analysis_id, content='listed_search_content', content_rowid='analysis_rowid')
/* analysis_search(analysis_label,trait_ontology_label,consortium,first_author,analysis_id,source_analysis_id) */;

-- Rows.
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
     'ragged', 'observed_only', 'GRCh38', 'cis', 2, 50, 60, 471040, 0, 0, NULL, '0.3.0',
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

INSERT INTO analysis_search(analysis_search) VALUES ('rebuild');
