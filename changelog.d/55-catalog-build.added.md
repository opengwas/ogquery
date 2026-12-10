- **`ogquery catalog build DIR` builds the catalogue of the Stores under a directory, and
  `ogquery.catalog.build_catalog` is the builder opengwasdb-stores' `build_catalog` calls
  (opengwas/ogquery#55; ADR 0005, decisions 8, 10 and 11, and the amendment).** It finds the
  GWAS Stores at `DIR/<OGS-ID>/store.opengwasdb` and the LD Stores and Genotype Stores under
  `DIR`, and writes `DIR/catalog/current/catalog.sqlite`, replacing it atomically, so
  `--root DIR` reads it. It refuses a `DIR/catalog/current` that is a symbolic link: that root's
  catalogue is versioned by opengwasdb-stores. The DDL is the Artifact Root's verbatim. Given
  the registry's values, the builder reproduces the Artifact Root catalogue's rows for a Store,
  but for `stores.reference_assembly`, which it reads from the manifest. Without them, each
  registry column is NULL but `listed = 1`, three columns lose NOT NULL (`status`,
  `trait_class` and `label_from_source`), and each LD Store is keyed by its label (its
  directory's name less `.store`). On that catalogue `--ancestry` picks the only LD Store for
  the ancestry, and refuses where there are several, naming them.
