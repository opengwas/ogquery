- **Breaking for registry callers: `ogquery.catalog.build_catalog` now refuses a registry
  `ld_resources` row that has no `access_posture` key, so complete rows that v0.17.0 accepted
  are refused with `CatalogRefusal` (opengwas/ogquery#66; ADR 0005, the amendment).** A caller
  such as opengwasdb-stores' `build_catalog` must give `access_posture` in every row, as an
  explicit NULL (`None`) where the registry holds no value. The builder never fills a missing
  key. The builder now writes the `ld_resources` DDL that the Artifact Root's catalogue
  `97f1fcdd64f82b49` contains, which ends in a nullable `access_posture` TEXT column, and it
  copies each row's value exactly as given. Without the registry the column is NULL. Nothing
  infers a posture, and nothing in serving or selection reads it. `ogquery info` on an LD
  resource now shows the column. A catalogue written without the column still reads as before.
