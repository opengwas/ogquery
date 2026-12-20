- **`ogquery.catalog.build_catalog` writes the Artifact Root catalogue's current
  `ld_resources` DDL, which ends in a nullable `access_posture` TEXT column, and copies a
  registry row's `access_posture` exactly as given (opengwas/ogquery#66; ADR 0005, the
  amendment).** Catalogue `97f1fcdd64f82b49` added the column; the builder omitted it and
  refused registry rows that gave it, so it could not reproduce the Artifact Root's schema.
  A registry `ld_resources` row must now give `access_posture`, NULL where it has none, and
  one that leaves it out is refused rather than filled. Without the registry the column is
  NULL. Nothing infers a posture, and nothing in serving or selection reads it. `ogquery info`
  on an LD resource now shows it. A catalogue written before the column still reads as before.
