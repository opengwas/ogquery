**`ogquery top-hits` writes `n` before `association_status` wherever the release keeps
per-variant N, and `n_basis` beside it for a Dense or Hybrid release, plain and `--clump`
alike: the TSV header changes for those releases** (opengwas/ogquery#66, ADR 0005 decision
29, ADR 0006). This includes an existing Ragged release with an `n` plane, whose header
was `<key>, z, se, p, association_status` and is now
`<key>, z, se, p, n, association_status`; a Dense or Hybrid release that keeps N writes
`<key>, z, se, p, n, n_basis, association_status`, and `--clump` adds its columns after
these as before. A script that reads columns by position must read them by name. A
release that keeps no per-variant N writes the header it wrote before, and every other
column's values are unchanged.
