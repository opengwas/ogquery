- **Public names for a clump caller** (opengwas/ogquery#40, opengwasdb ADR 0106): `ogquery.clumped_top_hits`
  exports the lead markers `ABSENT` (-1), `IMPUTED` (-2), `AMBIGUOUS` (-3) and `NOT_CLUMPED`
  (-4) with `CLUMP_MARKERS`, their names as opengwasdb and ogdb-api write them. `ReleaseForm`
  (`ogquery.ld.format`) carries a release id and key form to `LDStore.clump(release=)` when no
  `StoreRelease` is open; an opened `StoreRelease` is already accepted there.
