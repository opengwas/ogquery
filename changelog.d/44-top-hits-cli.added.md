- **`ogquery top-hits RELEASE --analysis ID [--threshold T] [--clump] [--ld-store STORE] [--r2 R2] [--kb KB]`
  writes an Analysis's Top Hits as a TSV in genomic order: the key (`alid` or `cpra`, as the
  release spells it), `z`, `se`, `p` and `association_status`, the names `ogquery ld clump`
  reads. `--clump` adds `lead_<key>`, the signed `r`, `clump_status`, `source` (`stored` or
  `computed`) and `ld_store` (the LD Store's name, `r2` and `kb`). A Dense or Hybrid release's unstored threshold (a Ragged release scans), an
  unknown Analysis, an Analysis with no stored Clumps and no `--ld-store`, or a release or LD
  Store it cannot open or refuses exits 2 with the reason on stderr (opengwas/ogquery#44; ADR 0004). A Top Hit whose `p` is missing is written as `nan`, and
  `ogquery ld clump` refuses that line, naming it: such output does not feed `ld clump` unchanged.**
