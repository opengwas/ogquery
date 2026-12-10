`ogquery variants`, `phewas`, `region`, `gwas`, `lookup`, `cis` and `rho` answer a GWAS Store (and
`variants` an LD Store) from the command line under the one association schema, with misses and
rsid aliases on stderr and exit 1 only when no identifier asked for is held (ADR 0005, decisions
3, 13-15, 18, 19 and 26; opengwas/ogquery#51). In the library, `phewas` takes several variants and
`analysis` several Analyses, each answer the single-item answers joined in the order asked.
`IndexedSubsetError` and `OverflowOnlyAnalysisError` now exit 3 with one stderr line.
