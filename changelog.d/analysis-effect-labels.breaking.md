- **`ogquery analyses` says what each effect means.** Five columns follow `publication_pmid`:
  `effect_unit`, `effect_type`, `effect_exposure`, `effect_exposure_unit` and `effect_derivation`
  (opengwasdb ADR 0128). NA means not known, never `additive`. `ogquery catalog build` carries
  them from each Store's `analyses.tsv`; a Store or catalogue without them reads as before, with
  NA. No query leaves an Analysis out for its labels.
