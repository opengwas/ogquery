- **A Dense or Hybrid Store Release that keeps per-variant N returns `n` and `n_basis` on
  every result, empty ones included (opengwas/ogquery#66, ADR 0006).** A
  `sample_size_scope=variant_level` Analysis's row returns its stored N (`stored`), or its
  `sample_size` where none is stored (`fallback`). Any other Analysis's row returns its
  `sample_size` (`analysis_level`) and reads no N array, a Hybrid's Overflow plane
  included: its reader now reads the plane only for flagged Analyses' rows, and a Ragged
  release reads its plane as before. A missing `sample_size` is NaN. A
  Hybrid's Dense rows (its Dense Component's `n` grid) and Overflow rows (its `n` plane)
  follow the one rule. Resolved rows carry an `n_basis` column, and an `n` that is not a
  whole count is no longer truncated. `analysis` over several Analyses and `top_hits`
  over several (`analysis_ids`) derive them once, from the joined rows, as for one. Every
  GWAS verb of the command line prints them, a change to its header
  (`66-association-schema-n-basis`, breaking). A damaged release is refused, naming the fault, when it is opened:
  an `n` grid and scopes that disagree; a grid, plane or by-variant `n` copy that is absent
  or of the wrong shape or dtype; a grid whose `fill_value` is not `N_MISSING`; a Dense
  release declaring a Ragged-style `encoding.n`; a Ragged release declaring a Dense-style
  `encoding.n_grid`; a Hybrid declaring N in one component only, or in the wrong one; or, at 0.4.0, a Dense or Hybrid release with a
  `sample_size_scope` that is neither `variant_level` nor `analysis_level`, or a
  `variant_level` Analysis with no N declared. An `n` code of 0,
  which is no sample size, is refused when read, the Ragged plane's included. A release that declares no N answers as
  before, with no `n` key. `n` is never `effective_n`, which an imputed row states from its
  Analysis's reference N (`587-completion-reference-n`).
