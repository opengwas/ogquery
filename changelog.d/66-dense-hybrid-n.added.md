- **A Dense or Hybrid Store Release that keeps per-variant N returns `n` and `n_basis` on
  every result, empty ones included (opengwas/ogquery#66, ADR 0006).** A
  `sample_size_scope=variant_level` Analysis's row returns its stored N (`stored`), or its
  `sample_size` where none is stored (`fallback`). Any other Analysis's row returns its
  `sample_size` (`analysis_level`) and reads no N array, a Hybrid's Overflow plane
  included: its reader now reads the plane only for flagged Analyses' rows, and a Ragged
  release reads its plane as before. A missing `sample_size` is NaN. A
  Hybrid's Dense rows (its Dense Component's `n` grid) and Overflow rows (its `n` plane)
  follow the one rule. Resolved rows carry an `n_basis` column, and an `n` that is not a
  whole count is no longer truncated. A release whose `n` grid and scopes disagree, whose
  declared grid or plane is absent or the wrong shape, or a Hybrid declaring N in one
  component only, is refused naming the fault. A release that declares no N answers as
  before, with no `n` key. `effective_n` is unchanged.
