An imputed row's `effective_n` is the Analysis's `completion_reference_n` times its
`r2_pred`, where the completed release records that column (opengwas/opengwasdb#587). A
0.4.0 completion now scales an Analysis that keeps per-variant N to its largest stored N,
not its `sample_size`, and records it there. A recorded value that is blank, cut short or
not spelt as opengwasdb's writer spells it is refused by name, never replaced by
`sample_size` (`66-reference-n-refused-not-substituted`); a release without the column
reads `sample_size` as the reference N only where both rules give it
(`66-legacy-reference-n-evidence`, breaking).
