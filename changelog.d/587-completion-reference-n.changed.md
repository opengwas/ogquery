An imputed row's `effective_n` is the Analysis's `completion_reference_n` times its
`r2_pred` where the completed release records that column as a positive number, and its
`sample_size` times the score otherwise (opengwas/opengwasdb#587). A 0.4.0 completion now
scales an Analysis that keeps per-variant N to its largest stored N, not its
`sample_size`, and records it there; a release without the column reads as before.
