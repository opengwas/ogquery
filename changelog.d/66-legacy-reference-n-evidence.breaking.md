**A completed release that records no `completion_reference_n` states an imputed row's
`effective_n` from `sample_size` only where that is the reference N under either rule**:
where the release keeps no per-variant N at all, or where the Analysis is
`sample_size_scope=analysis_level`, which stores none (opengwas/ogquery#66,
opengwas/opengwasdb#579, #587). A `variant_level` Analysis's reference N changed with the
14 December 2026 ruling (largest stored N, not `sample_size`), and a missing column alone
does not say which rule its completion applied, so its imputed rows are refused by name
(`MissingSampleSize`, naming the scope and the missing column) rather than given its
`sample_size`.
