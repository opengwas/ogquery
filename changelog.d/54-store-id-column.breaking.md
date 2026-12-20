`ogquery variants` (on a GWAS Store) and `ogquery rho` print `store_id` as their first column, so
every row says which Store answered it when several are asked; `rho --square`'s header is
`store_id, analysis_id, …`. A plain-absence miss line ends `store_id=<id>`, and its JSON object
carries `store_id` (ADR 0005, decisions 6 and 29; opengwas/ogquery#54).
