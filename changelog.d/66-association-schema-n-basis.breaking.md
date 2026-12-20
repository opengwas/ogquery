**The command line's association schema adds `n_basis` after `n`, so every GWAS verb's header
changes: `lookup`, `phewas`, `gwas`, `region`, `cis` and `top-hits`** (opengwas/ogquery#66,
ADR 0005 decision 18 as amended, decision 29, ADR 0006). The schema is now
`store_id, analysis_id, analysis_label, rsid, chromosome, position, cpra, ref, alt, z, se, beta,
p, log10_p, eaf, n, n_basis, r2_pred, effective_n, association_status`, and `top-hits` adds
`lead_cpra, r_with_lead, n_in_clump, ld_store` after it as before. On a Dense or Hybrid Store
that keeps per-variant N, `n` is that N and `n_basis` says where it came from: `stored`,
`fallback` (a `variant_level` row with no stored N, which prints the Analysis's `sample_size`)
or `analysis_level`; a non-whole `sample_size` prints as the number it is. `n_basis` is NA on a
Ragged Store, whose `n` plane is unchanged, and on a Store that keeps no per-variant N, where
`n` is NA as before. opengwasdb's `query-*` commands print through `ogquery.render`, so their
headers gain the column too. A script that reads columns by position must read them by name;
`clump` reads by name, so `top-hits --unclumped | clump -` is unchanged.
