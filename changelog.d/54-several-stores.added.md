`ogquery phewas`, `region`, `variants`, `top-hits`, `analyses` and `cis` ask several GWAS Stores in
one call: `-s` can be repeated, and without it they ask every served GWAS Store in the catalogue,
in its order, refusing a call with neither, saying how to give one. `gwas`, `lookup`, `rho` and
`top-hits` with Analyses named ask each Analysis of the Store that holds it: one held by several
Stores is refused naming them, and `OGS-…:analysis_id` picks one; Rho across two Stores is
refused. Each Store's rows print as it answers, every row carries `store_id` (now the first column
of `variants` and `rho` too), each Store's plain misses name it (`store_id=`), and the 50-row
terminal table counts across the call (`ogquery.render.RowStream`). Without `-s`, a Store whose
layout cannot answer (`cis` on Dense or Hybrid, `rho`, `--subset` and clumped `top-hits` on
Ragged) is skipped with one stderr line; named with `-s`, it is refused. Progress
(`OGS-00012 (3/15)`) goes to stderr on a terminal. Exit 1 only when every identifier missed in
every Store (ADR 0005, decisions 5-7 and the amendment; opengwas/ogquery#54).
