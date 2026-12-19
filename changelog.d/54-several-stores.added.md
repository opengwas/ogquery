`ogquery phewas`, `region`, `variants`, `top-hits`, `analyses` and `cis` ask several GWAS Stores in
one call: `-s` can be repeated, and without it they ask every served GWAS Store in the catalogue,
in its order, refusing a call with neither, saying how to give one. `gwas`, `lookup`, `rho` and
`top-hits` with Analyses named ask each Analysis of the Store that holds it: one held by several
Stores is refused naming them, and `OGS-…:analysis_id` picks one, by the Store's catalogue ID or
its manifest's `store_id`; Rho across two Stores is refused. Each Store's rows print as it answers,
every row carries `store_id`, each Store's plain misses name it (`store_id=`), and a table is one
aligned table of at most 50 rows on a terminal across the call (`ogquery.render.RowStream`).
Without `-s`, a Store that cannot answer is skipped with one stderr line, before any Store is
asked: by its layout (`cis` on Dense or Hybrid, `rho` and `--subset` on Ragged) or for what it
lacks (a Rho Matrix for `rho`, stored Clumps for clumped `top-hits`); named with `-s`, it is
refused. `analyses` without `-s` lists in catalogue Store order. Progress (`OGS-00012 (3/15)`) goes
to stderr on a terminal. Exit 1 only when every identifier missed in every Store (ADR 0005,
decisions 5-7 and the amendment; opengwas/ogquery#54).
