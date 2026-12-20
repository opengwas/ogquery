**A GWAS verb exits 3 with the reason on one stderr line, and nothing on stdout, where the
release's query refuses its declarations when it opens** (a `sample_size_scope` that is neither
`variant_level` nor `analysis_level`, or per-variant N declared where the layout keeps none)
**or a returned imputed row's Analysis records no usable reference N**
(`ogquery.associations.MissingSampleSize`); each exited 70, as a bug (opengwas/ogquery#66,
ADR 0005 decisions 27 and 28). `ogquery.cli.answers.query_of` refuses any `ValueError` from
opening the query, as it refused a 0.2 release with no Variant Table reader, naming the Store;
a `KeyError` or `OSError` there is still a bug.
