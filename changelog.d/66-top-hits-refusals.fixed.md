**`ogquery top-hits` exits 2 with the reason on one stderr line, and nothing on stdout, where
the release's query refuses its declarations when it opens** (a `sample_size_scope` that is
neither `variant_level` nor `analysis_level`, or per-variant N declared where the layout
keeps none) **or a returned imputed Top Hit's Analysis records no usable reference N**
(`MissingSampleSize`), plain and `--clump` alike; each raised a traceback
(opengwas/ogquery#66, ADR 0005). A `KeyError` or `OSError` there is still not translated.
