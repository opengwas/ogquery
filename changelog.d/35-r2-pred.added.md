A 0.4.0 Reference-Completed component stores a `uint8` `r2_pred` score plane where 0.3.x stored the
`imputed` mask, and every read returns it as two new `float64` columns, `r2_pred` (`code / 254` on an
imputed row, NaN elsewhere) and `effective_n` (`sample_size × code / 254`, from the Analysis's recorded
`sample_size`; NaN elsewhere), on Dense, Ragged and Hybrid, for Analysis, by-variant, top-hit and
Indexed Variant Subset reads alike (opengwasdb#556, ogquery#35). A cell is imputed when its code is not
`R2_NONE` (255) and Z and SE are present; the `imputed` Association Status, panel EAF substitution and
Observed-Only filtering are unchanged, and the filter reads the sentinel without decoding.
`R2_NONE`, `R2_SCALE` and `decode_r2` live in `ogquery.encoding.plan` (255 decodes to NaN, never divided).
0.3.x Stores still read `imputed`. A 0.4.0 completed component carrying `imputed`, or carrying no
`r2_pred`, is refused on opening, and an imputed row of an Analysis with no positive `sample_size` is
refused by name (`MissingSampleSize`); the format version stays 0.4.0, and no 0.4.0 completed Store
has been published.
The two columns are present on every answer from a 0.4.0 completed component (mixed, observed-only
or empty, NaN on rows with no score) and absent from 0.3.x answers. A 0.4.0 release is refused when
it is opened (`open_release`) if a completed component carries `imputed` or no `r2_pred`, or an
Observed-Only component carries either array.
A digest projection onto a reference's index space (`_Projector`) now projects each Analysis's
`sample_size` alongside `analysis_index`, so a projected answer's `effective_n` reads the owning
Analysis's sample size, not the one at the release's own index (an Increment's answer raised
`IndexError`; a removal's silently read another Analysis's).
