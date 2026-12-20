**A completed release's `n` falls back to the Analysis's `sample_size`, never its
`completion_reference_n`** (opengwas/ogquery#66, ADR 0006 §2 and §7): a `variant_level`
row with no stored N, every imputed row included, returns its `sample_size` as its observed
`n` (OGS-00011's GCST90624455: 403,506), while its imputed rows' `effective_n` is stated
from the reference N its completion applied (5,773 x 250 / 254 = 5,682.09).
The vendored 0.4.0 contract bundle is version 9 (opengwasdb `b46d1105`, #597), regenerated
with this reader: only `n` moves, 9,800 to 10,000 at `b`'s fallback rows. Its generator
now fixes the software version the builds record, so a regeneration at another commit
writes the same bytes (only stamps moved from `c80a67c3`; no answer).
