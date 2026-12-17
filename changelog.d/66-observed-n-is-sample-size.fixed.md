**A completed release's `n` falls back to the Analysis's `sample_size` again, not its
`completion_reference_n`** (opengwas/ogquery#66, ADR 0006 §2 and §7): since the reader
stated `effective_n` from `completion_reference_n`, a `variant_level` row with no stored
N, every imputed row included, returned that reference N as its observed `n` (OGS-00011's
GCST90624455: 5,773 where its `sample_size` is 403,506). `effective_n` is unchanged.
The vendored 0.4.0 contract bundle is version 9 (opengwasdb `b46d1105`, #597), regenerated
with this reader: only `n` moves, 9,800 to 10,000 at `b`'s fallback rows. Its generator
now fixes the software version the builds record, so a regeneration at another commit
writes the same bytes (only stamps moved from `c80a67c3`; no answer).
