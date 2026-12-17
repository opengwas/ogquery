**An imputed row whose release records `completion_reference_n` but leaves it blank, cuts
its row short of it, or spells it other than opengwasdb's writer does, is refused by name
(`MissingSampleSize`, naming the Analysis and the recorded text) on every read that
returns it, rather than given an `effective_n` from the `sample_size` its completion did
not scale it to** (opengwas/ogquery#66, opengwas/opengwasdb#579, #587). The writer spells
a whole count without a decimal point and any other number as its shortest
round-tripping decimal, so `1_000`, `1e4`, `10000.0`, padded text and a value whose
`effective_n` overflows a float64 are refused, as is a fractional value for a
`variant_level` Analysis, whose reference N is its largest stored N. A fractional
`analysis_level` reference N, its `sample_size`, reads. A completion since the 14 December
2026 ruling writes the column for every Analysis, blank only where it did not complete
one, so an Analysis that was not completed still reads its observed rows, and a row cut
short no longer stops another Analysis's read. A release without the column is read by
the rule `66-legacy-reference-n-evidence` states: its absence alone says nothing of which
rule a completion applied.
