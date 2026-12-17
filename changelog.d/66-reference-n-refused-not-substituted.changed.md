**An imputed row whose release records `completion_reference_n` but leaves it blank, cuts
its row short of it, or spells it other than opengwasdb's writer does, is refused by name
(`MissingSampleSize`, naming the Analysis and the recorded text) on every read that
returns it, rather than given an `effective_n` from the `sample_size` its completion did
not scale it to** (opengwas/ogquery#66, opengwas/opengwasdb#579, #587). The writer spells
a whole count without a decimal point and any other number as its shortest
round-tripping decimal (Python's `repr`, which writes an exponent only for a fraction
below 1e-4: `1e-05` reads), so `1_000`, a whole count with an exponent (`1e4`), `10000.0`
and padded text are refused, as is a `variant_level` Analysis's value that is fractional or
beyond `N_MAX` (4,294,967,294; 4,294,967,295 is `N_MISSING`), since its reference N is its
largest stored N. A fractional `analysis_level` reference N, its `sample_size`, reads, as
does one beside a blank `sample_size_scope`, which a Ragged build may leave; one beside a
scope that is neither `variant_level` nor `analysis_level` is refused, since it says nothing
of how the value was spelt. That spelling
binds `completion_reference_n` alone: `sample_size` is read as before and as opengwasdb's
engine reads it, any positive finite number (`+10000` and `10000.` are 10,000). An imputed row whose
`effective_n` at its own score is past a float64 is refused by name, never infinity; a
finite one is returned (1e306 x 167 / 254), and the limit is the returned rows' alone: a
finite `sample_size` however large is still a row's observed `n`, and one past a float64's
range is no `n` (NaN). A completion since the 14 December
2026 ruling writes the column for every Analysis, blank only where it did not complete
one, so an Analysis that was not completed still reads its observed rows, and a row cut
short no longer stops another Analysis's read. A release without the column is read by
the rule `66-legacy-reference-n-evidence` states (breaking): its absence alone says nothing of which
rule a completion applied.
