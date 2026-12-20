**A projected answer (`projected_arrays`, and `release_answers` or `release_digests` with
a `reference`) drops the rows of an Analysis the reference does not map before it derives
`effective_n`, `n` and `n_basis` from them** (opengwas/ogquery#66; opengwasdb ADR 0112
§8b). A splice's answer proof asks its source the whole question set, and a PheWAS, range
or top-hit question there returned the rows of the Analyses the splice drops, so one of
them with no usable reference N refused the question for every Analysis, though the
projection would have dropped its rows. Every comparison is kept, no question is skipped
and no limit applies before the projection; an imputed row of a kept Analysis with no
usable reference N is refused by name as before, and an ordinary read is unchanged. A Hybrid's `analysis` derives them once, from its merged
rows, as its other reads do: its Dense Component no longer scores the rows first. A Ragged release, which decodes its stored N as it reads,
decodes only the kept Analyses' N codes under the scope, in its sequence's plane, its
by-variant copy and its Top-Hit gathers alike, so a dropped Analysis's damaged code (0)
no longer stops the proof either; a kept Analysis's is still refused, as is any in an
ordinary read. A caller's `query=` adapter keeps working as before: one that is not the native facade
is asked every question itself and its answers are projected as they come, the scope
applying to the native facade alone.
