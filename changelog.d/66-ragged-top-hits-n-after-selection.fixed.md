**A Ragged release reads its Top Hits' `n` only for the rows it returns, once they are chosen,
as a Dense or Hybrid release does** (opengwas/ogquery#66; ADR 0067). Its Top-Hit reads decoded
the N plane for every row of the tier before the threshold cut, the limit or the clump leads
chose any, so a stored N code of 0 on a row the answer drops, such as a member the clumped
`top-hits` default counts but does not print, or a hit a stricter threshold cuts, refused the
whole answer (exit 3). Now the rows are read without `n` and the plane's `n` is gathered for
the returned rows alone; a returned row's code 0 is still refused, as are the members that
`top-hits --unclumped` and `top_hits(clump=True)` return. Answers on valid releases are
unchanged, `n_basis` stays NA on a Ragged release, and `n_in_clump` still counts every member.

`top-hits --unclumped` reads the N chunks of the hits it prints and no more: the stored Clumps'
lead labels it joins to them come from rows nothing is derived from, where they were derived a
second time and read the same N chunks again on every layout.
`ogquery.clumped_top_hits.stored_clumps_of` returns those underived rows, and
`stored_clump_leads`, added since v0.17.0 and never released, is gone.
