- **Read stored or on-demand Clumps in a Top-Hit Query** with
  `top_hits(clump=True)` on a Dense, Ragged or Hybrid release
  (opengwasdb#419, ADR 0106). Leads and members use the release's Variant
  Index, with signed r and the LD Store identity that produced the clump.
  The query preserves both 0.3.0 ALID and 0.4.0 ALT-signed CPRA conventions.
  Stored Clumps are read at the Clumping Window their `clumps` attribute
  records, 10,000 or 8,000 kb (opengwas/opengwasdb#566); any other is refused
  as `MalformedClumps`. An on-the-fly clump of the stored tier uses that
  window, and with none to follow, 8,000 kb (`CLUMPS_KB`); each result names
  its window. An Unassigned Analysis is clumped as the recorded
  `unassigned_as`, else refused with `ClumpUnavailable` naming why. A clumped
  answer's `effective_n` is derived from the rows it returns, after
  `observed_only` and `limit` (opengwas/ogquery#38). A 0.3.0 Genotype Store
  named as the LD Store clumps its Y and MT rows too, at that chromosome's
  own t_far, as opengwasdb's stored Clumps record it (opengwasdb ADR 0113).
