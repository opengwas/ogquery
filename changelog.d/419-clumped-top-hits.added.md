- **Read stored or on-demand Clumps in a Top-Hit Query** with
  `top_hits(clump=True)` on a Dense, Ragged or Hybrid release
  (opengwasdb#419, ADR 0106). Leads and members use the release's Variant
  Index, with signed r and the LD Store identity that produced the clump.
  The query preserves both 0.3.0 ALID and 0.4.0 ALT-signed CPRA conventions.
