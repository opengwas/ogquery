- **`UnstoredThresholdError`'s message says what a Dense or Hybrid release answers:
  `top_hits` at any threshold at or below its loosest stored tier (opengwas/opengwasdb#585).**
  It said such a release answered only at a threshold it stores, which stopped being
  true when #59 and opengwas/opengwasdb#584 cut the tightest covering tier at the
  threshold. The Store Reader contract bundle holds the message word for word, so it is
  regenerated with it; `fields` is unchanged.
