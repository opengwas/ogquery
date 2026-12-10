- **`ogquery ld clump STORE IN.tsv OUT_PREFIX --r2 R2 --kb KB [--p1 P1 --p2 P2]` clumps a list of
  hits with `LDStore.clump` and writes `OUT_PREFIX.leads.tsv`, `.clumped.tsv` (each hit's lead,
  its signed r with that lead and the allele each r is signed for), `.absent.tsv` (a reason per
  hit: `variant_not_in_store`, `chromosome_<c>_not_in_store`, `chromosome_<c>_unsupported`) and
  `.unclumped.tsv` (`above_p2`, `unled`), each keyed in a column named as the store names its
  keys, `alid` or `cpra`. Keys are read in an `alid` or a `cpra` column with a
  `chr` prefix, `23` for X, lower-case alleles and either allele order; the store's refusal of a
  reversed key names the spelling used, and each change is recorded on the hit's row. A hit on a
  chromosome the store does not hold is absent and the run goes on. A column named twice exits
  2 naming the column, a malformed value naming its line and column, and keys the store refuses
  naming every affected line. `--r2` and `--kb` have no default, nor do `--p1` and `--p2`. It replaces the stopgap of opengwas/ogquery#33 (opengwas/ogquery#43; ADR 0004).**
