- **A 0.4.0 release named from dbSNP table format version 2 is read (opengwas/opengwasdb#541).**
  opengwasdb's version-2 table names a CPRA dbSNP gives several current rsids by the
  lowest (opengwasdb ADR 0110 §1, amended 1 Dec 2026), and a release built on it records
  `provenance.dbsnp.table.format_version: 2`. The version selects what
  `variants.disputed` counts: under 1, variants a dispute left unnamed, so
  `named + absent + disputed` is the variant count, as before; under 2, variants named by
  the lowest of several rsids, a subset of `named`, so `named + absent` is the variant
  count and `disputed` may not exceed `named`. Any other version, `true` or `2.0`, is
  refused.

  **What breaks:** the frozen dataclass `DbsnpCounts` gains a required fifth field,
  `table_version`, which `dbsnp_counts` fills, so code that builds one directly with
  four arguments must pass it. Its new `counted` property gives the variants the counts
  account for under that version.
