- **`ogquery ld info STORE [--json]` prints every limit a request against an LD Store or a
  Genotype Store must respect: `t_partner`, `t_far` (and each chromosome's own where it differs),
  `near_bp`, `far_bp`, the chromosomes held, the CPRA normal form and the provenance. It is the
  first command of the new `ogquery` entry point, built on `argparse` alone. A store with no
  Partner Rows shows its `t_partner` absent and every other limit; a store it cannot open or
  refuses exits 2 with the reason on stderr. `LDStore.t_partner` and
  `LDStore.chromosomes` are new public properties (opengwas/ogquery#42; ADR 0004).**
- **A variant key the library refuses as another spelling of one it holds (`ReversedSnv`,
  `ReferenceFirstIndel`, `NotNormalCpra`: any `VariantNormalisationError`) exits 2 with the
  refusal on stderr from every `ogquery` command, not 1 with a traceback (opengwas/ogquery#42).**
