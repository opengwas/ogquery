- `open_release(path, refuse_declarations=False)` opens a 0.4.0 release whose `cpra_normal_form`,
  `provenance.reference_sequence` or `provenance.admission` is wrong instead of refusing it, so
  a validator can judge each declaration by its own rule; every other check stands. The two
  declaration checks are public (`format.require_reference_sequence`, `format.require_admission`).
  A 0.4.0 sidecar's own refusals name the `variant_cpra_*` and `variant_source_cpra_*` files and
  say CPRA, never ALID (spec §21.5).
