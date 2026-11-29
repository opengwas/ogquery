The LD Store reader reads format 0.3.0, keyed by CPRA with r signed for ALT
(opengwas/opengwasdb#462): its columns are `cpra`, `ref`, `alt` and `alt_frequency`, its key index
`variants/cpra_index`, its count `counts.cpras_left_out` and its companion `variants/cpra_mmap`,
and it records a `cpra_normal_form`, refused at open when absent or outside the vocabulary.
Stores of 0.1.0 and 0.2.0 still read, as sorted stores. A Genotype Store of format 0.2.0 is the
same. **Breaking:** `VariantTable.variants`, `LDStore.variants_in` and `LDMatrix.variants` return
`Variants` for a sorted store and the new `CpraVariants` for a CPRA store (`VariantRows`); both
have `keys`. New: `ogquery.ld.format.identity` (`stored_form`, `key_columns`,
`require_ld_joinable`, the join guard of opengwasdb ADR 0108 §9), `LDStore.cpra_normal_form` and
`release_id`, `ogquery.alid.cpra_locus`, and `layout.IndexNames`. Opening a CPRA store records its
form (`format.record_opened`). A CPRA store refuses an untrimmed CPRA on a miss
(`NotNormalCpra`). `Ploidy` gains `conversions` (NotRequired), and the provenance types are
evaluated at run time, so their NotRequired keys are seen.

Review round 1: the companion's names come from the store's version, passed down every
companion read (`layout.index_names`, `alid_companion(root, names)`,
`alid_mmap_sources(path, names)`), never from which directories exist. An LD Store's
`cpra_normal_form` goes through the one entry parser, `ogquery.format.parse_cpra_normal_form`.
Every LD Store and Genotype Store records its form at open, sorted ones too. `LDStore.matrix`,
`proxies` and `clump` take an optional `release` and run the join guard first. `Proxies` and
`LDMatrix` document r for ALT in a CPRA store.
