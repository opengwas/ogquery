- **An rsID that is in neither a 0.4.0 release's rsid index nor its alias index is now a `VariantMiss` of reason `rsid_absent`
  on `Associations.misses`, and `variants()` warns it.** It was no row and no diagnostic, so an empty answer could not be told
  from "no association" (opengwas/opengwasdb#544). `identifier` is as asked; `cpra` and `variant_index` are `None`. Misses
  stay in the order asked, CPRAs and rsIDs interleaved. A consumer that assumed `reason` is `swapped_alleles` or `indel_absent`
  must handle the third; `MISS_REASONS` lists all three.
- `VariantMissWarning` and `RsidAliasWarning` now hold their record as `args`, so a warning that crosses a process boundary
  (multiprocessing, pytest-xdist) is rebuilt as `cls(*args)`; before, that raised `AttributeError`.

  **What breaks:** `VariantMissWarning` and `RsidAliasWarning` now carry their record in `args[0]`
  (`miss`, `alias`), where `args[0]` was the message string; code that read the text from `args` must
  use `str(warning)`, which is unchanged. `VariantMiss.reason` takes a third value, `rsid_absent`.
