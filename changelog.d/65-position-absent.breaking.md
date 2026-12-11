- **Every 0.4.0 CPRA that names no row is now a `VariantMiss` (opengwas/ogquery#65, opengwas/opengwasdb#583).** An absent SNV or
  substitution CPRA whose swapped spelling names no row either used to give no row and no miss, so an empty answer could not
  be told from "no association". It now has one of two new reasons. `position_absent` means the release holds no variant at
  its chromosome and position. `cpra_absent` means it holds one there, with other alleles. `cpra` and `variant_index` are `None`
  for both. Misses stay in the order asked, and `variants()` warns each as a `VariantMissWarning`. A Hybrid's Dense Component
  judges the position by the release's rows. A CPRA the shared axis holds off the panel is still no miss there, as an rsid is not.

  **What breaks:** `VariantMiss.reason` takes two more values, and `MISS_REASONS` lists five reasons. A consumer that handled
  only `swapped_alleles`, `indel_absent` and `rsid_absent` must handle them, and one that worked out `cpra_absent` itself must
  stop. opengwasdb's CLI does that today (opengwas/opengwasdb#584).
