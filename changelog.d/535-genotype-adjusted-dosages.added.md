- **`GenotypeReader.adjusted_dosages(rows)` (opengwas/opengwasdb#535).** A Genotype Store reader
  returns a block's standardised, PC-adjusted ALT dosages, read on its chromosome's sample mask: an
  n x m float64 matrix X whose `XᵀX / n` is the r the store computes for those rows, unrounded and
  with no pair masked (`pair_r` is that r quantised and kept by the store's floors). A completion
  panel takes its eigendecomposition from it. Rows on more than one chromosome are refused.
  Nothing else the reader returns changes.
