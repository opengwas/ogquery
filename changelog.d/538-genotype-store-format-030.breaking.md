- **Genotype Store format 0.3.0: one Store holds the autosomes, X, Y and MT, each chromosome
  read from its own sample mask, with its own n and t_far (opengwas/opengwasdb#538, opengwasdb
  ADR 0113).** A format change. The sample axis is the ancestry's keep; provenance records
  `sample_masks` (each mask's sample indexes, n, `samples_sha256` and its rows of `basis.npy`,
  which stacks one covariate basis per mask) and `chromosomes` (each chromosome's mask, n, sexes,
  `t_far`, `far_code_floor` and `partner_code_floor`), and each fileset names the mask it is read
  for. `GenotypeReader` reads a chromosome's r from its mask's samples alone and keeps its pairs at
  that chromosome's floors; it refuses at open a fileset read for more samples than its mask
  holds, or for other samples (their SHA-256), so a sample outside a chromosome's mask is never
  read as a genotype. New: `ogquery.ld.genotypes.layout.chromosome_samples`, `ChromosomeSamples`,
  `samples_sha256`, `MASKED_SINCE`, `Fileset.mask` and `GenotypeReader.chromosome_samples`.
  `GenotypeReader.pair_r`, `region_r`, `partner_row(s)` and `clump_rows` keep their signatures.
  Genotype Stores of 0.1.0 and 0.2.0 read as before, every chromosome from their one sample
  axis; an older ogquery refuses a 0.3.0 Store as an unsupported format. `matrix`, `proxies` and
  `clump` still judge a request against the Store's own `t_far` (the full axis's), so a request
  between it and a masked chromosome's `t_far` is answered at that chromosome's floor.
