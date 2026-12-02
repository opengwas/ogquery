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
  axis; an older ogquery refuses a 0.3.0 Store as an unsupported format. The open also checks
  each fileset's selection against its mask's positions on the axis, in order, so a selection
  whose digest was rewritten to match a female is still refused, and the fileset that sets the
  axis must read it in its psam's own order (`layout.axis_order_problem`), so a permuted axis
  cannot move a mask onto other samples. A mask index and every count in `sample_masks` and
  `chromosomes` must be a whole number -- a chromosome's males and females (or null) and its
  far and partner code floors included -- and an index one the store records
  (`layout.whole_number`, `layout.mask_index`): −1, 264.5, false or a floor of 144.5 is refused,
  never read as the last mask, 264, 0 or 144. `proxies` and `clump` judge a
  request on a masked chromosome against that chromosome's own `t_far` as well as the Store's,
  refusing (`threshold_below_t_far`, naming the chromosome) what a Store of it alone would
  refuse, whether or not the request's keys are present: an Absent key is judged by the
  chromosome it names, where the Store holds that chromosome, and in a Store that holds a
  restricted mask (a chromosome read from fewer samples than its axis,
  `requests.restricted_chromosomes`) those chromosomes are judged before the Store's own t_far,
  even where their t_far equals it (both capped at 0.001), so a refusal names the masked
  chromosome and its t_far at any r². Every other store is judged
  in its old order, before any key is looked up, so missing Partner Rows or a threshold refusal
  is never preempted by a key the lookup refuses (`requests.window_before_lookup`). `Proxies.t_far` and
  `LDMatrix.t_far` publish the largest t_far of the chromosomes the request names (an Absent
  key's and an empty region's included), and a matrix over chromosomes of different t_far is an `LDMatrixByChromosome`, whose
  `t_far_by_chromosome` labels each cell's Bound. New: `Reader.t_far_of` and `LDStore.t_far_of`
  (an LD Store's is its own `t_far` for every chromosome); `answer_kinds` takes one t_far per
  row; `layout.psam_iids`, `header_names`, `psam_column`, `known_sexes` (with the SEX codes `MALE`
  and `FEMALE`), `samples_sha256` and `selected_iids`, the one owners opengwasdb's
  build calls; and `layout.fileset_indexes`, which judges a fileset's `subset` and `order` (whole
  numbers within its psam's samples, the subset ascending, the order a permutation) before the
  open casts them, refusing one outside its range by name, not with an `OverflowError`; opengwasdb's
  validation calls it too. Every LD Store, and every Genotype Store before 0.3.0, answers as before.
