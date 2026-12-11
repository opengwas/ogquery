- **What a top-hit or PheWAS query means is now ogquery's, so the Data API and a Local Source
  give one answer (opengwas/ogquery#59).** `top_hits(threshold=)` answers any threshold a stored
  Top-Hit tier covers: it reads the tightest tier at or above it and cuts at
  `z_critical(threshold)` (`ogquery.top_hits.index_tier`). A Dense or Hybrid release refuses
  only a threshold looser than every tier it stores. Until now, 1e-7 was refused, and 4.6e-8
  or 5.4e-8 read the 5e-8 tier whole. `top_hits(rank="strength")` orders each Analysis's hits
  by |z|, strongest first (`ogquery.ordering.strength`: a missing z is weakest; ties in Variant
  Index order), and keeps each Analysis's `limit` strongest. The default, `rank="genome"`,
  keeps genomic order and the answer's first `limit` rows. Either way, the answer's new
  `Associations.truncated` says whether the limit left any hit out; a clumped answer's says
  whether it left a clump out.
  `phewas(identifier, threshold=)` cuts the same way; at 1, the default, it keeps everything,
  missing associations included. `ogquery.ordering.genome_key` places resolved rows in genome
  order: chromosome, position, then REF and ALT (the CPRA's) at 0.4.0, or the effect and other
  allele at 0.3.0. That is the Variant Index order, a multi-allelic site's included. A clumped
  answer below 5e-8 reads the stored Clumps' rows only for an Analysis the cut left whole. An
  Analysis that lost rows is clumped on the fly, at the stored window and with its recorded
  `unassigned_as`.
