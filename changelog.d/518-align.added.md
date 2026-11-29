- **`ogquery.align.align` spells a user's table of variants as a Store spells them
  (opengwas/opengwasdb#518, ADR 0108 §7).** From arrays of chromosome, 1-based position,
  `a1` (the user's effect allele), `a2` and an optional REF column, it returns an
  `Alignment` of arrays (`cpra`, `ref`, `alt`, `effect_is_alt`, `status`) on the byte genome:
  SNVs through `to_cpra_snvs`, everything else through `to_cpra`, so a CPRA it prints is the
  CPRA a Store is keyed by. It never guesses and never complements; a row it cannot align has
  an `AlignStatus` and no CPRA (and `effect_is_alt` None, not False). The statuses are
  `to_cpra`'s five and two of a table's own: `contig_not_primary` (an alt or unplaced contig, a
  label no ALID spells, a missing chromosome) and `invalid_allele` (an empty or non-ACGT allele,
  two alike, or a REF that is neither), where `to_cpra` raises. A primary contig the genome
  lacks still raises `ContigNotHeld`: the genome's fault, not the table's.
