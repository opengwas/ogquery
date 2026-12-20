**A Hybrid release's PheWAS or lookup of an Overflow variant reads the few `variant_index`
chunks a bounded search needs for that cell's N, not its Analysis's whole Overflow segment**
(opengwas/ogquery#66). The per-variant N gather the Overflow reads through
(`RaggedCSRReader.n_pairs`, by way of `pair_positions`) read each asked-for Analysis's
`variant_index` segment whole to place even one pair. It now places a few of an
Analysis's pairs by the bounded binary search `segment_positions` already used, at most
`ceil(log2(chunks)) + 1` chunk reads each with every chunk read once, and still reads the
segment once where it is asked for many of the Analysis's rows. The answers are unchanged:
the same pairs are placed at the same positions, and a pair the sequence lacks is still
refused by name.
