- **Stored Clumps are read once for a request, not once for each Analysis (opengwas/ogquery#84).** A
  tier's `analysis_offsets` and its Clumps' metadata are kept with the open release, which
  `top_hits` and `ogquery top-hits` gain from too, and `ogquery.clumped` reads Analyses near each
  other as one slice, with no Python step for each hit. On OGS-00012, the leads of 200 Analyses
  spread over the release (1.4 M hits) take 1.7 s and 255 MiB, from 17.2 s and 659 MiB one Analysis
  at a time with 0.22.1; the whole release (1,669 Analyses, 15 M hits) takes 6.4 s and 328 MiB.
