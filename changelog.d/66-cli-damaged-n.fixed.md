**A GWAS verb exits 3 with the reason on one stderr line, and nothing on stdout, where a
release declares its `n_grid` or `n` plan as `null`, or a returned row's stored N code is 0,
which no valid release holds** (spec §6a); each exited 70, as a bug (opengwas/ogquery#66,
ADR 0005 decisions 27 and 28). `NGridEncoding.from_manifest`
and `NEncoding.from_manifest` refuse a plan that is not an object with `UnsupportedEncoding`,
so the Store is refused when it opens, and a stored code of 0 raises
`ogquery.encoding.codec.InvalidSampleSizeCode`, a `ValueError`, on every read that decodes it;
the command line refuses it. Both messages say to rebuild the release. A release with valid N
metadata answers as before, and an Analysis that reads no N array still answers.

The clumped default of `ogquery top-hits` derives `n` and `effective_n` only for the rows it
prints, the Clump Leads and the hits no clump holds, once it has chosen them
(`ogquery.clumped_top_hits.stored_clump_leads`): a member, counted in its lead's
`n_in_clump` and not printed, no longer refuses the whole answer with its stored N code of 0.
A printed row's code 0 is still refused, and `--unclumped`, which prints the members, refuses
theirs.

A Hybrid release whose by-variant index names an Overflow pair its sequence does not hold
raises `ogquery.csr.UnheldSequencePair`, a `ValueError`, naming the pairs, where it raised a
bare `ValueError`: `ogquery phewas` and every verb reading that row exit 3 with the pairs on
one stderr line, and print nothing, where they exited 70 as a bug.
