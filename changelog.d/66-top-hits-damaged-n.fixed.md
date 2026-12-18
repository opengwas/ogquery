**`ogquery top-hits` exits 2 with the reason on one stderr line, and nothing on stdout, where
a release declares its `n_grid` or `n` plan as `null`, or a returned Top Hit's stored N code
is 0, which no valid release holds** (spec §6a), plain and `--clump` alike; each raised a
traceback (opengwas/ogquery#66, ADR 0005 decision 27). `NGridEncoding.from_manifest` and
`NEncoding.from_manifest` refuse a plan that is not an object with `UnsupportedEncoding`,
so the release is refused when it opens, and a stored code of 0 raises
`ogquery.encoding.codec.InvalidSampleSizeCode`, a `ValueError` as before, on every read
that decodes it. Both messages say to rebuild the release. A release with valid N metadata
answers as before.
