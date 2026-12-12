An `n` plane no longer decides how `se` is coded (opengwas/opengwasdb#586, its ADR 0117,
lifting ADR 0067 §4). `StoreEncoding.from_manifest` reads a block that declares `n`
beside an `int8_residual` `se`, which it refused before as unreadable, and
`StoreEncoding.decide` codes `se` from its measurements whether or not
`EncodingMeasurements.n_plane` is set. A Hybrid release whose Overflow keeps per-variant N
(OGS-00011 among them) keeps its residual-coded SE. A release already written reads as it
did.
