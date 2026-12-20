A Dense component's `encoding` block may declare `n_grid`, the optional per-variant N
grid that keeps the row N of each Analysis whose N varies (opengwas/opengwasdb#585,
its ADR 0117): `{"kind": "uint32", "analysis_index": [...]}`, one column per such
Analysis. `StoreEncoding.n_grid` (`NGridEncoding`) reads it, refuses a kind or column map
it cannot honour, and keeps it through every round trip; `ArrayRole.DENSE_SAMPLE_SIZE_GRID`
lays the `n` array out as a Dense plane (`[1000, 64]` chunks, `[100000, 1024]` shards). A
release without the key reads as before. Returning `n` in query results is ogquery#66.
