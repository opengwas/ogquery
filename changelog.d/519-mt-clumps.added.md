- **`ld_stores_mt` is a known, optional key of the `clumps` attribute, as `ld_stores_y` is.** A
  Clumps group without it reads as before; when it holds one, a non-object value, a non-object
  entry, or an entry lacking a key of `MT_ENTRY_KEYS` (the same keys as `Y_ENTRY_KEYS`) is
  refused by name as `MalformedClumps`. One function, the new public `ld_stores_problem(attribute,
  where, key)`, checks both; `y_stores_problem`, `Y_STORES` and `Y_ENTRY_KEYS` are unchanged. The new
  public names are `MT_STORES`, `MT_ENTRY_KEYS`, `ld_stores_problem`, `ANCESTRY_STORES` (each store
  key with its entry keys) and `ANCESTRY_STORE_ENTRY_KEYS`. The format version does not move (opengwas/opengwasdb#519).
