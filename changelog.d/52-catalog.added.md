- **`ogquery.catalog` reads an Artifact Root's catalogue, and the command line names stores by
  catalogue ID (opengwas/ogquery#52; ADR 0005, decisions 3-5, 10-12 and 32, and the
  amendment).** `-s OGS-…` names `ROOT/OGS-…/store.opengwasdb` and `-s OGL-…` its LD resource's
  location, where the root is `--root` or else `OGQUERY_ROOT`; an ID with no root, or one the
  catalogue does not hold, exits 3. LD verbs can take `--ancestry CODE` (`add_store(...,
  ancestry=True)`): the catalogue's default LD Store for it, or else its one served LD Store,
  and otherwise exits 3, naming the candidates. New verbs: `stores` (GWAS and LD resources in
  one table; `--all`, `--kind`, `--ancestry`, `--status`), `catalog` (version, build time,
  registry commit, counts, `--path`) and `analyses [TEXT]` (the full-text index, with
  `-s`, `--ancestry` and `--trait`; with `-s PATH`, that Store's `analyses.tsv`). `info` adds
  the catalogue's row as `catalog` for a store named by its ID, or by a path that is exactly
  `ROOT/<OGS-ID>/store.opengwasdb`. A GWAS Store's `status` is its Release Status; the
  registry's `selection` decides what `stores` hides without `--all`, and a retired LD
  resource's reason is its notes. The registry's tables are optional: without them their
  columns are NA and nothing is hidden. An unknown Analysis's refusal now names
  `ogquery analyses -s STORE`. `ogquery/catalog/` alone imports `sqlite3`; `import ogquery`,
  opening a Store Release and reading one, and a command on a store named by its path, load none.
