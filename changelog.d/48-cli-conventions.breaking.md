- **`ogquery ld info STORE [--json]` is now `ogquery info -s STORE [--format table|tsv|json]`,
  and it answers GWAS Stores too, its kind detected: for a GWAS Store the manifest's identity,
  layout and completion, the Top-Hit tiers, the tier whose Clumps it declares, its Indexed
  Variant Subsets and whether it holds a Rho Matrix (opengwas/ogquery#48; ADR 0005, decisions
  1-3, 5).**
- **The exit codes are ADR 0005's: 0 answered, 1 every identifier asked for missed, 2 a usage
  error, 3 refused (was 2). Each refusal is one stderr line, a JSON object under `--format json`,
  with no traceback; a verb the store's kind cannot answer (`top-hits` on an LD Store, `ld
  clump|proxies|matrix` on a GWAS Store) is refused by name. Anything else is a bug: one stderr
  line and exit 70, its traceback under `ogquery --debug ...`. `--ld-store`, `--r2` or `--kb`
  without `--clump` stays a usage error, exit 2 (opengwas/ogquery#48; ADR 0005, decisions 27-28,
  as amended).**
- **One public renderer, `ogquery.render`, which every command prints through and opengwasdb's
  `query-*` commands are to call (opengwas/opengwasdb#575). Its entry points: `render_rows`
  (an aligned table of 50 rows and a count on a terminal, every row as TSV through a pipe,
  `format` `table`, `tsv` or `json` (JSON Lines) overriding either), `render_record` (one record,
  as `info` prints it), `write_diagnostics` (Variant Misses and Rsid Aliases on stderr, JSON
  under `json`), `write_error` (a refusal's one line), `is_terminal`, `ASSOCIATION_COLUMNS` (the
  association schema, every column always printed), `NA`, and the exit codes `ANSWERED`,
  `NOTHING_FOUND`, `USAGE_ERROR` and `REFUSED`. A `p` beside `log10_p` is written exactly from
  it, below a double's range too (`3.2e-412`), by the new `ogquery.stats.p_text_from_log10`
  (opengwas/ogquery#48; ADR 0005, decisions 16-18, 20, 30).**
- **`ogquery.cli` is a package with one module per verb (`ogquery.cli.info`, `.top_hits`,
  `.ld`), each `add_parser(commands)` and `run(arguments)`, listed in `ogquery.cli.VERBS`;
  `ogquery.cli:main` stays the entry point. `ld_info` and `NO_PARTNER_ROWS` moved to
  `ogquery.cli.info`, `REFUSED` to `ogquery.render`. `ogquery.cli.inputs.read_identifiers` reads
  `--variants-from`/`--analyses-from` lists (a path or `-`, one ID per line or a TSV/CSV whose
  column is found from its header, or `--column`) for the verbs that follow
  (opengwas/ogquery#48; ADR 0005, decision 13).**
