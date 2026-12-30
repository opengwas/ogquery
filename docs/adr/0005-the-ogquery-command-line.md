# The ogquery command line

## Status

Accepted on 10 Dec 2026 by the owner, after a design session, for
[opengwas/ogquery#33](https://github.com/opengwas/ogquery/issues/33), under epic
[opengwas/opengwasdb#450](https://github.com/opengwas/opengwasdb/issues/450). It amends the
dependency boundary in `CLAUDE.md` (see *The boundary* below). Built under
[opengwas/ogquery#33](https://github.com/opengwas/ogquery/issues/33) (opengwas/ogquery#56), as
amended at the end. *Columns, as built* lists every verb's output.

It was first numbered 0004, beside [ADR 0004](./0004-the-command-line-is-ogquery-s-and-uses-argparse.md),
which opengwas/ogquery#46 recorded the same day. It is 0005, and supersedes that record's
grouping by Store kind and its exit status for a refusal. *The amendment* at the end changes
decisions 5, 8, 9, 11, 23, 27 and 28; a second, for opengwas/ogquery#66, adds `n_basis` to
decision 18's schema.

## Context

A GWAS Store Release is a directory of Zarr arrays, indexes and tables, and an LD Store is
another. ogquery is what makes them usable, and it answers every query shape they support.
But it has no command line, so every question needs Python.

opengwasdb's `query-*` commands cover five of the library's shapes, with fewer options. They
have no observed-only switch and no per-Analysis top hits. They drop the columns a Store
lacks, and they print a traceback for a malformed identifier. opengwasdb's `ld` commands build
LD Stores and query none of them.

The owner ruled on 10 Dec 2026 that ogquery has its own command line, for GWAS Stores and LD
Stores alike, designed for a good user experience and for coverage of everything the library
answers. opengwasdb may keep its query commands.

**Who uses it.** In order: the analyst at a terminal, then agents, then scripts. Programs keep
calling the library: opengwasr through reticulate, and the Data API directly. Neither wraps the
command line.

**What exists to build on:**
- **The Artifact Root.** It holds `<OGS-ID>/store.opengwasdb` for each GWAS Store and
  `catalog/current/catalog.sqlite`.
- **The catalogue.** opengwasdb-stores' `analysis_catalog.build` writes it, with these tables:
  - `stores`;
  - `analyses`, keyed `OGS-ID:analysis_id`, with a full-text index;
  - `ld_resources`, keyed `OGL-ID`;
  - `selection`, `counts` and `catalog_meta`.
- **What the Stores themselves carry.** A Store's own `analyses.tsv` carries nearly every
  `analyses` column, and its manifest carries its `OGS` ID.
- **LD Stores carry no ID.** The registry assigns `OGL` IDs.
- **ogquery reads no catalogue** and no environment variable.

## Decision

### Shape

1. **Flat verbs, with the store type detected:** `ogquery phewas …`, not
   `ogquery gwas phewas …`. A verb the store's type or layout cannot answer is refused by name.
2. **Every query shape the library answers gets a verb.** A shape the command line needs and
   the library lacks is added to the library first. The command line only parses its
   arguments, calls the library and prints.
3. **The verbs.** Each has one meaning:

   | Verb | Store | Answers |
   |---|---|---|
   | `stores` | catalogue | every GWAS and LD resource |
   | `catalog` | catalogue | version, build time, registry commit, counts, the file's path (`--path`), and `catalog build DIR` |
   | `info` | either | the catalogue's row joined with the Store's manifest: tiers, Indexed Variant Subsets, Rho, Clumps; for an LD Store its provenance and the limits a request must respect (r² within and beyond `near_bp`, the largest kb) |
   | `analyses [TEXT]` | GWAS | list Analyses, or search them across Stores |
   | `variants` | either | the variants a Store holds, by identifier or region |
   | `phewas` | GWAS | variants × all Analyses |
   | `region` | GWAS | a region's variants × all Analyses |
   | `gwas` | GWAS | Analyses × all variants (`--subset NAME` reads an Indexed Variant Subset) |
   | `lookup` | GWAS | variants × Analyses |
   | `top-hits` | GWAS | hits at a threshold; Clump Leads by default |
   | `cis` | GWAS, Ragged | Analyses whose probe or TSS lies in a region |
   | `rho` | GWAS, Dense or Hybrid | Rho for pairs, one Analysis's row, or the matrix |
   | `clump` | LD | clump a list of hits |
   | `proxies` | LD | proxies for variants |
   | `ld` | LD | r between variants, or across a region |

   `clump` always means clumping a list you supply against an LD Store. A GWAS Store's stored
   Clumps are read through `top-hits`.

### Naming stores

4. **A store is named by a path, or by a catalogue ID**: `OGS-…` for a GWAS Store, `OGL-…` for
   an LD Store.
   - IDs are looked up in the catalogue of the root given by `--root`, or else by
     `OGQUERY_ROOT`. On IEU hosts that is `/data/opengwasdb/stores-0.4.0`.
   - An ID with no root, or one the catalogue doesn't hold, is refused by name.
   - The root is never assumed to be a local directory, except by `catalog build`, so that an
     `https://` root can be added later. It is out of scope now.
5. **Stores are given with `-s/--store`, which can be repeated.** Without it:
   - a GWAS verb asks every served GWAS Store in the catalogue, so `ogquery phewas rs1234`
     searches everything;
   - an LD verb uses the catalogue's default LD Store for `--ancestry`, which must then be
     given.

   With no store, and no catalogue to choose from, the command is refused, saying how to give
   one.
6. **Several Stores per call.** These verbs accept several Stores:
   - `phewas`, `region`, `variants`, `top-hits` and `analyses`;
   - and, by finding the Store that holds the Analysis, `gwas`, `lookup` and `rho`.

   Each row carries its `store_id`, and each Store's misses are reported. Stores are asked one
   at a time, in catalogue order, and each Store's rows print as soon as it answers. On a
   terminal only, progress (`OGS-00012 (3/15)`) goes to stderr. Concurrency waits until it is
   measured to be needed.
7. **An Analysis ID held by several Stores is refused**, naming them. `OGS-…:analysis_id`, the
   catalogue's own key, is accepted wherever an Analysis ID is.

### The catalogue

8. **`ogquery.catalog` reads and builds catalogues**, with the standard library's `sqlite3`
   (see *The boundary*).
   - `ogquery catalog build DIR` finds the GWAS and LD Stores under `DIR`. It reads their
     manifests, their `analyses.tsv` and the LD provenance, and writes
     `DIR/catalog/catalog.sqlite` in the Artifact Root's schema.
   - It runs only when asked. A query never writes a file.
9. **A stale catalogue is refused.** Each Store a command touches is checked to be present,
   with the catalogue's Release ID. A mismatch is refused, naming the Store and
   `ogquery catalog build`.
10. **One owner for the catalogue's schema.**
    - ogquery owns the schema and the builder for what Stores carry: `stores`, `analyses` and
      the search index.
    - opengwasdb-stores' `build_catalog` calls ogquery's builder. It then adds what only the
      registry knows: `selection`, status, `ld_resources` with their `OGL` IDs (served or
      default), and licence.
    - The reader treats those registry tables as optional. Against a catalogue without them,
      `stores` shows those columns as NA and hides nothing.
11. **IDs in a catalogue without the registry tables.**
    - GWAS Stores keep their `OGS` ID, taken from the manifest.
    - LD Stores are named by label or by path.
    - `--ancestry` picks the only LD Store for that ancestry. Where there are several, it is
      refused, asking for `-s`.
12. **The catalogue verbs.**
    - `stores` lists GWAS and LD resources in one table. Its columns are: `id`, `kind` (gwas,
      ld_store, genotype_store, ld_panel), `label`, `status`, ancestry, layout or
      representation, N or `n_analyses`, completion state, `has_hm3`, `has_rho` and location.
      - It lists servable resources by default. `--all` adds excluded and retired ones, with
        the reason.
      - Filters: `--kind`, `--ancestry` and `--status`.
    - `analyses [TEXT]` searches the full-text index, with the filters `--store`,
      `--ancestry` and `--trait`. With `-s PATH` and no catalogue, it lists that Store's
      `analyses.tsv`.
    - There is no raw-SQL verb.

### Inputs

13. **Lists of variants and Analyses** can be given in three ways:
    - as space-separated arguments;
    - with `--variants-from FILE` or `--analyses-from FILE`, where `FILE` may be `-` for stdin.
      A file holds one ID per line, or is a TSV or CSV whose column is found from its header
      (`variant`, `cpra`, `rsid`, `snp`, `analysis_id`), with `--column NAME` otherwise. The
      header matching may land after the rest;
    - for `lookup`, variants are positional and Analyses use `-a/--analysis`, which can be
      repeated.

    So `ogquery top-hits --unclumped OGS-00009:ukb-b-19953 | ogquery phewas --variants-from -`
    works.
14. **Identifiers are taken as the library takes them**: rsIDs (lowercase `rs`) and CPRAs, with
    `chr` stripped and `23` read as X. There is no case correction.
    - A CPRA with REF and ALT swapped is a miss. Its stderr line names the CPRA the Store
      holds, and nothing is flipped.
    - **One exception: the hits `clump`, `proxies` and `ld` read.** They accept a key in either
      allele order, as people write keys in summary statistics (the owner, 10 Dec 2026, keeping
      what opengwas/ogquery#43 built). Reading those inputs is a declared step. The output names
      the allele each r is signed for. The library still refuses a reversed key.
15. **A region is one argument, `CHR:START-END`.** It is 1-based and inclusive, and allows
    `chr` and thousands commas. `--around VARIANT` is later.

### Outputs

16. **On a terminal**, the output is an aligned table of the first 50 rows, then a line giving
    the row count and how to see them all. **Piped or redirected**, it is every row as TSV.
    `--format table|tsv|json` overrides either. Under `json` the output is JSON Lines, one
    object per row, and errors and misses also go to stderr as JSON.
17. **Every table prints all of its columns.** There is no column selection.
18. **One association schema**, on every Store and every verb:
    `store_id, analysis_id, analysis_label, rsid, chromosome, position, cpra, ref, alt, z, se,
    beta, p, log10_p, eaf, n, n_basis, r2_pred, effective_n, association_status` (`n_basis` as
    amended at the end, opengwas/ogquery#66).
    - A column a Store lacks is NA, never dropped. For example, `r2_pred` is NA on an
      Observed-Only Store.
19. **Imputed cells are returned by default.** `association_status` and `r2_pred` mark them, and
    `--observed-only` drops them.
20. **p-values print exactly**, below the range of a double too: for example `3.2e-412`, worked
    out from log10 p. `log10_p` is printed beside it.

### Top hits and Clumps

21. **`--threshold`** takes any value up to the highest stored tier. The smallest stored tier at
    or above it is read, and filtered to p ≤ threshold. A value above the highest tier is
    refused, naming the tiers.
22. **`top-hits` returns Clump Leads by default**, read from the stored Clumps. `--unclumped`
    returns every hit.
    - **Exactness.** Filtering the stored 5e-8 Clumps to a stricter threshold is exact. Every
      hit's lead is stronger than the hit, so the lead passes any filter the hit passes.
    - **No stored Clumps, no clumped answer.** Where no Clumps are stored, the clumped default
      is refused, naming `--unclumped` and `clump`. That covers a threshold looser than 5e-8,
      and a Store not yet clumped. ogquery manages no pinned LD Store and never clumps on the
      fly here.
23. **`top-hits` rows add four columns** to the association schema:
    - `lead_cpra`, which is the row's own CPRA on a lead row;
    - `r_with_lead`;
    - `n_in_clump`;
    - `ld_store`.

    `--unclumped` keeps those columns, so every hit names its lead.

### LD verbs

24. **`clump`.**
    - **Input:** hits with a variant column and `z`, or `p` / `log10_p`. `top-hits --unclumped`
      output works as it is. Hits are ranked by |z|, or else by log10 p.
    - **plink2's thresholds:** `--p1` (may lead) and `--p2` (may join, not lead).
    - **Output:** one row per input hit, with its lead, its r with that lead, and a status:
      `lead`, `clumped`, `below_p2`, or `absent` with the reason (not in the Store, or on a
      contig the Store doesn't hold). The counts go to stderr.
    - **Defaults:** the stored Clumps' configuration. That is r² = the LD Store's `t_far`,
      8,000 kb, and p1 = p2 = 5e-8, so `top-hits --unclumped | clump -` reproduces `top-hits`.
    - A setting the LD Store cannot answer is refused, naming its limits.
25. **`proxies VARIANT… --r2 0.8 --window 500kb`** prints one row per pair: variant, proxy, r, r²
    and distance. GWAS verbs never fall back to proxies; you pipe them instead.
26. **`ld` and `rho`** print one row per pair: `a, b, r` for `ld`, and `a, b, rho, support` for
    `rho`. `--square` prints the labelled matrix.

### Failures and stability

27. **No traceback for a user error.** Each refusal is one stderr line that names the problem
    and the fix. This covers a malformed identifier, an unknown Analysis, an unstored
    threshold, a shape the layout cannot answer, a stale catalogue and a missing root.
    `--debug` shows a bug's traceback.
28. **Exit codes:**
    - 0: answered;
    - 1: nothing found (every identifier asked for missed);
    - 2: a usage error;
    - 3: refused.
29. **A contract.** The verbs, their options, the columns and the exit codes are documented. A
    test pins every verb's header, and changing any of them is a `breaking` changelog entry.
    Every `--help` ends with a worked example.

### Rendering, and opengwasdb

30. **ogquery owns the rendering**: columns, TSV, JSON Lines, the miss and alias diagnostics,
    and the exit codes. opengwasdb's `query-*` commands call it and stay. Where they differ
    from it today, they change to match. That means JSON Lines rather than one array, all
    columns, and exact p-values rather than `<1e-300`.

### The boundary

31. **argparse, and no new dependency.** The command line uses the standard library's
    `argparse`, so a Clean Install (`pip install ogquery`) is unchanged and the `ogquery`
    command is wherever the package is. Typer was considered. It would bring Rich, Pygments,
    markdown-it-py, mdurl, shellingham and annotated-doc into every environment that holds
    ogquery, the Data API's and opengwasr's among them, for completion and coloured help.
32. **One amendment to `CLAUDE.md`'s boundary.** `ogquery/catalog/` alone may import the
    standard library's `sqlite3`, because the catalogue is SQLite. No Store's read path imports
    it. `import ogquery`, opening a Store Release and reading one load no `sqlite3`, and
    `tests/unit/test_store_reader_imports.py` keeps checking that. This is the second exception,
    after `ogquery/ld/genotypes/` (ADR 0002, amended).

## Starting point: what opengwas/ogquery#46 built

Epic opengwas/ogquery#37's PR, opengwas/ogquery#46, built the first commands before this record
was written. It added:
- clumped Top Hits in the library (#38);
- `clump` with p1 and p2 (#41);
- public names (#39, #40);
- `ogquery ld info|clump|proxies|matrix` and `ogquery top-hits` (#42–#45).

Its library work stands. Its commands are where the build starts, and these choices change
to match this record:

| | #46 | This record |
|---|---|---|
| Layout | `ogquery ld info`, `ld clump`, `ld proxies`, `ld matrix` | flat: `info`, `clump`, `proxies`, `ld` (decisions 1, 3) |
| `clump`, `proxies`, `ld` output | files under `OUT_PREFIX.{…}.tsv` | one table on stdout, counts on stderr (decisions 16, 24) |
| `--r2`, `--kb` | required | default to the stored Clumps' configuration (decision 24) |
| `top-hits` | one `--analysis`; clumped only with `--clump`, on the spot against `--ld-store` | clumped by default from stored Clumps only; `--unclumped`; several Analyses and Stores; any threshold up to the highest tier (decisions 13, 21–23) |
| Naming stores | a path | a path or a catalogue ID (decision 4) |
| JSON | `--json` | `--format table\|tsv\|json` (decision 16) |

Nobody uses those commands yet, so changing them now breaks no one. Decision 29's contract
starts with the build of this record.

## Consequences

- **The library gains what the verbs need (decision 2):**
  - `phewas` over several variants, and `gwas` over several Analyses;
  - `top_hits` over several Analyses, with any threshold up to the highest tier;
  - clumped Top Hits over several Analyses, read from stored Clumps. #46 built the library
    half (#38), and the command line reads only stored Clumps (decision 22);
  - exact p from log10;
  - `ogquery.catalog`.
- **The boundary's wording changes with the code.** The pull request that adds
  `ogquery/catalog/` also adds decision 32's exception to `CLAUDE.md`, to `CONTRIBUTING.md`
  ("Dependencies") and to `tests/unit/test_store_reader_imports.py`.
- **opengwasdb-stores' `build_catalog` changes.** It calls `ogquery.catalog`'s builder for the
  `stores` and `analyses` tables, and the query walkthrough moves to `ogquery`.
- **opengwasdb's `query-*` output changes** to ogquery's rendering (decision 30). That is a
  documentation change in opengwasdb-stores too.
- **No completion.** There is no shell completion, and help text is the only discoverability,
  so it carries the examples.
- **Clumped is the default, so `top-hits` refuses on every Store without stored Clumps.** That
  is every 0.4.0 Store until opengwas/opengwasdb#570's milestone is met.
- **ogquery#33's stopgap**, `/data/opengwasdb/ld-clump-panukb/clump_panukb.py`, has a README
  pointing to the command since #43. It moves to `ogquery clump` with the reshape.
- **Acceptance:**
  - every verb works on a published 0.4.0 Store of each layout it serves;
  - each refusal in decision 27 is observed;
  - `top-hits --unclumped | clump -` reproduces `top-hits` on a completed Store;
  - `catalog build` on a copy of two Stores matches the Artifact Root's catalogue rows for
    them.

## Amendment: settled before the build (10 Dec 2026)

The owner settled these on 10 Dec 2026, when #33 was split into tickets, after the design was
checked against `main` and the Artifact Root's catalogue. Each overrides the decision it names.

- **No stale-catalogue check for now (decisions 9 and 27).** The catalogue's `stores` table holds
  no Release ID to compare against, and rebuilding a catalogue is fast. Decision 9 is deferred,
  and decision 27's stale-catalogue refusal goes with it. What a verb answers is always read from
  the Store itself: an ID names `<root>/<OGS-ID>/store.opengwasdb`, and each row's columns come
  from that Store. Only what is read from the catalogue can be out of date: `stores`, `catalog`,
  `analyses` and `info`'s catalogue row. Adding the check later needs a Release ID column in the
  schema.
- **A verb across several Stores skips the Stores that cannot answer it (decisions 1, 5 and 6).**
  With no `-s`, a GWAS verb asks every served GWAS Store. A Store whose layout cannot answer the
  verb is skipped: `cis` on a Dense or Hybrid Store, `rho` on a Ragged one, `--subset` on a
  Ragged one. One stderr line names the Stores skipped and why. A Store named with `-s` that
  cannot answer is still refused by name (decision 1). Where no Store can answer, the call is
  refused.
- **The LD Store for `--ancestry` (decisions 5 and 11).** It is the catalogue's default for that
  ancestry where one is marked. Otherwise it is the one `ld_resources` row of kind `ld_store` and
  status `served` for that ancestry. With none or several, the call is refused, naming the
  candidates and `-s`. Against a catalogue without the registry tables, decision 11 stands.
- **Where a catalogue lives (decision 8).** IDs are read from `ROOT/catalog/current/catalog.sqlite`.
  `catalog build DIR` writes that same path, `DIR/catalog/current/catalog.sqlite`, replacing the
  file atomically, so `--root DIR` reads what it built. Where `DIR/catalog/current` is a symbolic
  link, the root's catalogue is versioned by opengwasdb-stores, and `catalog build` refuses,
  naming `build_catalog`.
- **What the builder writes, with the registry and without it (decisions 10 and 11; #55).** The
  owner's condition is compatibility: the Artifact Root's catalogue, rebuilt through ogquery's
  builder by opengwasdb-stores' `build_catalog` (opengwas/opengwasdb-stores#614), keeps today's
  schema and rows, and #52's reader reads it unchanged.
  1. The builder writes today's DDL verbatim: the six tables with every constraint, the two
     views and the FTS5 index. A test pins it against a copy of the Artifact Root's
     `sqlite_master`.
  2. What only the registry knows is an input to the public `ogquery.catalog.build_catalog`,
     never guessed: the `analyses` columns no `analyses.tsv` carries (`status`, `listed`,
     `source_label` and nine more), the `stores` columns no manifest carries, `selection`,
     `counts`, `ld_resources` and the registry's `catalog_meta`. So are `stores.reference_assembly`
     and `stores.n_associations`, which today's catalogue reads from the registry (NULL and the
     Validation Record's count today), so that its rows stay today's. The Store gives the rest,
     and `id` and `store_id` follow from it.
  3. `catalog build DIR` has no registry input, so it cannot fill `status`, `trait_class` or
     `label_from_source` without inventing data (4,443 molecular Analyses have no `trait_chr`).
     Its catalogue drops NOT NULL on those three and is otherwise the same DDL. It writes NULL
     in every registry column but `listed`, which is 1, so nothing is hidden, and
     `reference_assembly` and `n_associations`, which it reads from the manifest (the latter
     where its provenance records one, as a Ragged release's does). `catalog_meta` marks it
     (`registry` = `none`).
  4. Without the registry each LD Store or Genotype Store under `DIR` is an `ld_resources` row
     keyed by its label, its path under `DIR` less `.store`, unique by construction (the
     published EUR LD Store and Genotype Store share a directory name). Its `kind`, `ancestry`,
     `location` and limits come from its provenance and `LDStore`; nothing is marked default. On
     the marker, the reader applies decision 11: `-s LABEL` names a store by its label, where
     LABEL is no path, and `--ancestry` picks the only row of kind `ld_store` for that ancestry,
     whatever its status, as the registry's rule does. A Genotype Store is named with `-s`.
- **`n_in_clump` counts the hits that pass the threshold (decision 23).** Filtering the stored
  5e-8 Clumps to a stricter threshold then gives exactly what clumping from scratch at that
  threshold gives, with the stored Clumps' configuration. Under `--unclumped` at a threshold
  looser than 5e-8, a hit no stored Clump holds has NA in `lead_cpra`, `r_with_lead`,
  `n_in_clump` and `ld_store`.
- **Exit codes (decision 28).** 1 means only that every identifier asked for missed. An empty
  answer to a question that names no identifier is 0: no Top Hits at a threshold, an empty
  region, an `analyses` search that matches nothing. A malformed identifier is a refusal, so it
  exits 3 (decision 27).
- **`top-hits --threshold` defaults to 5e-8 (decision 21; the owner, 10 Dec 2026).** That is the
  stored Clumps' tier, so the default is the one threshold the clumped answer exists at, and
  `top-hits --unclumped | clump -` reproduces it.
- **A Ragged Store scans for a threshold above its highest tier (decision 21; the owner,
  10 Dec 2026).** Dense and Hybrid refuse, naming the tiers. A Ragged Store answers any threshold
  exactly, as the library does. It stores no Clumps, so only `--unclumped` answers there, and the
  clumped default is refused (decision 22).
- **The clumped default keeps the hits no stored Clump holds (decision 22).** It drops only the
  members of a clump. A Clump Lead and a hit with no clump (absent from the LD Store, imputed, or
  ambiguous) are rows, the latter with NA in `lead_cpra`, `r_with_lead`, `n_in_clump` and
  `ld_store`, so a strong hit with no LD is never hidden. An Analysis with no stored Clumps is
  refused by name when it was named; when none was named it is skipped, one stderr line naming
  it.
- **`--window` (decisions 24 and 25).** `clump` and `proxies` take their distance as `--window
  500kb` or `--window 8mb`, in `kb` or `mb`; a bare number is a usage error (exit 2). It replaces
  #46's `--kb` (the owner, 10 Dec 2026).
- **`clump`'s status adds `unled` (decision 24).** A hit with p1 < p ≤ p2 that no lead reaches
  (only when p1 ≠ p2).
- **p prints to six significant digits (decision 20; #48).** It is worked out from log10 p, so a p
  below the range of a double still prints (`3.2e-412`), with trailing zeros trimmed. Two digits
  would print 5.02e-8 as `5.0e-08`, which reads as passing 5e-8. Under `--format json`, `p` is a
  string, for the same reason, and `log10_p` is a number.
- **A bug exits 70 (decision 28; #48).** sysexits' `EX_SOFTWARE`, since 1 already means "nothing
  found". `--debug` shows its traceback.
- **A stdout closed early, as by `| head`, is not an error.**
- **`clump` takes one Analysis at a time (decision 24; #49).** One clump is of one Analysis, so
  hits from several are refused, naming the fix: keep one `analysis_id`.
- **With no `-s`, clumped `top-hits` skips a Store without stored Clumps** (as an Analysis without
  Clumps is skipped), one stderr line naming it. Named with `-s`, it is refused (#54).
- **What `stores` hides (decision 12; #52).** A GWAS Store's `status` is its Release Status
  (`validated`, `superseded`, …). Whether it is listed is the registry's `selection` decision,
  whose reason is `reason`. `--all` adds the excluded Stores and the retired LD resources.

## Columns, as built

Each list is in order and pinned by a test (decision 29). A GWAS verb's rows are the association
schema (decision 18). Where a verb asks several GWAS Stores, `store_id` is the first column.

| Verb | Columns |
|---|---|
| `lookup`, `phewas`, `gwas`, `region`, `cis` | the association schema |
| `top-hits` | the association schema, then `lead_cpra, r_with_lead, n_in_clump, ld_store` |
| `clump` | KEY, `input_key, p, score, status, lead, r_with_lead, signed_for, lead_signed_for, reason, normalised` |
| `proxies` | KEY, `input_key, proxy_`KEY`, r, r2, distance, signed_for, proxy_signed_for, normalised` |
| `ld` | `a, b, r, a_signed_for, b_signed_for` |
| `ld --square` | KEY, `signed_for`, then one column per variant |
| `rho`, `rho --row`, `rho --matrix` | `store_id, a, b, rho, support` |
| `rho --square` | `store_id, analysis_id`, then one column per Analysis |
| `variants` on a GWAS Store | `store_id, chromosome, position, cpra, ref, alt, rsid` |
| `variants VARIANT…` on an LD or Genotype Store | `variant, held` |
| `variants --region` on an LD or Genotype Store | `chrom, position`, KEY and its alleles and frequency (below) |
| `stores` | `id, kind, label, status, ancestry, layout, n, completion_state, has_hm3, has_rho, location, reason` |
| `analyses` | `id, store_id, analysis_id, analysis_label, trait_ontology_id, trait_ontology_label, ancestry, sample_size, n_cases, n_controls, stored_effect_scale, consortium, first_author, publication_pmid` |
| `info`, `catalog` | a record, one `field value` line per field (one JSON object under `json`), not a table |

KEY is the LD Store's identity column: `cpra` (with `ref, alt, alt_frequency`) on a Store keyed by
CPRA, `alid` (with `a1, a2, a1_frequency`) on a Store keyed by sorted alleles. `signed_for` names
the allele r is signed for. `normalised` names what was changed to match the Store's keys, such as
a CPRA's alleles swapped. A miss, an absent variant and the counts go to stderr, never into these
columns.

## Amendment: `n_basis` in the association schema (20 Dec 2026)

For [opengwas/ogquery#66](https://github.com/opengwas/ogquery/issues/66), under
[opengwas/opengwasdb#579](https://github.com/opengwas/opengwasdb/issues/579). A Dense or Hybrid
Store Release that keeps per-variant N answers `n` with `n_basis`, where that `n` came from:
`stored`, `fallback` (a `variant_level` row with no stored N, which reads the Analysis's
`sample_size`) or `analysis_level` ([ADR 0006](./0006-n-from-dense-and-hybrid-releases.md)). An
`n` printed without its basis would show a fallback as if it were stored, so decision 18's schema
gains `n_basis`, after `n`:

`store_id, analysis_id, analysis_label, rsid, chromosome, position, cpra, ref, alt, z, se, beta,
p, log10_p, eaf, n, n_basis, r2_pred, effective_n, association_status`.

As decision 18 says of every column, it is NA where a Store lacks it: on a Ragged Store, whose `n`
plane is its only N, and on a Store that keeps no per-variant N. `top-hits` adds its four columns
after it as before (decision 23), and `clump` reads its input by column name, so `top-hits
--unclumped | clump -` is unchanged. The header change is `breaking` (decision 29).

## Amendment: effect labels in `ogquery analyses` (30 Dec 2026)

opengwasdb ADR 0128 lets a Store say what an Analysis's beta means beyond its scale: the unit of
an effect in `source_units`, whether it is additive or an interaction and with which exposure, and
whether it came from MTAG or Genomic SEM. opengwasdb-stores ADR 0047, accepted by the owner, has
every such Analysis answered as any other, and labelled rather than left out. So `analyses` lists
five more columns, after `publication_pmid`:

`effect_unit, effect_type, effect_exposure, effect_exposure_unit, effect_derivation`.

Each is NA where the Store or the catalogue has none, which means not known: a blank `effect_type`
is not `additive`. `catalog build` carries them from each Store's `analyses.tsv`. The association
schema does not change: it carries no scale, and these say what the scale means. The header
change is `breaking` (decision 29).
