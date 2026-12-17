# ogquery

The light, read-only query package for OpenGWAS **GWAS Stores** and **LD
Stores**. It is the **Store Reader**: the one read path that the OpenGWASDB
builder and validator, the Data API (ogdb-api), opengwaspy and opengwasr all use.

- **Dependencies:** numpy, zarr and numcodecs only. No pysam, no SQLite, no
  scipy or pandas, nothing to compile. It runs on Linux, macOS and Windows, on
  Python 3.12 to 3.14.
- **Reads** Store Releases of format `0.3.0` on its own, and `0.2.x` ones when
  given a reader for their Store Variant Table (below).
- **Contract:** the Store Reader contract bundle (`tests/contract/`): eleven
  small releases and what the Store Reader must answer on each, which any
  reader, including a future Rust core shipped inside the same wheels, must
  reproduce.

Most users never install ogquery by name. They install
[opengwaspy](https://github.com/opengwas/opengwaspy), whose Local Source reads
through it, or [opengwasr](https://github.com/opengwas/opengwasr), which reaches
it through opengwaspy.

## Install

```bash
pip install ogquery              # local Stores
pip install 'ogquery[http]'      # and Stores served over HTTP(S)
pip install 'ogquery[genotype]'  # and Genotype Stores (Linux and macOS)
```

It installs numpy, zarr, numcodecs and their own dependencies, all as wheels.
The `http` extra adds fsspec and aiohttp, which zarr reads a URL with; without
it, opening an `http(s)://` Store raises `ogquery.opening.HttpExtraMissing`,
naming the extra. The `genotype` extra adds pgenlib and threadpoolctl, which a
Genotype Store's answers are computed with; without it, opening one raises
`ogquery.opening.GenotypeExtraMissing`, naming the extra. pgenlib publishes
wheels for Linux (x86_64, aarch64) and macOS, on Python 3.12 to 3.14, and none
for Windows, where `pip install 'ogquery[genotype]'` would compile it from
source: CI tests Genotype Stores on Linux (x86_64) and macOS only. It runs no
aarch64 leg for anything, so Linux aarch64's wheels are not tested.

## Open a release

```python
from ogquery.facade import query_release
from ogquery.release import open_release

release = open_release("tests/contract/releases/dense_ranges")
print(release.manifest.format_version, release.manifest.primary_layout)  # 0.3.0 dense

with query_release(release) as q:
    analyses = q.analyses_table()                      # {analysis_index: row}
    phewas = q.phewas("1:1000:A:G")                    # every Analysis, by ALID or rsID
    hits = q.top_hits(threshold=5e-8)                  # in genomic order
    in_range = q.variants_in_range("1", 1, 10_000)     # {variant_index: row}
```

An association answer is a mapping of numpy arrays (`z`, `se`, `beta`, `pval`,
`eaf`, `association_status`, `variant_index`, `analysis_index`); `lookup`,
`analysis` and `range_phewas` are the other shapes (`ogquery.facade`).

A release that keeps per-variant N adds `n`, the observed sample size, and a Dense or
Hybrid one `n_basis` beside it: `stored`, `fallback` (a `variant_level` row with no stored
N, which reads the Analysis's `sample_size`) or `analysis_level` (ADR 0006). A 0.4.0
Reference-Completed release adds `r2_pred` and, on imputed rows only, `effective_n`: the
Analysis's recorded `completion_reference_n` times the score, never returned as `n`.
**Breaking for older completed releases** (opengwas/ogquery#66): one that records no
`completion_reference_n` reads `sample_size` as the reference N only where both rules give
it, where the release keeps no per-variant N or the Analysis is `analysis_level`. Any other
imputed row, and one whose recorded value is blank, cut short or not spelt as opengwasdb
writes it, is refused by name (`ogquery.associations.MissingSampleSize`) rather than given
an `effective_n` the completion did not apply.

**A 0.2.x or 0.1.0 release** answers its variants from `variants.tsv.gz`, a
BGZF/tabix file that needs pysam. ogquery refuses to query one alone, with an
error (`ogquery.release.VariantTableReaderRequired`) naming the release's
`format_version` and how to make it a 0.3.0 release: a **0.2.3** release is
rewritten with `ogdb rewrite-release` (opengwasdb); an earlier one must be
**rebuilt from source**, since the rewrite accepts 0.2.3 alone. opengwasdb
passes a reader for the table, `open_release(path, legacy=...)`, and reads both.

## Query an LD Store

An LD Store holds one ancestry's LD for clumping, proxies and LD matrices
(opengwasdb builds them; `ogquery.ld` reads them, [ADR 0002](./docs/adr/0002-the-ld-read-path-is-ogquery-s.md)).

```python
import numpy as np
import ogquery.ld

with ogquery.ld.open("tests/ld/data/test-panel/store") as store:   # or an https:// URL
    v = store.variants_in("22", 16_000_000, 17_000_000)  # Variants in a range; no r is read
    n = store.count_in("22", 16_000_000, 17_000_000)     # how many, from positions alone
    present = store.has(["22:16021005:C:G", "22:1:A:C"])  # [True, False]
    m = store.matrix(v.alid.tolist())                     # LDMatrix: signed r, NaN unstored
    r = store.region("22", 30_000_000, 1_000_000)         # radius ≤ far_bp / 2
    p = store.proxies(["22:16021005:C:G"], r2=0.2, kb=3_000)       # Proxies
    score = np.linspace(6, 1, len(v))                     # |z| or −log10 p, one per ALID
    c = store.clump(v.alid.tolist(), score, r2=0.01, kb=3_000)     # Clumps, as plink2 --clump
```

A request the store cannot answer exactly raises `ogquery.ld.Refusal`, naming
its reason (`RefusalReason`), and a malformed one `ogquery.ld.InputError`.
Every unstored pair is NaN; only a caller's `fill` replaces it, and the result
records the fill. `variants_in`, `count_in` and `has` read the variant table
alone, so a caller can size a region or check membership before any r is
read; `has` is true exactly where the queries find an ALID present, and an
indel spelt reference first is refused (`ogquery.alid.ReferenceFirstIndel`), as
the queries refuse it.

A **Genotype Store** answers the same queries, computing r on demand from the
pgens it pins (opengwasdb builds it; `ogquery.ld.genotypes` reads it, with the
`genotype` extra), from a local path only: its reader opens the pgens it pins
by path and memory-maps its arrays. `ogquery.ld.open` reads a store's root once
and opens either kind; the answers and refusals are the ones opengwasdb's
reader gives. It reads Genotype Store formats 0.1.0 (sorted keys), 0.2.0 (CPRA keys) and
0.3.0, in which one Store per ancestry holds the autosomes, X, Y and MT, each
chromosome read from its own sample mask with its own n and t_far
(opengwas/opengwasdb#538); a sample outside a chromosome's mask is never read.

Before asking, see the limits a request against a store must respect:

```bash
ogquery ld info tests/ld/data/test-panel/store          # or --json
```

It prints `t_partner` (the smallest r² within `near_bp`), `t_far` (beyond it,
and `t_far_of` each chromosome whose own differs), `near_bp`, `far_bp`, the
chromosomes held, the CPRA normal form and the provenance; `LDStore` has each
as a property. A store with no Partner Rows shows `t_partner: none` and the
rest. A store it cannot open, or one it refuses, exits 2 with the reason on stderr ([ADR 0004](./docs/adr/0004-the-command-line-is-ogquery-s-and-uses-argparse.md)).

Then clump a list of hits against it:

```bash
ogquery ld clump STORE hits.tsv out/bmi --r2 0.001 --kb 8000 [--p1 5e-8 --p2 5e-8]
```

`hits.tsv` is tab-separated with a header: a key column named `alid` or `cpra`, `p`, and
optionally `z`. `|z|` ranks the hits, or `-log10(p)` without a `z` column. `--r2` and `--kb`
have no default; `--p1` and `--p2` go together, as `LDStore.clump`'s `p1` and `p2`, and without
them every present hit is clumped. A key may have a `chr` prefix, `23` for X, lower-case alleles
and either allele order: the store is asked by the key as given, and where it refuses the key as
the other spelling of a variant it spells (`ReversedSnv`, `ReferenceFirstIndel`) the spelling it
names is used. Each change is recorded in the hit's `normalised` column. It writes four files:

| file | contents |
|---|---|
| `out/bmi.leads.tsv` | each lead, strongest first, with the size of its clump |
| `out/bmi.clumped.tsv` | each clumped hit with its lead and its r with that lead, and the allele each r is signed for: the stored A1 in a sorted store, ALT in a CPRA store |
| `out/bmi.absent.tsv` | each hit the store does not hold, with its reason: `variant_not_in_store`, `chromosome_<c>_not_in_store` (an alt contig, Y, MT, X where the store has none) or `chromosome_<c>_unsupported` |
| `out/bmi.unclumped.tsv` | each hit `--p2` left out (`above_p2`) or no lead reached (`unled`) |

An absent hit's LD is unknown: it has not been shown independent. Nothing is written when the
run exits 2: a column named twice exits naming the column; a malformed value, or a p of 0 with
no `z`, naming its line and column; two lines naming one variant the store is asked for, naming
both lines; keys the store refuses otherwise, naming every affected line; and a request the
store's limits refuse, with the refusal. Each output's key column is named as the store names
its keys, `alid` or `cpra`.

Proxies and an LD matrix take the same input, with only the key column read (`p` and `z`, if
present, are ignored), and the same key handling, absent hits and `normalised` column:

```bash
ogquery ld proxies STORE hits.tsv out/bmi --r2 0.8 --kb 10000
ogquery ld matrix STORE hits.tsv out/bmi
```

| file | contents |
|---|---|
| `out/bmi.proxies.tsv` | each query, its `input_key`, each proxy (`proxy_alid` or `proxy_cpra`), the signed r, r², the distance in bp and the allele each of the two r's is signed for (`signed_for`, `proxy_signed_for`) |
| `out/bmi.matrix.tsv` | the signed r of the held variants, in input order, their keys as header row and first column; `nan` where the store does not hold the pair, never filled |
| `out/bmi.keys.tsv` | each held key, as asked (`input_key`), and the allele its r is signed for (`signed_for`) and what changed in it (`normalised`): every r in either file is signed for its key's allele, and a held key with no proxy still shows its record |
| `out/bmi.absent.tsv` | each variant not held, as for `ld clump` but without `p`: `input_key`, the key, `reason`, `normalised` |

`--r2` and `--kb` have no default, and a request the store's limits refuse exits 2 with the
refusal. Each run prints one line to stderr naming each file and its count.

Top Hits come as a TSV on stdout, in genomic order:

```bash
ogquery top-hits RELEASE --analysis ID [--threshold 5e-8]
ogquery top-hits RELEASE --analysis ID --clump [--ld-store STORE] [--r2 R2] [--kb KB]
```

Each row has its key (`alid` or `cpra`, as the release spells it), `z`, `se`, `p` and
`association_status`: the names `ogquery ld clump` reads, so the output can be piped into it
unchanged. A release that keeps sample sizes adds `n` before `association_status` (a Ragged
release's `n` plane, or a Dense or Hybrid release's per-variant N), and a Dense or Hybrid one
`n_basis` beside it; a row with no `n` writes `.`. `--clump` adds `lead_<key>`, the signed
`r`, `clump_status`, `source` (`stored` or `computed`) and `ld_store` (the LD Store's name, `r2`
and `kb`); `lead_<key>` and `r` are empty outside a clump. With none of `--ld-store`, `--r2`,
`--kb` the stored Clumps are read; an Analysis with none and no `--ld-store` is refused.
`--threshold` is the library's 5e-8 if not given. The hits are read from the tightest stored
tier at or above it and cut there, so a Dense or Hybrid release answers any threshold its
loosest stored tier covers and refuses a looser one, and a Ragged release scans for a threshold
it has no tier for. An unknown Analysis; a refused or unopenable release or LD Store, a release
whose query refuses its declarations (a `sample_size_scope` that is neither scope, or N
declared where the layout keeps none) included; an imputed Top Hit whose Analysis records no
usable reference N (`MissingSampleSize`); or `--ld-store`, `--r2` or `--kb` without `--clump`
exits 2 with the reason on one stderr line, and writes nothing to stdout.

A Top Hit whose `p` is missing is written as `nan`, and `ogquery ld clump` refuses that line,
naming it, so such output does not feed `ld clump` unchanged.

## Develop

```bash
pixi run -e test test              # the whole suite, with the `http` and `genotype` extras
pixi run -e test-nohttp test -m "not http and not genotype"   # and without them
pixi run -e test-nogenotype test -m "not genotype"            # without `genotype` alone
pixi run -e test contract          # the contract bundle alone
pixi run -e dev lint               # ruff; `typecheck` is mypy --strict
pixi run -e dev contract-check     # tests/contract is opengwasdb's bundle
```

Or, without pixi: `pip install -e ".[test,http,genotype]"` and `pytest`.

[CONTRIBUTING.md](./CONTRIBUTING.md) is how to contribute,
[AGENTS.md](./AGENTS.md) how work moves, [CONTEXT.md](./CONTEXT.md) the
vocabulary, and [docs/adr/](./docs/adr/) the decisions.

## Releases

Every pull request merged into `main` is a version: `release.yml` tags it
from its changelog fragments, and `publish.yml` publishes it to PyPI by
trusted publishing ([ADR 0001](./docs/adr/0001-ogquery-is-the-store-reader-extracted-from-opengwasdb.md);
opengwasdb ADR 0083).

**Merge with "Create a merge commit"**, never squash or rebase. A squash loses
the history this package carries. A rebase puts each of the branch's commits on
`main`, about 65 for the first merge, which is more than one release run
publishes (`MAX_PLANNED_RELEASES`), so nothing is tagged. Only a merge commit
keeps the history and makes the merge one version.

**The first release.** The first merge skips the repository's first commit
(`a8822a8`, never released) and becomes `v0.1.0`, with a tag and a GitHub
Release. It then dispatches `publish.yml` with `index=pypi`, which publishes
straight to PyPI with no TestPyPI rehearsal (the owner's ruling). If the
trusted publisher is not registered yet, the upload fails at OIDC before
anything reaches PyPI, and the daily run (06:17 UTC) retries with the same
archives. The GitHub environments `pypi` and `testpypi`, limited to `main`, are
the owner's to create; `pypi` must exist before the upload.

## Where it came from

ogquery is opengwasdb's Store Reader, `opengwasdb.store_reader`, moved into its
own package by [ogquery#1](https://github.com/opengwas/ogquery/issues/1)
([ADR 0001](./docs/adr/0001-ogquery-is-the-store-reader-extracted-from-opengwasdb.md)).
It came with its history, extracted from opengwasdb
[`69c29452`](https://github.com/opengwas/opengwasdb/commit/69c2945229070ede4ccf8ced0520b281a87a0d68)
with `git filter-repo`:

| Here | In opengwasdb |
|---|---|
| `ogquery/` | `opengwasdb/store_reader/` |
| `ogquery/digests.py` | `opengwasdb/store/query_digests.py` |
| `tests/contract/` | `tests/store_reader_contract/` (less `generate.py`) |
| `tests/unit/` | nine of `tests/test_*.py`, the Store Reader's own |

**The history starts at opengwasdb#464**, where these files entered
`store_reader/`. Their earlier history -- when the same code lived across
`opengwasdb/query/`, `opengwasdb/store/`, `opengwasdb/encoding/` and the rest --
is opengwasdb's, at
[`c542111c`](https://github.com/opengwas/opengwasdb/commit/c542111c74699a934b5ae5ae9163cce69b814570), the
commit before #464's first. A bare issue number (`#464`) or ADR number in code
that came from opengwasdb is opengwasdb's.

The LD read path came from opengwasdb
[`c8ebe4ca`](https://github.com/opengwas/opengwasdb/commit/c8ebe4ca2e7697f3b723fd89ebb645bb1d221fd4)
as a plain copy, split from its build code by name, so its history there is
opengwasdb's ([ADR 0002](./docs/adr/0002-the-ld-read-path-is-ogquery-s.md)):
`opengwasdb/ld/{format,store,query}/` is `ogquery/ld/{format,store,query}/`,
and its tests and their data are `tests/ld/`.

## Licence

GPL-3.0-only. See [LICENSE](./LICENSE). Copyright © University of Bristol.
Contributions from outside the University of Bristol need a signed
[Contributor License Agreement](./CLA.md).
