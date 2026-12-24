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

Before asking, see what a store holds and the limits a request against it must respect:

```bash
ogquery info -s tests/ld/data/test-panel/store          # --format table|tsv|json
ogquery info -s tests/contract/releases/dense_completed
```

`info` detects the store's kind. For an LD Store or a Genotype Store it prints `t_partner`
(the smallest r² within `near_bp`), `t_far` (beyond it, and `t_far_of` each chromosome whose
own differs), `near_bp`, `far_bp`, the chromosomes held, the CPRA normal form and the
provenance; `LDStore` has each as a property. A store with no Partner Rows shows `t_partner`
as NA, with `t_partner_absent` saying why. For a GWAS Store it prints the manifest's identity,
layout and completion, the Top-Hit tiers, the tier whose Clumps it declares, its Indexed
Variant Subsets and whether it holds a Rho Matrix.

## Command line

`ogquery VERB [OPTIONS]` reads a Store without writing Python. A verb is named once; the full
design, and each verb's columns, are in [ADR 0005](./docs/adr/0005-the-ogquery-command-line.md),
and every `--help` ends with a worked example.

| Verb | Store | Answers |
|---|---|---|
| `stores` | catalogue | every GWAS and LD resource |
| `catalog` | catalogue | the catalogue's version and counts; `catalog build DIR` makes one from the Stores under `DIR` |
| `info` | either | the catalogue's row joined with the Store's manifest, tiers, Rho, Clumps; an LD Store's limits |
| `analyses [TEXT]` | GWAS | list or search Analyses across Stores |
| `variants` | either | the variants a Store holds, by identifier or region |
| `phewas` | GWAS | variants × all Analyses |
| `region` | GWAS | a region's variants × all Analyses |
| `gwas` | GWAS | Analyses × all variants (`--subset NAME`: an Indexed Variant Subset) |
| `lookup` | GWAS | variants × Analyses |
| `top-hits` | GWAS | hits at a threshold; Clump Leads by default, `--unclumped` for every hit |
| `cis` | GWAS, Ragged | Analyses whose probe or TSS lies in a region |
| `rho` | GWAS, Dense or Hybrid | Rho for pairs, one Analysis's row, or the matrix |
| `clump` | LD | clump a list of hits (a TSV; `-` is stdin) |
| `proxies` | LD | proxies for variants (`--r2` 0.8, `--window` 500kb) |
| `ld` | LD | r between variants, or across a region |

**Options.** `-s STORE` names a Store (repeatable on the GWAS verbs): by path, by catalogue ID
(`OGS-…`, `OGL-…`) or, in a catalogue built without the registry, an LD Store's label. With no `-s`
a GWAS verb asks every served GWAS Store. `--root DIR` (or `OGQUERY_ROOT`) is the Artifact Root
whose catalogue names the IDs: `/data/opengwasdb/stores-0.4.0` on IEU hosts. `--format
table|tsv|json` picks the output: an aligned table of 50 rows on a terminal, every row as TSV
through a pipe, JSON Lines for `json`. `--debug`, before the verb, prints a bug's traceback.

**Exit codes.** 0 answered; 1 every identifier asked for missed; 2 a usage error; 3 refused, with
one stderr line naming the problem and the fix and no traceback. Anything else is a bug: exit 70.
A Store whose damaged N metadata or stored N the library refuses, or whose imputed row has no
usable reference N, is refused so, and nothing of its answer is printed.

**Sample sizes.** Every GWAS verb prints the one association schema ([ADR
0005](./docs/adr/0005-the-ogquery-command-line.md), decision 18 as amended): `n` is the observed
sample size and `n_basis` where it came from, `stored`, `fallback` or `analysis_level`, on a
Dense or Hybrid Store that keeps per-variant N (ADR 0006); `n_basis` is NA on a Ragged Store,
whose `n` is its `n` plane's, and both are NA on a Store that keeps no N. `effective_n`, on an
imputed row only, is never printed as `n`.

```bash
R=/data/opengwasdb/stores-0.4.0
ogquery stores --root $R
ogquery analyses BMI --root $R
ogquery phewas rs1234 --root $R
ogquery top-hits --root $R -s OGS-00013 GCST90475105
ogquery top-hits --root $R -s OGS-00013 GCST90475105 --unclumped | ogquery clump --root $R -s OGL-00008 -
```

The last line clumps every hit against the AFR Genotype Store the stored Clumps were made with,
and reproduces the stored Clump Leads. `clump` reads `alid` or `cpra`, `p` or `log10_p` and
optionally `z`, so `top-hits --unclumped` is read as it is; its defaults are the stored Clumps'
configuration (r² the store's `t_far`, 8,000 kb, p1 = p2 = 5e-8). Hits of one Analysis at a time:
a table with an `analysis_id` column holding several is refused.

## Develop

```bash
pixi run -e test test              # the whole suite, with the `http` and `genotype` extras
pixi run -e test-nohttp test -m "not http and not genotype"   # and without them
pixi run -e test-nogenotype test -m "not genotype"            # without `genotype` alone
pixi run -e test contract          # the contract bundle alone
pixi run -e dev lint               # ruff; `typecheck` is mypy --strict
pixi run -e dev contract-check     # tests/contract is opengwasdb's bundle
```

Or, without pixi: `pip install -e ".[test,http,genotype]"` and `pytest -n auto`.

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
