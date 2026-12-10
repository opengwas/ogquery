# The command line is ogquery's, and uses argparse

## Status

Accepted with [opengwas/ogquery#42](https://github.com/opengwas/ogquery/issues/42), part of
epic [opengwas/ogquery#37](https://github.com/opengwas/ogquery/issues/37). #33 left where the
command line lives open; the owner ruled it on #42.

**Superseded in part** by [ADR 0005](./0005-the-ogquery-command-line.md) (opengwas/ogquery#33),
which the owner accepted on 10 Dec 2026. Commands are flat verbs with the store type detected,
not grouped by Store kind under `ogquery ld …`. A refused request exits 3, and 2 is left to usage
errors. The rest stands: the command line is ogquery's, on `argparse`, and each command calls
the library's public owners and derives nothing of its own.

## Context

#33 clumped a list of hits against two LD Stores and found each store's limits only by
triggering Refusals: both refuse the usual MR request, r² 0.001 within 10,000 kb. A user needs a
command that shows the limits before running anything, and later commands that clump, find
proxies and read matrices from a file of hits. ogquery's README says most users install
opengwaspy, so the command line could have lived there. But ogdb-api and opengwasr read through
ogquery, not opengwaspy, and the command line is a thin layer over ogquery's own library.

## Decision

- **The command line lives in ogquery**, as `ogquery/cli.py`, installed as one entry point,
  `ogquery` (`[project.scripts]`). Each command calls the library's public owners (`ogquery.ld.open`
  and `LDStore`'s properties and queries) and derives nothing of its own: a value a command
  prints is the value a library caller reads.
- **It uses `argparse`**, from the standard library, so a Clean Install still needs only numpy,
  zarr and numcodecs (ADR 0001). The import-boundary test
  (`tests/unit/test_store_reader_imports.py`) covers `ogquery.cli` as every other module.
- **Commands are grouped by Store kind**: `ogquery ld …` for LD Stores and Genotype Stores. The
  first is `ogquery ld info STORE [--json]`.
- **A refused request exits 2** with the library's message on stderr: a Refusal, an
  `InputError` (an unopenable store among them), a missing `http` or `genotype` extra, whose
  message names it, and an `OSError` raised while opening the store (a path the system cannot
  open, an unreachable URL). 2 is what opengwasdb's command line and argparse's own usage errors
  exit with. Any other exception propagates: it is a fault, not an answer.

## Consequences

- A command and its library call cannot disagree on a limit: `ogquery ld info` prints
  `LDStore.t_partner`, `t_far`, `t_far_of`, `near_bp`, `far_bp`, `chromosomes`,
  `cpra_normal_form` and `provenance`, so `t_partner` and `chromosomes` became public properties.
- A store with no Partner Rows, as every 0.1.0 LD Store, still has its other limits shown:
  `ld info` shows its `t_partner` absent, with the reason, rather than exit on its refusal.
