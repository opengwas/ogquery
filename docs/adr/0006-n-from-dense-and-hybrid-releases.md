# `n` and `n_basis` from a Dense or Hybrid Store Release

## Status

Accepted on 12 Dec 2026, for [opengwas/ogquery#66](https://github.com/opengwas/ogquery/issues/66),
under epic [opengwas/opengwasdb#579](https://github.com/opengwas/opengwasdb/issues/579). The result
contract grows by one key, `n_basis`, so it is recorded here.

## Context

opengwasdb ADR 0117 (#585, #586) lets a 0.4.0 Dense component keep the per-variant N of each
Analysis whose source N varies (`sample_size_scope=variant_level`). The N sits in an `n` grid
(`encoding.n_grid`) with one column per such Analysis. A Hybrid keeps its N in both
components: its Dense Component's grid holds the panel rows, and its root's Ragged Overflow
`n` plane (`encoding.n`) holds the off-panel rows (spec §6a). Every other Analysis stores no
N, and its `sample_size` (spec §8) is all there is to say.

A Ragged release has returned `n` since ADR 0067: its plane decoded, NaN where the build was
given no N. ogquery returned nothing for a Dense or Hybrid release. OGS-00011's repair keeps
per-variant N in place, and the repair's own verification has to be able to read it back.

## Decision

1. **When `n` appears.** A Dense release that declares an `n` grid, or a Hybrid whose Dense
   Component declares one and whose root declares an `n` plane, returns `n` and `n_basis`
   on every result, empty ones included. A release that declares neither answers exactly as
   before, with no `n` key. A Ragged release is unchanged: it returns `n` from its plane, and
   no `n_basis`.
2. **Values, one rule per row.**
   - A row of a `variant_level` Analysis returns its stored N, with basis `stored`.
   - Where that row's stored N is missing, it returns the Analysis's `sample_size`, with basis
     `fallback`.
   - A row of any other Analysis returns its `sample_size`, with basis `analysis_level`.
   - A `sample_size` that is missing, or not a positive finite number, is NaN. No value is
     invented.
3. **`n_basis`** is a new result key: an object array of the labels `stored`,
   `analysis_level` and `fallback` (`ogquery.associations.record.NBasis`). A resolved row
   carries it as a column, beside `n`.
4. **Applied once.** The rule runs once per answer, after its rows are chosen
   (`_StoreQueryBase._with_n`, beside `_with_scores`). A Hybrid applies it to the merged
   answer, so a Dense row and an Overflow row follow the same rule. Its Dense Component's own
   query never applies it.
5. **What is read.** A row of an Analysis that is not `variant_level` reads no N array. A
   `variant_level` row reads only the grid columns of `variant_level` Analyses
   (`DenseNGrid`), as a compact cross by `oindex` or as points by `vindex`, never whole rows.
   A Hybrid's Overflow reader reads no `n` plane, and no by-variant copy of it
   (`CsrReader(read_n=False)`): a Hybrid's `n` is decided once, on the merged answer, so the
   Overflow reading the plane on every row would read N an unflagged Analysis never uses,
   and hand back an `n` the merge then has to discard. A `variant_level`
   Overflow row's N is gathered at its flat position in the plane by the sequence's own
   reader, the one gather Ragged uses (`RaggedCSRReader.n_pairs(strict=True)`). A Ragged
   release reads its plane on every read, as before.
6. **A damaged release is refused, never defaulted.** These are refused when the facade
   opens:
   - a grid column for an Analysis that is not `variant_level`;
   - a `variant_level` Analysis with no column;
   - in any 0.4.0 Dense or Hybrid release, N declared or not, a `sample_size_scope` that is
     neither `variant_level` nor `analysis_level`, blank included. One parser,
     `AnalysesIndex.variant_level`, reads the scope for every check;
   - a declared grid, plane or by-variant `n` copy that is absent, or has the wrong shape or
     dtype; and a grid whose `fill_value` is not `N_MISSING`, which would read an unwritten
     cell as a count;
   - a Dense release, or a Hybrid's Dense Component, that declares a Ragged-style
     `encoding.n`;
   - a Hybrid that declares N in one component only, or declares `n_grid` at its root;
   - in a 0.4.0 release that declares no N, a `variant_level` Analysis.

   A release that declares no N and states valid scopes answers exactly as before.

   Two faults are refused on the read that meets them:
   - a code of 0, which is no sample size (spec §6a), in the grid or the plane. One decoder,
     `encoding.codec.decode_sample_sizes`, decodes both;
   - on a flagged Overflow read, an Overflow row whose pair the sequence does not hold, which
     is a by-variant entry the sequence lacks. An unflagged read reads no N, so it does not
     meet this fault.
7. **`effective_n`** (spec §12.2) is untouched, and is never returned as `n`.

## Consequences

- Every Dense or Hybrid answer of a release with N carries two more keys, so their digests
  change. opengwasdb regenerated its contract bundle with this reader (0.4.0 bundle 6,
  opengwasdb `ae7b8dd4`), so ogquery's copy of `dense_observed` and `hybrid_observed`
  compares `n` and `n_basis` with the rest of each answer. From bundle 8 (opengwasdb
  `2c068160`) the completed releases keep `b`'s N too, and the release without N is a copy
  with its grid removed (`tests/unit/test_n_dense_hybrid.py`, `_without_n`). Bundle 8's
  answers had been written by a reader whose fallback `n` was the Analysis's
  `completion_reference_n`, against §2 and §7. Bundle 9 (opengwasdb `c80a67c3`, #597) is
  regenerated with the corrected reader, and in it only `n` moves: `b`'s fallback rows in
  `dense_completed` and `hybrid_completed` read 10,000, not 9,800.
- A Hybrid had no Overflow `n` plane before #586. Its Overflow therefore reads the plane
  only for `variant_level` rows, so an unflagged Analysis costs what it did before.
