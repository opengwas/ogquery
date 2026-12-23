- **`ogquery.ld.operations` answers `matrix`, `clump`, `proxies` and `reflookup` as the Data API
  does, so ogdb-api and a Local Source call one implementation (opengwas/ogquery#80; ADR 0002,
  amended).** Each is three public stages composed, `validate` (`InputError`), `resolve` against a
  store's `Limits` (`describe`) and `answer` (`Refusal`), passing frozen, picklable, JSON-able
  values. Answers, reasons, order of checks and texts are ogdb-api `b1cd167`'s, held by a parity
  table its own code wrote, but for the rsID message, which names no endpoint, and the API's load
  limits, which stay its own. A default window capped by far_bp is far_bp to the bp, without a
  float subclass, and a clump with `r2` unset is one `LDStore.clump(r2=None)` pass. `RefusalReason`
  gains `chromosome_not_held` and `par_variant_on_y`; `judge_partner_request` takes an exact
  `window_bp`. `LDStore`'s answers, refusals and signatures are unchanged. On the HGDP+1kGP EUR
  Genotype Store, validating and resolving a 400,000-variant clump takes 1.99 s, each variant
  validated once, and a 3,020-variant clump over 22, Y and MT adds 0.02 s to `LDStore.clump`'s 0.09 s.
