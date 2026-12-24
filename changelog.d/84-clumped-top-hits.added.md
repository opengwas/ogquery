- **`ogquery.clumped` answers clumped top hits as the Data API does, so ogdb-api and a Local Source
  call one implementation (opengwas/ogquery#84; ADR 0002, amended).** `answer(query, analyses)`
  returns each Analysis's Clump Leads, strongest first, and a report: stored or computed, the
  configuration, and the counts of hits the LD resource does not hold. Stored Clumps answer an
  Analysis where they were made at the settings and with the LD resource asked for; any other is
  clumped on the fly in `ld_store` or its ancestry's of `ld_stores`, an unset window capped at the
  resource's far_bp, or refused with `RefusalReason.LD_RESOURCE_REQUIRED`, `Refusal.analyses` naming
  it. Its stages, `recorded`, `describe`, `plan` and `read`, are public and pass plain values, so each
  can run in its own process. A parity table that ogdb-api `b1cd167`'s own app wrote holds it to the
  API's answers.
