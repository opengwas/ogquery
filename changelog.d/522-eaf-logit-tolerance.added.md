- **`array_differences(eaf_logit_tolerance=)` compares `eaf` in logit (opengwas/opengwasdb#522,
  ADR 0109 §5 / D2).** Two releases agree on `eaf` where `|logit(a) - logit(b)| <= δ` for a pair
  strictly inside (0, 1), computed in float64; the subtraction of `eaf_tolerance` is looser near
  0 and 1. 0 and 1 agree only with the same value, a value outside [0, 1] agrees with nothing,
  and NaN and infinity keep their rules. A float wider than float64 differs. Zero turns a tolerance off; two non-zero tolerances, or one
  that is not finite and non-negative, are refused. `eaf_tolerance` and every other field are unchanged.
