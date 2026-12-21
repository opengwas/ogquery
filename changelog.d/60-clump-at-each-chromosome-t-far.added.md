- **`LDStore.clump(..., r2=None)` and `LDStore.proxies(..., r2=None)` answer at each named
  chromosome's own `t_far_of`, including chromosomes named only by Absent keys, in one query pass
  (opengwas/ogquery#60).** `Clumps.r2` and `Proxies.r2_min` retain the requested scalar (None for
  this mode), and both results gain `r2_by_chromosome` in store chromosome order, populated for
  explicit thresholds too. Explicit-threshold behaviour and refusals are unchanged. On 3,000 real
  HGDP+1kGP variants across chromosomes 22, Y and MT, the one-call clump took 0.818 s against
  0.754 s summed over three explicit calls (8.6% overhead, within the 10% budget), with 894 Partner
  Rows read by each; the 200-key proxies query took 13.43 s against 13.69 s, reading 200 rows each.
