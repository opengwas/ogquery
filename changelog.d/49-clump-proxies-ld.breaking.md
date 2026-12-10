- **`ogquery ld clump|proxies|matrix` are now the flat `ogquery clump`, `ogquery proxies` and
  `ogquery ld`, and print one table on stdout instead of writing `OUT_PREFIX.*.tsv` files.**
  `clump -s STORE FILE` (`-` is stdin) prints one row per input hit, in input order: its lead, its
  r with the lead, the allele each r is signed for and a `status` (`lead`, `clumped`, `below_p2`,
  `unled` or `absent` with its `reason`), the counts on stderr. It reads the columns `top-hits`
  prints (`cpra`, `p` or `log10_p`, `z`), ranking by |z| or else log10 p, and defaults to the
  stored Clumps' configuration: r² = the store's `t_far`, 8,000 kb, p1 = p2 = 5e-8. `proxies
  VARIANT...` prints one row per pair, `ld VARIANT...` one `a, b, r` row per pair, or `--square`
  the labelled matrix, or `ld --region CHR:START-END` a region's. Distances are `--window 500kb`
  or `8mb` (a bare number is exit 2), replacing `--kb`. Variants come as arguments or
  `--variants-from FILE`; a key in either allele order is still read and its change recorded.
  `proxies` and `ld` exit 1 when every variant asked for is absent (opengwas/ogquery#49; ADR 0005,
  decisions 14, 24-26).**
