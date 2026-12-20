**A Store whose `encoding.n` plan declares no `kind`, such as `{}`, is refused when it opens,
exit 3 with the reason on one stderr line and nothing on stdout** (spec §6a;
opengwas/ogquery#66). `NEncoding.from_manifest` raised `KeyError`, so every verb on such a
Hybrid or Ragged Store exited 70, as a bug; it now raises `UnsupportedEncoding`, as it does
for a plan declared `null` and as `NGridEncoding.from_manifest` does for a grid with no
`kind`. A valid plan reads as before.
