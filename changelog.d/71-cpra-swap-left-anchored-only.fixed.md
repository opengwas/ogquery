**A CPRA LD Store reports a missing pure left-anchored insertion or deletion Absent where it
holds only the other of the two** (`8:19976821:TCA:T` against a held `8:19976821:T:TCA`,
`9:133270497:GA:G` against `9:133270497:G:GA`), rather than refusing it as `ReversedSnv`:
the two are different variants at the same reference base (opengwas/ogquery#71,
opengwasdb#462), found clumping OGS-00032 and OGS-00033 rebuilt with per-variant N
(opengwas/opengwasdb#579). A substitution's or an MNV's swap, a complex unequal-length
replacement's (`AC:G` against `G:AC`) and a right-anchored indel's (`AG:G` against `G:AG`),
whose swap names another reference base at the position, are still refused as `ReversedSnv`.
