**A CPRA LD Store reports a missing CPRA Absent where it holds the swapped one only for a
pure left-anchored insertion or deletion** (`9:133270497:GA:G` against a held
`9:133270497:G:GA`), the two being different variants at the same reference base
(opengwas/ogquery#71, opengwasdb#462). A complex unequal-length replacement (`AC:G`
against `G:AC`) or a right-anchored indel (`AG:G` against `G:AG`), whose swap names
another reference base at the position, is refused as `ReversedSnv` again, as a
substitution's and an MNV's are; the integration fix of opengwas/opengwasdb#579 had let
every unequal-length swap through.
