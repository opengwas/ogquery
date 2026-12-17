**An imputed row whose release records `completion_reference_n` but leaves it blank, or
spells anything but a positive number there, is refused by name (`MissingSampleSize`,
naming the Analysis and the recorded text) on every read that returns it, rather than
given an `effective_n` from the `sample_size` its completion did not scale it to**
(opengwas/ogquery#66, opengwas/opengwasdb#579, #587). A completion since the 14 December 2026
ruling writes the column for every Analysis, blank only where it did not complete one, so
an Analysis that was not completed still reads its observed rows. A release without the
column was completed before the ruling, at `sample_size`, and reads as before.
