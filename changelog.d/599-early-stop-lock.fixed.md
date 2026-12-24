- **A banded read that stops early no longer waits for ever (opengwas/opengwasdb#599).** When
  one band failed, or the caller stopped reading, the pool could kill a worker that was sending
  its own band. The dead worker kept the result queue's lock, and the read hung on it instead of
  raising its error. The workers are now stopped only while none of them is sending.
