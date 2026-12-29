- **A banded read's worker whose exit hangs no longer holds the read for ever.** A worker
  that had returned all its bands could wait for good as it exited: on a copy of a lock
  another thread of its parent held as `pooled` forked it (a process pool's wakeup, or
  stderr's buffer while a log line was written), and `pooled`'s join waited with it.
  opengwasdb's OGS-00011 splice stood still 1 h 56 min on one such worker (28 Dec 2026).
  Each band worker now forgets its parent's process pools as it starts, so the first of
  those locks is never waited on. And each ends its own exit `banded.EXIT_GRACE_SECONDS`
  (60 s) after it begins, should something else hold it, and `pooled` names in a warning
  each worker so ended. A worker at work is not touched. A worker that cannot set that
  timer, such as one forked after its program's main thread had finished, reads without
  it. A `read` must not leave a thread of its own at work when it returns.
