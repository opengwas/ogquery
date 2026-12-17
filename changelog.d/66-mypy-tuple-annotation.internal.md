`Associations`' column and key names are annotated `tuple[str, ...]`, so mypy 2.5's
stricter tuple inference no longer refuses `ogquery/associations/record.py` (opengwas/ogquery#66,
PR #72's CI). No behaviour changes.
