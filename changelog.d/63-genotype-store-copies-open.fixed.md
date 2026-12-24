- **A copied or downloaded Genotype Store opens (opengwas/ogquery#63).** An open refused a
  genotype file whose modification time was not the one recorded, which a copy, a download or an
  install changes. It now compares each file's size and not its time. **Check the files' SHA-256
  when you copy or download them:** an open does not, so a file replaced by another of the same
  size is not noticed. The store's `zarr.json` records each file's SHA-256, and opengwasdb's
  validation compares them all.
