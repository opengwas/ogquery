- **`write_alid_sidecar` and `write_source_alid_sidecar` take `filenames=`** (opengwasdb #517):
  the CPRA and `source_cpra` sidecars are their layouts under other names, so a 0.4.0 build
  writes them through the same writers (`CPRA_SIDECAR_FILENAMES`,
  `SOURCE_CPRA_SIDECAR_FILENAMES`), never a copy of their save loops.
