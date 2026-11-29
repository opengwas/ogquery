- **`ByteGenome.data_sha256()`: the data file's SHA-256, computed from the bytes the handle
  maps (opengwasdb #517).** As `digest()`, it never returns the sidecar's recorded value, so a
  0.4.0 build records the hashes of the bytes it verified, not a second read of the sidecar.
