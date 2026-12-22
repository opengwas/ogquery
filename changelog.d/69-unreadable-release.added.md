A damaged GWAS Store Release now raises `ogquery.opening.UnreadableRelease`, not a bare
`ValueError`, `json.JSONDecodeError` or `RuntimeError` (opengwas/ogquery#69). This covers a
chunk that fails its checksum or will not decompress, and a `zarr.json` that is not JSON, met
by any public read of the query facade (`analysis`, `phewas`, `range_phewas`, `lookup`,
`range_by_analysis`, `top_hits`, `rho`, `rho_row`, `rho_matrix`, Indexed Variant Subsets
included), by `query_release`, by `open_group`, or by `open_release`'s open-time metadata pass
(a `manifest.json`, a Hybrid's Dense Component manifest, a Top-Hit tier's or Indexed Variant
Subset's `zarr.json`). `OPENING_REFUSALS` includes it, so `ogquery info` on such a release is
refused (exit 3), not an internal error. A release's `.npy` file that is truncated or not an `.npy` file
is `UnreadableRelease` naming it (`ogquery.npy_sidecar.load_release_array`, now the one loader
of a release's `.npy` files), and so is a `manifest.json` that is not UTF-8. It is a `ValueError` subclass, so a caller
that catches `ValueError` today still catches it. Its `path` (and `fields["path"]`) names the
file or array whose read failed, and its `__cause__` is the original error. ogquery's own
refusals (`UnknownAnalysisError`, `IndexedSubsetError`, ...) and any error its own code raises
are not converted: only an error raised inside zarr, numcodecs or json is treated as damage.
A missing chunk is still read as its fill value, because zarr cannot tell it from an empty one.
