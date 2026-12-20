**An LD Store read holds one batch of chunks at a time whichever thread runs first**
(ld-store §10, ogld#32; found by opengwas/ogquery#66's Windows CI, Python 3.12). zarr's event
loop thread still held the list a batch was read into while it finished handing it over, so
where the reading thread ran on first, as on Windows, it fetched the next batch with the last
one alive: up to twice the bytes `_FETCH_BYTES` allows in flight. `location._fetched` now empties
that list once it has taken the batch's pieces. Answers are unchanged.
