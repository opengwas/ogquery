**A query opens an Indexed Variant Subset once.** `analysis(..., indexed_subset=...)` opened the
subset, and validated it against its release, again for every Analysis asked. It is now kept with
the open query, as its other readers are. On the contract bundle's Hybrid, a digest walk, which asks
its subset eight times, takes 2.0 s, from 4.0 s. A subset that is refused is still refused each time.
