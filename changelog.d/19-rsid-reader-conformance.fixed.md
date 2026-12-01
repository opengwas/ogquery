Format 0.4.0 rsid lookups now search the integer index once and walk any
adjacent matches. An absent number also searches the alias index. A merged
number then searches the integer index for its current number. Opening a
Hybrid or its Dense Component checks the root's four rsid files against its
dbSNP declaration. A release with neither can still be read by CPRA until
the #524 stage B writers land (opengwas/ogquery#19, ADR 0110).

In pinned synthetic lookups at the Stage A OGS-00011 projected index sizes,
a single-row hit fell from 5.88 to 4.97 µs and a merged rsid from 12.85 to
10.69 µs. A 0.4.0 Hybrid and its Dense Component must both use CPRA format,
and any declared rsid path that is a directory is refused at release open.
