Format 0.4.0 rsid lookups now search the integer index once and walk any
adjacent matches. An absent number also searches the alias index. A merged
number then searches the integer index for its current number. Opening a
Hybrid or its Dense Component checks the root's four rsid files against its
dbSNP declaration. A release with neither can still be read by CPRA until
the #524 stage B writers land (opengwas/ogquery#19, ADR 0110).
