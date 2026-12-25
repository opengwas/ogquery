- **`ogquery.genome.write_byte_genome_from_fasta(fasta, path)` builds a Byte Genome from a GRCh38
  FASTA, without pysam (opengwas/ogquery#62, ADR 0003).** The FASTA may be plain, gzipped or
  bgzipped, needs no index, and may hold its chromosomes in any order and other contigs besides.
  From UCSC's `hg38.fa.gz` it writes the same bytes as opengwasdb's `derive-byte-genome`, in 39 s
  and 128 MiB of memory; it needs 6.2 GB of disk while it runs and leaves 3.1 GB. A FASTA that
  is not GRCh38, or lacks one of its 25 primary contigs, raises `RefusedFasta`, whose `reason` says
  which. `check_assembly=False` skips that check, for a part of GRCh38 or a test's own sequence.
