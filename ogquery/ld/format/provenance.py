"""The provenance an LD Store carries, and the names of its validation rules (ld-store §7, §12).

The types mirror the JSON object in the root group's `ld_store` attribute key for key, so
mypy holds the builder (ogld#5), the writer (ogld#4) and validation to one shape.
`REQUIRED_KEYS` and `VALIDATION_RULES` are the spec's two tables as data; a test holds
each to its table, so neither can drift from the spec silently.
"""

# No `from __future__ import annotations`: a TypedDict's NotRequired keys must be seen at run
# time, where `__required_keys__` is read (opengwasdb's `provenance.ploidy`, and its writer's
# split of `Provenance` into what a producer gives and what a store derives).
from collections.abc import Mapping
from typing import Final, Literal, NotRequired, TypedDict

FORMAT_VERSION: Final = "0.3.0"

#: The format versions this package reads: `0.1.0`, the stores built before the Partner Rows (no
#: `partners/`; its `clump` and `proxies` read a Proxy Index, which opengwas/ogld#72 removed and
#: nothing here reads now), `0.2.0`, which adds them, and `0.3.0`, which keys variants by CPRA and
#: signs r for ALT (ld-store §13; opengwasdb#462, `ogquery.ld.format.identity`). A store records
#: one, and a reader refuses any other.
READABLE_FORMATS: Final = ("0.1.0", "0.2.0", FORMAT_VERSION)


class Encoding(TypedDict):
    """How the store's `r` arrays hold r (ld-store §3, §7). A store may record any values here;
    `ogquery.ld.format.REncoding.of` says whether this package implements them, and a reader
    refuses
    a store whose encoding it does not (ld-store §13)."""

    r_dtype: str
    r_scale: int
    r_reserved_code: int
    rounding: str


SourceKind = Literal["genotypes", "ld_matrix"]


class Source(TypedDict):
    """What the LD was computed from: a Source Panel's genotypes, or an imported LD matrix."""

    kind: SourceKind
    description: str
    sha256: dict[str, str]


class Panel(TypedDict):
    id: str
    ancestry: str
    n: int
    samples_sha256: str | None


class PcFile(TypedDict):
    sha256: str
    source: str


class PcScan(TypedDict):
    """One PC of the PC File, as the PC Check scanned it (`docs/spec/build-inputs.md` §8).

    `window` is the 4 Mb window that explains most of the PC, as `chrom:start-end`, and
    `window_share` how much of it; `rest_share` is the mean share over every window that
    does not overlap it, and `ratio` is rest_share / window_share. `window_null_q99` is the
    99th percentile of the largest window share of the PC permuted across samples, the
    threshold the window share is judged against; `rest_null_q99` is reported, and decides
    nothing. `local` is the verdict: the PC is dropped.
    """

    pc: str
    window: str
    window_share: float
    rest_share: float
    ratio: float
    local: bool
    window_null_q99: float
    rest_null_q99: float


class PcNull(TypedDict):
    """How the PC Check's chance was made (`docs/spec/build-inputs.md` §8): `kind` says what was
    permuted, and `permutations`, `seed` and `quantile` how (200, 405 and 0.99 by the rule)."""

    kind: str
    permutations: int
    seed: int
    quantile: float


class PcCheck(TypedDict):
    """The PC Check's result: the local-PC rule (owner, 7 November 2026; ADR 0088).

    A PC is local, and dropped from the covariates, when all three hold: one `window_bp`
    window explains at least `min_share` of it; that share beats `PcScan.window_null_q99`;
    and `PcScan.ratio` ≤ `max_ratio`. `scan` holds every PC of the PC File, in order,
    `dropped` the local ones, and `null` how chance was made (kind, permutations, seed,
    quantile). `step_bp` and `windows` describe the scan: windows start every `step_bp`, and
    `windows` were scanned.
    """

    window_bp: int
    step_bp: int
    windows: int
    min_share: float
    max_ratio: float
    scan: list[PcScan]
    dropped: list[str]
    null: PcNull


class Adjustment(TypedDict):
    """What was regressed out of the genotypes before r was computed (ld-store §7).

    `covariates` names every covariate, in order, and `k` is their number: t_far's k. For a
    build from a PC File they are the first up to `k_target` PCs the PC Check kept, and
    `k_min` ≤ k ≤ `k_target`, since a build with fewer than `k_min` is refused. With no PC
    File read, `k_min` does not apply and is None: an unadjusted build records k =
    `k_target` = 0. An imported LD matrix records its source's covariates and their count
    as k, and `k_target` and `k_min` are None.
    """

    covariates: list[str]
    k: int
    k_target: int | None
    k_min: int | None
    pc_file: PcFile | None
    pc_check: PcCheck | None


class PcDiagnosticPairs(TypedDict):
    source: str
    seed: int
    n_pairs: int


class PcDiagnostic(TypedDict):
    """What PC Adjustment did to chance LD and to real LD (ld-store §7). The two measured rates are
    None when the Variant Set has no cross-chromosome pair (one chromosome), and `pairs.n_pairs`
    is then 0: a rate nothing measured is not a number."""

    pairs: PcDiagnosticPairs
    rate_r2_ge_0_01_unadjusted: float | None
    rate_r2_ge_0_01_adjusted: float | None
    rate_r2_ge_0_01_sampling: float
    near_100kb_change: dict[str, float]


class Ploidy(TypedDict):
    """What a store holding X, Y or MT records of how it counted their allele copies
    (`variant_filters.ploidy`, ld-store §7; ADR 0109, opengwasdb's).

    `chromosomes` are the X, Y and MT it holds, in its order; `sex_source` says where the sexes
    came from; `males` and `females` are the kept samples' counts (`females` is 0 for Y, and both
    are None for an `ld_matrix` source whose producer publishes no split); `male_x_coding` is
    `"0/2"`: a male's one X copy is written as a homozygote, so r from dosages needs no sex;
    `x_pars_grch38` are GRCh38's two PARs, as [start, end] pairs; `mac_min_haploid` is the MAC
    floor on Y and MT. An import also records `male_x_coding_evidence`, why its producer's X is
    that coding; a build from converted Y or MT filesets `conversions`, each fileset's record by
    its pgen's name, whose keys opengwasdb's `Conversion` holds.
    """

    chromosomes: list[str]
    sex_source: str
    males: int | None
    females: int | None
    male_x_coding: str
    x_pars_grch38: list[list[int]]
    mac_min_haploid: int
    male_x_coding_evidence: NotRequired[str]
    #: A build from converted Y or MT filesets: each fileset's conversion record, by its pgen's
    #: name (opengwasdb's `Conversion`, which its writer and validation hold to its keys).
    conversions: NotRequired[Mapping[str, Mapping[str, object]]]


class VariantFilters(TypedDict):
    """The build's variant filters and their values (`docs/spec/build-inputs.md` §6).

    `filter` lists the FILTER values that pass (`PASS` and `.`); `mac_min` is the minor
    allele count floor; `info_min` the INFO floor, None when none was applied (a sequenced
    panel). `autosomes_only` is true when the Variant Set is chromosomes 1-22 alone (ld-store
    §1); a store holding X, Y or MT records it false, with `ploidy`, and an autosome store has no
    `ploidy` (ADR 0109).
    """

    filter: list[str]
    mac_min: int
    info_min: float | None
    autosomes_only: bool
    ploidy: NotRequired[Ploidy]


class Counts(TypedDict):
    near_pairs: int
    far_candidates: int
    far_pairs: int
    partner_entries: int
    #: The keys too wide for the index's slot: `alids_left_out` in a sorted store,
    #: `cpras_left_out` in a CPRA store (format 0.3.0); a store records the one its form names.
    alids_left_out: NotRequired[int]
    cpras_left_out: NotRequired[int]


class CpraSequenceEntry(TypedDict):
    assembly: str
    digest: str


class CpraNormalFormEntry(TypedDict):
    """A CPRA store's `cpra_normal_form` (ld-store §7, format 0.3.0): exactly a 0.4.0 Store
    Release's entry (store-format §2), so one comparison serves a release against a store."""

    alleles: str
    signed_for: str
    indels: str
    sequence: CpraSequenceEntry


class Build(TypedDict):
    created_at: str
    wall_seconds: float
    peak_memory_bytes: int
    threads: int


class Provenance(TypedDict):
    """The root group's `ld_store` attribute (ld-store §7). Every key is required."""

    format_version: str
    encoding: Encoding
    source: Source
    panel: Panel
    reference_assembly: str
    variant_filters: VariantFilters
    variants_dropped: dict[str, int]
    n_variants: int
    near_bp: int
    far_bp: int
    adjustment: Adjustment
    t_far: float
    t_far_q: float
    far_code_floor: int
    t_partner: float
    partner_code_floor: int
    pc_diagnostic: PcDiagnostic | None
    counts: Counts
    software: dict[str, str]
    build: Build
    #: From format 0.3.0, and required there; absent before (`ogquery.ld.format.identity`).
    cpra_normal_form: NotRequired[CpraNormalFormEntry]


def release_of(version: object) -> tuple[int, ...] | None:
    """`MAJOR.MINOR.PATCH` as numbers, or None for one that is not that.

    ld-store §13 makes `format_version` the one thing that says which components a store has, so a
    reader, a validation rule and the derivation all ask it the same way (ogld#69). A version this
    package cannot parse is None here; whoever needs it refuses the store by name (§13,
    `provenance.encoding`).
    """
    if not isinstance(version, str):
        return None
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return None


#: The format version that added the Partner Rows: a store of it, or of a later one, records the
#: `t_partner` their provenance claims, and a store below it has no Partner Rows at all (§13).
PARTNER_ROWS_SINCE: Final = (0, 2, 0)


def claims_partner_rows(recorded: object) -> bool:
    """Whether a store's provenance claims the Partner Rows: the Partner Threshold is recorded
    **and** the kind claims a component that answers at it (ld-store §7, §13; partner-rows §6.2).

    For an LD Store the second half is the recorded **format version**, 0.2.0 or later. A 0.1.0
    store that carries `t_partner`, or a whole `partners/`, holds a residue nothing has claimed —
    a derivation killed between publishing the component and writing the provenance leaves one —
    so nothing reads those frames and nothing counts them as the store's (ogld#69).

    A Genotype Store sidecar claims them too: its own format records `t_partner` and the
    `filesets` and `arrays` it holds instead of materialised frames, and `clump` and `proxies`
    answer from that threshold by computing the pairs (ADR 0100). A consumer deciding capability
    from provenance must see the same answer for both kinds.

    The callers are one rule here: the reader (`StoreReader.has_partner_rows`), validation
    (`partners_judged`) and the derivation (`derive_partners`, which settles an unclaimed
    residue rather than refusing it as nothing to derive). A provenance that is not an object
    claims nothing.
    """
    if not isinstance(recorded, dict) or "t_partner" not in recorded:
        return False
    sidecar = "filesets" in recorded and "arrays" in recorded
    version = release_of(recorded.get("format_version"))
    return sidecar or (version is not None and version >= PARTNER_ROWS_SINCE)


