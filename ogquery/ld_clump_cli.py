"""What `ogquery clump`, `proxies` and `ld` share: reading their hits, and the hits no store holds
(opengwas/ogquery#43, #49; ADR 0005, decisions 14 and 24-26).

`clump` reads a TSV (a path, or `-` for stdin) with a header: a key column named `alid` or `cpra`
(exactly one), `p` or `log10_p`, and optionally `z`, so `top-hits --unclumped` output is read as it
is. `|z|` ranks the hits where there is a `z` column, else `-log10(p)` (from `log10_p` where
there is one, since a p below a double's range reads as 0); a p of 0 with neither is refused,
since nothing could rank it. A malformed value is refused naming its line and column. `proxies`
and `ld` read a list of keys, given as arguments or by `--variants-from` (`hits_from_keys`).

Reading a key is a declared step, and the store decides the spelling. The chromosome is
normalised (`normalise_chromosome`: a `chr` prefix, `23` for X) and the alleles upper-cased
(`normalise_allele`). The store is then asked by the key as given; where it refuses the key
because it spells that variant the other way round (`ReversedSnv`, `ReferenceFirstIndel`, each
naming the store's spelling), the spelling the refusal names is used instead. No other spelling
is ever formed. Each change is recorded on the hit's output row (`normalised`), and each row
names the allele its r is signed for: the stored A1 in a sorted store, the stored ALT in a CPRA
store (`ogquery.ld.format.identity`).

A hit on a chromosome the store does not hold (an alt contig, Y, MT, X where the store has no X)
or with a label no chromosome has is absent with that reason, and the run goes on. Any other
refusal of a key stops the run naming every such line, as do two lines naming one variant the
store is asked for.
"""

from __future__ import annotations

import csv
import dataclasses
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ogquery.alid import ReferenceFirstIndel, ReversedSnv, cpra_locus
from ogquery.cpra_query import ParsedCpra
from ogquery.identity import (
    UnsupportedChromosome,
    VariantNormalisationError,
    normalise_allele,
    normalise_chromosome,
)
from ogquery.ld import LDStore
from ogquery.ld.format import InputError
from ogquery.ld.format.identity import key_columns
from ogquery.stats import p_text_from_log10

#: The names a key column may have; an input has exactly one.
KEY_COLUMNS = ("alid", "cpra")
#: What `normalised` records for each change to a key.
UPPER_CASED = "alleles_upper_cased"
IN_STORE_ORDER = "alleles_in_store_order"
#: The reasons an absent hit gives besides an unheld chromosome's.
NOT_IN_STORE = "variant_not_in_store"
#: How many keys the store is asked about at once before each is asked alone.
_BATCH = 4096
#: How many refused keys a refusal quotes; it names every refused line.
_SHOWN = 20


@dataclass(frozen=True)
class Hit:
    """One input row's key: its position in the input (a line, or the nth variant given), its key
    as written, the key normalised (chromosome and allele case), what changed, and whether its
    chromosome label is one no chromosome has (`UnsupportedChromosome`). `proxies` and `ld` read
    nothing else."""

    line: int
    input_key: str
    key: str
    changes: tuple[str, ...]
    unsupported: bool


@dataclass(frozen=True)
class RankedHit(Hit):
    """A `Hit` of `clump`: also its p as written and as a number, and its score."""

    p_text: str
    p: float
    score: float


@dataclass(frozen=True)
class Hits[H: Hit]:
    """The hits read from `path`, which names the input in a refusal, and what each one's
    position `unit` is (`line` of a file, `variant` of a list)."""

    path: str
    hits: tuple[H, ...]
    unit: str = "line"


def hits_from_keys(keys: Sequence[str], where: str) -> Hits[Hit]:
    """`keys`, as `proxies` and `ld` are given them, each normalised and none ranked; a key that
    is not `chrom:pos:allele:allele` is an `InputError` naming its place in the list."""
    hits = []
    for n, written in enumerate(keys, start=1):
        key, changes, unsupported = _normalised(written, f"{where}, variant {n}")
        hits.append(Hit(n, written, key, changes, unsupported))
    return Hits(where, tuple(hits), "variant")


def read_hits(source: str) -> Hits[RankedHit]:
    """The hits of the TSV at `source` (`-` is stdin), each key normalised and each value
    checked; an `InputError` naming the physical line (the reader's own count, so a blank line or
    a quoted field spanning lines is counted) and column of the first value that is not one, or a
    column named twice."""
    where = "stdin" if source == "-" else source
    try:
        handle = sys.stdin if source == "-" else Path(source).open(newline="", encoding="utf-8")
    except OSError as error:
        raise InputError(f"cannot read {where}: {error}") from error
    with handle:
        reader = csv.reader(handle, delimiter="\t")
        columns = next(reader, [])
        twice = sorted({column for column in columns if columns.count(column) > 1})
        if twice:
            raise InputError(f"{where} names column {', '.join(twice)} twice; name each once")
        keyed = [c for c in KEY_COLUMNS if c in columns]
        if len(keyed) != 1:
            raise InputError(
                f"{where} needs one key column, named alid or cpra; it has {list(columns)}"
            )
        if "p" not in columns and "log10_p" not in columns:
            raise InputError(f"{where} has no p or log10_p column; it has {list(columns)}")
        hits: list[RankedHit] = []
        analyses: set[str] = set()
        # A record's line is the one it starts on: the line after the previous record ended.
        start = reader.line_num + 1
        for row in reader:
            if row:  # not a blank line
                # A short row lacks its last columns, which are then refused as missing values.
                fields = dict(zip(columns, row, strict=False))
                hits.append(_hit(fields, start, where, keyed[0], set(columns)))
                analyses.add(fields.get("analysis_id", ""))
            start = reader.line_num + 1
    if len(analyses) > 1:
        raise InputError(
            f"{where} holds hits of {len(analyses)} Analyses (its analysis_id column), and "
            "one clump is of one Analysis: clump one Analysis at a time, by keeping one "
            "analysis_id's rows, or by `ogquery top-hits --unclumped -s STORE ANALYSIS` for one"
        )
    return Hits(where, tuple(hits))


def _hit(
    row: dict[str, str], line: int, where: str, key_column: str, columns: set[str]
) -> RankedHit:
    at = f"{where} line {line}"
    ranking = _ranking(row, at, columns)
    input_key = row.get(key_column) or ""
    key, changes, unsupported = _normalised(input_key, f"{at}, column {key_column}")
    return RankedHit(line, input_key, key, changes, unsupported, *ranking)


def _ranking(row: dict[str, str], at: str, columns: set[str]) -> tuple[str, float, float]:
    """A hit's p as written, as a number, and its score: `|z|` with a z column, else
    `-log10(p)`, from `log10_p` where there is a column of it. With a `log10_p` column p is
    `10**log10_p`, never the rounded text; the text is the `p` column's, else written from it.
    A short row lacks its last columns: each is read, and refused as missing."""
    log10_p = _number(row, "log10_p", at) if "log10_p" in columns else None
    if log10_p is not None and log10_p > 0:
        raise InputError(f"{at}, column log10_p: {log10_p!r} is not a log10 p-value, <= 0")
    text = p_text_from_log10(log10_p) if log10_p is not None else ""
    if "p" in columns:
        written = _number(row, "p", at)
        if not 0 <= written <= 1:
            raise InputError(f"{at}, column p: {written!r} is not a p-value in [0, 1]")
        text, p = row["p"], written
    else:
        assert log10_p is not None
        p = 10.0**log10_p
    if log10_p is not None:
        p = 10.0**log10_p  # the exact value, not the rounded text's
    if "z" in columns:
        score = abs(_number(row, "z", at))
    elif log10_p is not None:
        score = -log10_p
    elif p == 0:
        raise InputError(f"{at}: p is 0, and with no z or log10_p column nothing can rank it")
    else:
        score = -math.log10(p)
    return text, p, score


def _number(row: dict[str, str], column: str, at: str) -> float:
    text = row.get(column)
    try:
        value = float(text or "")
    except ValueError:
        raise InputError(f"{at}, column {column}: {text!r} is not a number") from None
    if not math.isfinite(value):
        raise InputError(f"{at}, column {column}: {text!r} is not a finite number")
    return value


def _normalised(written: str, at: str) -> tuple[str, tuple[str, ...], bool]:
    """`written` with its chromosome normalised and its alleles upper-cased, what changed, and
    whether its chromosome label is one no chromosome has, for the hit to be reported absent."""
    parts = written.split(":")
    if len(parts) != 4 or any(part != part.strip() or not part for part in parts):
        raise InputError(f"{at}: {written!r} is not chrom:pos:allele:allele")
    chrom_text, position, first, second = parts
    try:
        alleles = normalise_allele(first), normalise_allele(second)
    except VariantNormalisationError as error:
        raise InputError(f"{at}: {written!r}: {error}") from None
    if not _position_and_alleles_well_formed(position, *alleles):
        raise InputError(
            f"{at}: {written!r} needs a whole-number position (a positive int32, unpadded) and "
            "two different alleles"
        )
    unsupported = False
    try:
        chrom = normalise_chromosome(chrom_text)
    except UnsupportedChromosome:
        chrom, unsupported = _unprefixed(chrom_text), True
    except VariantNormalisationError as error:
        raise InputError(f"{at}: {written!r}: {error}") from None
    changes = []
    if chrom != chrom_text:
        changes.append(f"chromosome_{chrom_text}_as_{chrom}")
    if alleles != (first, second):
        changes.append(UPPER_CASED)
    return f"{chrom}:{position}:{alleles[0]}:{alleles[1]}", tuple(changes), unsupported


def _position_and_alleles_well_formed(position: str, first: str, second: str) -> bool:
    """Whether a key's position and alleles, and nothing else of it, are as the owner of that
    rule, `cpra_locus`, accepts them: a position of at most 10 digits, unpadded, from 1 to int32's
    largest, and two different alleles over A, C, G and T. Chromosome 1 stands in for the key's
    own, which is `normalise_chromosome`'s question: an input may name a chromosome no store
    holds, and that hit is absent, not malformed."""
    return cpra_locus(f"1:{position}:{first}:{second}") is not None


def _unprefixed(label: str) -> str:
    """A label `normalise_chromosome` refused as `UnsupportedChromosome`, without the `chr` prefix
    it strips before refusing, so its absent row records the prefix as a change, as a held
    chromosome's does."""
    return label[3:] if label.lower().startswith("chr") else label


def _unsupported(label: str) -> str:
    return f"chromosome_{label}_unsupported"


def _unheld(chrom: str) -> str:
    return f"chromosome_{chrom}_not_in_store"


def resolve_hits[H: Hit](store: LDStore, hits: Hits[H]) -> tuple[list[H], list[tuple[H, str]]]:
    """The hits the store is asked about, each keyed as it spells it (`_store_spellings`) and no
    variant named twice, and the hits on a chromosome it does not hold, each with its reason: the
    one step of input handling `clump`, `proxies` and `ld` share."""
    held = set(store.chromosomes)
    asked: list[H] = []
    unheld: list[tuple[H, str]] = []
    for hit in hits.hits:
        chrom = hit.key.split(":", 1)[0]
        if hit.unsupported:
            unheld.append((hit, _unsupported(chrom)))
        elif chrom not in held:
            unheld.append((hit, _unheld(chrom)))
        else:
            asked.append(hit)
    spelt = _store_spellings(store, asked, hits.path, hits.unit)
    _refuse_repeats(spelt, hits.path, hits.unit)
    return spelt, unheld


def absent_hits[H: Hit](
    spelt: Sequence[H], unheld: Sequence[tuple[H, str]], absent: Sequence[str]
) -> list[tuple[H, str]]:
    """Each hit the library answers absent (`variant_not_in_store`), then each on an unheld
    chromosome, with its reason: the absent hits of all three commands."""
    gone = set(absent)
    return [(hit, NOT_IN_STORE) for hit in spelt if hit.key in gone] + list(unheld)


def _store_spellings[H: Hit](store: LDStore, hits: list[H], where: str, unit: str) -> list[H]:
    """`hits` each keyed as the store spells it: as given, or, where the store refuses that key
    because it spells the variant the other way round, as the refusal names it. Any other refusal
    of a key is collected, and the run stopped naming every refused line; the first `_SHOWN`
    refusals are quoted."""
    spelt: list[H] = []
    refused: list[tuple[int, str]] = []
    for start in range(0, len(hits), _BATCH):
        batch = hits[start : start + _BATCH]
        try:
            store.has([hit.key for hit in batch])
        except VariantNormalisationError:
            for hit in batch:
                try:
                    spelt.append(_store_spelling(store, hit))
                except VariantNormalisationError as error:
                    refused.append((hit.line, str(error)))
        else:
            spelt.extend(batch)
    if refused:
        lines = ", ".join(str(line) for line, _ in refused)
        shown = "; ".join(f"{unit} {line}: {why}" for line, why in refused[:_SHOWN])
        more = f"; and {len(refused) - _SHOWN} more" if len(refused) > _SHOWN else ""
        raise InputError(
            f"{where}: the store refuses {len(refused)} keys, on {unit}s {lines}: {shown}{more}"
        )
    return spelt


def store_counterpart(store: LDStore, key: str) -> str | None:
    """The other spelling of `key`, where the store refuses `key` as the swapped alleles of
    that spelling (`ReversedSnv`, `ReferenceFirstIndel`) and names it; None where `key` is not
    refused. Whether the store holds it is for the caller to ask. A refusal naming something
    else propagates."""
    try:
        store.has([key])
    except (ReversedSnv, ReferenceFirstIndel) as refusal:
        chrom, position, first, second = key.split(":")
        theirs = ParsedCpra(chrom, int(position), first, second).swapped()
        if theirs not in str(refusal):
            raise
        return theirs
    return None


def _store_spelling[H: Hit](store: LDStore, hit: H) -> H:
    """`hit` keyed as the store spells it (`_store_spellings`)."""
    theirs = store_counterpart(store, hit.key)
    if theirs is None:
        return hit
    return dataclasses.replace(hit, key=theirs, changes=(*hit.changes, IN_STORE_ORDER))


def _refuse_repeats(hits: Sequence[Hit], where: str, unit: str) -> None:
    """Refuse two lines that name one variant the store is asked for, as the store spells it:
    their p and z would be read as one hit's. A hit on an unheld chromosome is never asked, and is
    reported absent however often it is named."""
    first: dict[str, int] = {}
    for hit in sorted(hits, key=lambda h: h.line):
        name = hit.key
        if name in first:
            raise InputError(
                f"{where}: {unit}s {first[name]} and {hit.line} both name {name}; give each "
                "variant once"
            )
        first[name] = hit.line


def signed_for(store: LDStore) -> Callable[[str], str]:
    """The allele of a stored key its r is signed for: A1 in a sorted store, ALT in a CPRA one.
    The store's form says which allele (`CpraNormalForm.signed_for`), and its `key_columns` the
    order of the key's two alleles; a form signing for neither is refused (ValueError)."""
    form = store.cpra_normal_form
    columns = key_columns(form)
    field = 2 + (columns.first, columns.second).index(form.signed_for)
    return lambda key: key.split(":")[field]


def n_normalised(spelt: Sequence[Hit], unheld: Sequence[tuple[Hit, str]]) -> int:
    """How many hits had their key changed."""
    return sum(1 for hit in [*spelt, *(hit for hit, _ in unheld)] if hit.changes)


def changes_of(hit: Hit) -> str:
    """What changed in `hit`'s key, comma-separated."""
    return ",".join(hit.changes)
