"""`ogquery ld clump STORE IN.tsv OUT_PREFIX`: a list of hits clumped against an LD Store
(opengwas/ogquery#43; ADR 0004).

The input is tab-separated with a header: a key column named `alid` or `cpra` (exactly one), `p`,
and optionally `z`. `|z|` ranks the hits where there is a `z` column, else `-log10(p)`; a p of 0
with no `z` is refused, since nothing could rank it. A malformed value is refused naming its line
and column.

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
store is asked for. Each output names its key column as the store names its keys, `alid` or
`cpra` (`key_columns`). `LDStore.clump` then clumps the keys,
with p, p1 and p2 only when `--p1` or `--p2` is given; everything it answers is written as it
answers it: `leads`, `clumped`, `absent` (with a reason per hit) and `unclumped` (`above_p2`,
`unled`).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ogquery.alid import ReferenceFirstIndel, ReversedSnv, cpra_locus
from ogquery.cpra_query import ParsedCpra
from ogquery.identity import (
    UnsupportedChromosome,
    VariantNormalisationError,
    normalise_allele,
    normalise_chromosome,
)
from ogquery.ld import Clumps, LDStore
from ogquery.ld.format import InputError
from ogquery.ld.format.identity import key_columns

#: The names a key column may have; an input has exactly one.
KEY_COLUMNS = ("alid", "cpra")
#: What `normalised` records for each change to a key.
UPPER_CASED = "alleles_upper_cased"
IN_STORE_ORDER = "alleles_in_store_order"
#: The reasons an absent hit gives besides an unheld chromosome's.
NOT_IN_STORE = "variant_not_in_store"
#: The reasons an unclumped hit gives: `Clumps.above_p2` and `Clumps.unled`.
ABOVE_P2, UNLED = "above_p2", "unled"
#: How many keys the store is asked about at once before each is asked alone.
_BATCH = 4096
#: How many refused keys a refusal quotes; it names every refused line.
_SHOWN = 20


@dataclass(frozen=True)
class Hit:
    """One input row: its physical line, its key as written, the key normalised (chromosome and
    allele case), what changed, its p as written and as a number, its score, and whether its
    chromosome label is one no chromosome has (`UnsupportedChromosome`)."""

    line: int
    input_key: str
    key: str
    changes: tuple[str, ...]
    p_text: str = ""
    p: float = math.nan
    score: float = math.nan
    unsupported: bool = False


@dataclass(frozen=True)
class Hits:
    path: str
    hits: tuple[Hit, ...]


def read_hits(path: str | Path, *, ranked: bool = True) -> Hits:
    """The hits of the TSV at `path`, each key normalised and each value checked; an `InputError`
    naming the physical line (the reader's own count, so a blank line or a quoted field spanning
    lines is counted) and column of the first value that is not one, or a column named twice.
    Unless `ranked`, only the key column is read (`ld proxies` and `ld matrix`): `p` and `z`, if
    present, are ignored, and a hit has no p or score."""
    where = str(path)
    try:
        handle = Path(path).open(newline="", encoding="utf-8")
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
        if ranked and "p" not in columns:
            raise InputError(f"{where} has no p column; it has {list(columns)}")
        key_column, has_z = keyed[0], "z" in columns
        hits = []
        # A record's line is the one it starts on: the line after the previous record ended.
        start = reader.line_num + 1
        for row in reader:
            if row:  # not a blank line
                # A short row lacks its last columns, which are then refused as missing values.
                fields = dict(zip(columns, row, strict=False))
                hits.append(_hit(fields, start, where, key_column, has_z, ranked))
            start = reader.line_num + 1
    return Hits(where, tuple(hits))


def _hit(
    row: dict[str, str], line: int, where: str, key_column: str, has_z: bool, ranked: bool
) -> Hit:
    at = f"{where} line {line}"
    if not ranked:
        input_key = row.get(key_column) or ""
        key, changes, unsupported = _normalised(input_key, f"{at}, column {key_column}")
        return Hit(line, input_key, key, changes, unsupported=unsupported)
    p = _number(row, "p", at)
    if not 0 <= p <= 1:
        raise InputError(f"{at}, column p: {p!r} is not a p-value in [0, 1]")
    if has_z:
        score = abs(_number(row, "z", at))
    elif p == 0:
        raise InputError(f"{at}: p is 0, and with no z column nothing can rank it")
    else:
        score = -math.log10(p)
    input_key = row.get(key_column) or ""
    key, changes, unsupported = _normalised(input_key, f"{at}, column {key_column}")
    return Hit(line, input_key, key, changes, row["p"], p, score, unsupported)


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


@dataclass(frozen=True)
class Written:
    """What `clump_hits` wrote: each file and how many hits it holds."""

    counts: dict[str, int]
    prefix: str
    n_normalised: int

    def summary(self) -> str:
        names = {"unclumped": "not clumped"}
        files = ", ".join(
            f"{n} {names.get(name, name)} in {self.prefix}.{name}.tsv"
            for name, n in self.counts.items()
        )
        return f"ogquery ld clump: {files}; {self.n_normalised} keys normalised"


def clump_hits(
    store: LDStore,
    hits: Hits,
    prefix: str,
    *,
    r2: float,
    kb: float,
    p1: float | None,
    p2: float | None,
) -> Written:
    """Clump `hits` against `store` with `LDStore.clump` and write its answer to
    `<prefix>.leads.tsv`, `.clumped.tsv`, `.absent.tsv` and `.unclumped.tsv` (module docstring).
    Nothing is written when a key or the request is refused."""
    spelt, unheld = resolve_hits(store, hits)
    keys = [hit.key for hit in spelt]
    with_p = p1 is not None or p2 is not None
    got = store.clump(
        keys,
        np.array([hit.score for hit in spelt], dtype=np.float64),
        r2=r2,
        kb=kb,
        p=[hit.p for hit in spelt] if with_p else None,
        p1=p1,
        p2=p2,
    )
    signed = signed_for(store)
    key_column = key_columns(store.cpra_normal_form).key
    by_key = {hit.key: hit for hit in spelt}
    sizes = dict(zip(*np.unique(got.lead, return_counts=True), strict=True))

    leads = [
        [lead, by_key[lead].input_key, by_key[lead].p_text, repr(_score(got, lead)),
         int(sizes[lead]), signed(lead), changes_of(by_key[lead])]
        for lead in got.leads().tolist()
    ]  # fmt: skip
    clumped = [
        [key, by_key[key].input_key, by_key[key].p_text, repr(score), lead, repr(r),
         signed(key), signed(lead), int(key == lead), changes_of(by_key[key])]
        for key, score, lead, r in zip(
            got.alid.tolist(), got.score.tolist(), got.lead.tolist(), got.r.tolist(), strict=True
        )
    ]  # fmt: skip
    absent_keys = set(got.absent)
    absent = [
        [hit.input_key, hit.key, hit.p_text, NOT_IN_STORE, changes_of(hit)]
        for hit in spelt
        if hit.key in absent_keys
    ] + [
        [hit.input_key, hit.key, hit.p_text, reason, changes_of(hit)]
        for hit, reason in unheld
    ]
    left_out = {**{key: ABOVE_P2 for key in got.above_p2}, **{key: UNLED for key in got.unled}}
    unclumped = [
        [hit.input_key, hit.key, hit.p_text, repr(hit.score), left_out[hit.key], changes_of(hit)]
        for hit in spelt
        if hit.key in left_out
    ]
    tables = {
        "leads": (
            [key_column, "input_key", "p", "score", "n_in_clump", "signed_for", "normalised"],
            leads,
        ),
        "clumped": (
            [key_column, "input_key", "p", "score", "lead", "r_with_lead", "signed_for",
             "lead_signed_for", "is_lead", "normalised"],
            clumped,
        ),  # fmt: skip
        "absent": (["input_key", key_column, "p", "reason", "normalised"], absent),
        "unclumped": (["input_key", key_column, "p", "score", "reason", "normalised"], unclumped),
    }
    for name, (header, rows) in tables.items():
        write_table(f"{prefix}.{name}.tsv", header, rows)
    return Written(
        {name: len(rows) for name, (_, rows) in tables.items()}, prefix, n_normalised(spelt, unheld)
    )


def resolve_hits(store: LDStore, hits: Hits) -> tuple[list[Hit], list[tuple[Hit, str]]]:
    """The hits the store is asked about, each keyed as it spells it (`_store_spellings`) and no
    variant named twice, and the hits on a chromosome it does not hold, each with its reason: the
    one step of input handling `ld clump`, `ld proxies` and `ld matrix` share."""
    held = set(store.chromosomes)
    asked: list[Hit] = []
    unheld: list[tuple[Hit, str]] = []
    for hit in hits.hits:
        chrom = hit.key.split(":", 1)[0]
        if hit.unsupported:
            unheld.append((hit, _unsupported(chrom)))
        elif chrom not in held:
            unheld.append((hit, _unheld(chrom)))
        else:
            asked.append(hit)
    spelt = _store_spellings(store, asked, hits.path)
    _refuse_repeats(spelt, hits.path)
    return spelt, unheld


def absent_rows(
    spelt: Sequence[Hit], unheld: Sequence[tuple[Hit, str]], absent: Sequence[str]
) -> list[list[object]]:
    """`<prefix>.absent.tsv` of `ld proxies` and `ld matrix`: each hit the library answers absent
    (`variant_not_in_store`), then each on an unheld chromosome, with its reason."""
    gone = set(absent)
    rows: list[list[object]] = [
        [hit.input_key, hit.key, NOT_IN_STORE, changes_of(hit)] for hit in spelt if hit.key in gone
    ]
    rows += [[hit.input_key, hit.key, reason, changes_of(hit)] for hit, reason in unheld]
    return rows


def _store_spellings(store: LDStore, hits: list[Hit], where: str) -> list[Hit]:
    """`hits` each keyed as the store spells it: as given, or, where the store refuses that key
    because it spells the variant the other way round, as the refusal names it. Any other refusal
    of a key is collected, and the run stopped naming every refused line; the first `_SHOWN`
    refusals are quoted."""
    spelt: list[Hit] = []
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
        shown = "; ".join(f"line {line}: {why}" for line, why in refused[:_SHOWN])
        more = f"; and {len(refused) - _SHOWN} more" if len(refused) > _SHOWN else ""
        raise InputError(
            f"{where}: the store refuses {len(refused)} keys, on lines {lines}: {shown}{more}"
        )
    return spelt


def _store_spelling(store: LDStore, hit: Hit) -> Hit:
    """`hit` keyed as the store spells it (`_store_spellings`). The other spelling is used only
    where the refusal names it; a refusal that does not propagates."""
    try:
        store.has([hit.key])
    except (ReversedSnv, ReferenceFirstIndel) as refusal:
        chrom, position, first, second = hit.key.split(":")
        theirs = ParsedCpra(chrom, int(position), first, second).swapped()
        if theirs not in str(refusal):
            raise
        return Hit(
            hit.line, hit.input_key, theirs, (*hit.changes, IN_STORE_ORDER),
            hit.p_text, hit.p, hit.score,
        )  # fmt: skip
    return hit


def _refuse_repeats(hits: Sequence[Hit], where: str) -> None:
    """Refuse two lines that name one variant the store is asked for, as the store spells it:
    their p and z would be read as one hit's. A hit on an unheld chromosome is never asked, and is
    reported absent however often it is named."""
    first: dict[str, int] = {}
    for hit in sorted(hits, key=lambda h: h.line):
        name = hit.key
        if name in first:
            raise InputError(
                f"{where}: lines {first[name]} and {hit.line} both name {name}; give each "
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


def _score(got: Clumps, key: str) -> float:
    return float(got.score[got.alid == key][0])


def n_normalised(spelt: Sequence[Hit], unheld: Sequence[tuple[Hit, str]]) -> int:
    """How many hits had their key changed."""
    return sum(1 for hit in [*spelt, *(hit for hit, _ in unheld)] if hit.changes)


def changes_of(hit: Hit) -> str:
    """What changed in `hit`'s key, comma-separated."""
    return ",".join(hit.changes)


def write_table(path: str, header: list[str], rows: list[list[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
