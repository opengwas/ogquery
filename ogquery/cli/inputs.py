"""Lists of variants or Analyses read from a file or stdin, for `--variants-from FILE` and
`--analyses-from FILE` (ADR 0005, decision 13; opengwas/ogquery#48).

`read_identifiers` is the one reader every verb uses. `-` is stdin. A file is one ID per line,
under an optional header naming the column, or a TSV or CSV (a tab, else a comma, on its first
line) whose column is found from its header: the first of `VARIANT_HEADERS` or `ANALYSIS_HEADERS`
there, in that order, so `top-hits` output gives its `cpra` or its `analysis_id`. `--column NAME`
names any other. Identifiers are returned as written: the library takes them as it takes any.

`parse_region` reads a region, one argument `CHR:START-END` (ADR 0005, decision 15).
"""

from __future__ import annotations

import csv
import re
import sys
from collections.abc import Sequence

from ogquery.cli.common import Refused
from ogquery.identity import normalise_chromosome

#: The headers a variant column is found by, in the order they are looked for.
VARIANT_HEADERS = ("variant", "cpra", "rsid", "snp")
#: The header an Analysis column is found by.
ANALYSIS_HEADERS = ("analysis_id",)

_REGION = re.compile(r"([^:\s]+):(\d{1,3}(?:,\d{3})+|\d+)-(\d{1,3}(?:,\d{3})+|\d+)")


def _lines(source: str) -> list[str]:
    if source == "-":
        return sys.stdin.read().splitlines()
    try:
        with open(source, encoding="utf-8") as handle:
            return handle.read().splitlines()
    except OSError as error:
        raise Refused(f"cannot read {source}: {error}") from error


def _named(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def read_identifiers(
    source: str, headers: Sequence[str], *, column: str | None = None
) -> list[str]:
    """The identifiers in `source`, a path or `-` for stdin (module docstring), blank lines
    skipped. `headers` are the column names looked for (`VARIANT_HEADERS` or
    `ANALYSIS_HEADERS`); `column`, `--column`'s, overrides them. A table with none of them, a
    `column` its header lacks, a row too short to hold the column and a file that cannot be read
    are each `Refused`, naming it."""
    numbered = [(n, line) for n, line in enumerate(_lines(source), start=1) if line.strip()]
    if not numbered:
        return []
    first = numbered[0][1]
    delimiter = "\t" if "\t" in first else "," if "," in first else None
    if delimiter is None and column is None:
        return [line.strip() for n, line in numbered if n > 1 or line.strip() not in headers]
    rows = csv.reader((line for _, line in numbered), delimiter=delimiter or "\t")
    header = next(rows)
    if column is not None and column not in header:
        raise Refused(f"{source} has no column {column!r}: its header is {', '.join(header)}")
    name = column or next((h for h in headers if h in header), None)
    if name is None:
        raise Refused(
            f"{source} has no column named {_named(headers)} in its header "
            f"({', '.join(header)}): name the column with --column"
        )
    at = header.index(name)
    found = []
    for (n, _), row in zip(numbered[1:], rows, strict=True):
        if len(row) <= at:
            raise Refused(f"{source}, line {n}: no {name} column")
        found.append(row[at].strip())
    return found


def parse_region(text: str) -> tuple[str, int, int]:
    """A region given as `CHR:START-END`, 1-based and inclusive, as `(chromosome, start, end)`:
    the chromosome normalised as the library normalises one (`chr` stripped, `23` read as X), and
    START and END with or without thousands commas. A region not of that form, or with START
    below 1 or above END, is `Refused`, naming the form; a chromosome the library does not
    support is its own refusal."""
    match = _REGION.fullmatch(text.strip())
    if match is None:
        raise Refused(
            f"region {text!r} is not CHR:START-END "
            "(1-based, inclusive; e.g. 7:1,000,000-1,250,000)"
        )
    chromosome = match[1]
    start, end = (int(match[i].replace(",", "")) for i in (2, 3))
    if not 1 <= start <= end:
        raise Refused(
            f"region {text!r}: CHR:START-END needs 1 <= START <= END (1-based, inclusive)"
        )
    return normalise_chromosome(chromosome), start, end
