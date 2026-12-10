"""Lists of variants or Analyses read from a file or stdin, for `--variants-from FILE` and
`--analyses-from FILE` (ADR 0005, decision 13; opengwas/ogquery#48).

`read_identifiers` is the one reader every verb uses. `-` is stdin. A file is one ID per line,
under an optional header naming the column, or a TSV or CSV (a tab, else a comma, on its first
line) whose column is found from its header: the first of `VARIANT_HEADERS` or `ANALYSIS_HEADERS`
there, in that order, so `top-hits` output gives its `cpra` or its `analysis_id`. `--column NAME`
names any other. Identifiers are returned as written: the library takes them as it takes any.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Sequence

from ogquery.cli.common import Refused

#: The headers a variant column is found by, in the order they are looked for.
VARIANT_HEADERS = ("variant", "cpra", "rsid", "snp")
#: The header an Analysis column is found by.
ANALYSIS_HEADERS = ("analysis_id",)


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
