"""How every answer is printed: the command line's, and opengwasdb's `query-*` commands' (ADR 0005,
decisions 16-18, 20, 28 and 30; opengwas/ogquery#48).

It imports no argparse, so a caller with its own command line uses it as it is. Its entry points:

- `render_rows`: rows under fixed columns. On a terminal an aligned table of the first
  `TERMINAL_ROWS` rows, then a line with the row count and how to see them all; through a pipe
  every row as TSV with a header. `format` (`table`, `tsv` or `json`) overrides either, and
  `json` is JSON Lines, one object per row. `RowStream` writes the same in parts, as several
  Stores answer: TSV and JSON stream, and a table is one table.
- `render_record`: one record, such as `ogquery info`'s, a field per line (a table or TSV) or one
  JSON object.
- `write_diagnostics`: the Variant Misses and Rsid Aliases of an answer, on stderr, one line
  each, or one JSON object each under `json`.
- `write_absent` and `write_summary`: the variants an answer lacks and its counts, on stderr.
- `write_error`: a refusal's or a bug's one stderr line, as JSON under `json`.
- `ASSOCIATION_COLUMNS`, the one association schema, every column always printed; `NA`, what a
  value a Store lacks prints as (null in JSON); and the exit codes `ANSWERED`, `NOTHING_FOUND`,
  `USAGE_ERROR`, `REFUSED` and, for a bug, `INTERNAL_ERROR`.

A `p` column beside `log10_p` is written from `log10_p` (`ogquery.stats.p_text_from_log10`), so a
p below a double's range prints exactly: `3.2e-412`. It is text in JSON too, since a JSON reader
would read that number as 0. A float prints as Python's shortest repr; NaN and None print as NA;
an infinity (an infinite z's beta and log10_p) is `inf` or `-inf`, as text in JSON too.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import islice
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np

from ogquery.stats import p_text_from_log10

if TYPE_CHECKING:
    from ogquery.cpra_query import RsidAlias, VariantMiss

#: The association schema, on every Store and every verb (ADR 0005, decision 18). A column a
#: Store lacks is NA, never dropped: `n_basis`, where a Dense or Hybrid release's `n` came from
#: (`stored`, `fallback` or `analysis_level`; ADR 0006), is NA on any other Store.
ASSOCIATION_COLUMNS: tuple[str, ...] = (
    "store_id", "analysis_id", "analysis_label", "rsid", "chromosome", "position", "cpra",
    "ref", "alt", "z", "se", "beta", "p", "log10_p", "eaf", "n", "n_basis", "r2_pred",
    "effective_n", "association_status",
)  # fmt: skip
#: What `top-hits` prints: the association schema and, after it, the row's stored clump (ADR 0005,
#: decision 23). `clump` reads the same columns back.
TOP_HIT_COLUMNS: tuple[str, ...] = (
    *ASSOCIATION_COLUMNS, "lead_cpra", "r_with_lead", "n_in_clump", "ld_store",
)
#: What a value a Store lacks prints as in a table or TSV; JSON writes null.
NA = "NA"
#: The rows a terminal is shown before the count line.
TERMINAL_ROWS = 50
#: The formats `format` may name; None chooses by the terminal check.
FORMATS = ("table", "tsv", "json")

#: The exit codes (ADR 0005, decision 28, as amended): answered; every identifier asked for
#: missed; a usage error; refused.
ANSWERED = 0
NOTHING_FOUND = 1
USAGE_ERROR = 2
REFUSED = 3
#: The exit code of a bug, which is none of ADR 0005's four: sysexits' EX_SOFTWARE.
INTERNAL_ERROR = 70

_GAP = "  "


def _plain(value: object) -> object:
    """`value` with numpy scalars as Python's, and NaN as None: what both text and JSON print."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _jsonable(value: object) -> object:
    value = _plain(value)
    if isinstance(value, float) and math.isinf(value):
        return _text(value)  # JSON has no infinity: the text a table prints, `inf` or `-inf`
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_jsonable(item) for item in value]
    return value


def _text(value: object) -> str:
    value = _plain(value)
    if value is None:
        return NA
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, Mapping):
        return json.dumps(_jsonable(value), allow_nan=False)
    if isinstance(value, list | tuple | np.ndarray):
        return " ".join(_text(item) for item in value)
    return str(value)


def _cells(columns: Sequence[str], row: Mapping[str, object]) -> dict[str, object]:
    """`row` under `columns`, absent ones None, with `p` written from `log10_p` where both are
    columns: a row with a p and no log10_p (absent, None or NaN) is a `ValueError`, never a p
    printed as a float that may have underflowed to 0, nor NA beside a p the row holds."""
    cells = {column: row.get(column) for column in columns}
    if "p" in cells and "log10_p" in cells:
        log10_p = _plain(row.get("log10_p"))
        if log10_p is None:
            if _plain(row.get("p")) is not None:
                raise ValueError("a row with a p and no log10_p: p is written from log10_p")
        elif not isinstance(log10_p, int | float):
            raise TypeError(f"log10_p is a number, not {log10_p!r}")
        cells["p"] = None if log10_p is None else p_text_from_log10(float(log10_p))
    return cells


def _chosen(format: str | None, terminal: bool) -> str:
    if format is None:
        return "table" if terminal else "tsv"
    if format not in FORMATS:
        raise ValueError(f"format is one of {', '.join(FORMATS)}, not {format!r}")
    return format


def _aligned(lines: list[list[str]]) -> Iterator[str]:
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    for line in lines:
        padded = (cell.ljust(width) for cell, width in zip(line, widths, strict=True))
        yield _GAP.join(padded).rstrip()


def _count_line(n: int, shown: int) -> str:
    if n > shown:
        return (f"{n:,} rows; the first {shown} shown. "
                "To see them all: --format tsv, or pipe the output.")
    return "1 row" if n == 1 else f"{n:,} rows"


def render_rows(
    out: TextIO,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, object]],
    *,
    format: str | None,
    terminal: bool,
) -> int:
    """Write `rows` under `columns` to `out` (module docstring), and return how many there were.

    `terminal` is whether `out` is one (`is_terminal`); with `format` None it chooses a table or
    TSV. A table on a terminal shows the first `TERMINAL_ROWS` rows, then the count line; a table
    elsewhere shows every row and no count. Every column is printed, a value a row lacks as NA."""
    stream = RowStream(out, columns, format=format, terminal=terminal)
    stream.write(rows)
    return stream.close()


class RowStream:
    """`render_rows` written in parts, as several Stores answer one call (ADR 0005, decisions 6
    and 16): one header, and the rows of every part under it. TSV and JSON print each part as it
    is written. A table is one table, aligned over every row it shows: on a terminal its first
    `TERMINAL_ROWS` rows, printed once that many are held or at `close`, then the count line;
    elsewhere every row, at `close`."""

    def __init__(
        self, out: TextIO, columns: Sequence[str], *, format: str | None, terminal: bool
    ) -> None:
        self._out = out
        self.columns = tuple(columns)
        self._chosen = _chosen(format, terminal)
        self._terminal = terminal
        self._limit = TERMINAL_ROWS if terminal and self._chosen == "table" else None
        self._started = False
        self._shown: list[list[str]] = []
        self.n = 0

    def write(self, part: Iterable[Mapping[str, object]]) -> None:
        """Take the rows of `part`: printed now in TSV or JSON, the header before the first."""
        iterator = iter(part)
        if self._chosen == "table":
            room = None if self._limit is None else self._limit - len(self._shown)
            held = [[_text(v) for v in _cells(self.columns, row).values()]
                    for row in islice(iterator, room)]  # fmt: skip
            self._shown += held
            self.n += len(held) + sum(1 for _ in iterator)
            if held and self._limit is not None and len(self._shown) == self._limit:
                self._table()  # no later row is shown: print the table now
            return
        if not self._started and self._chosen == "tsv":
            self._out.write("\t".join(self.columns) + "\n")
        self._started = True
        for row in iterator:
            cells = _cells(self.columns, row)
            if self._chosen == "tsv":
                self._out.write("\t".join(_text(value) for value in cells.values()) + "\n")
            else:
                self._out.write(json.dumps(_jsonable(cells), allow_nan=False) + "\n")
            self.n += 1

    def _table(self) -> None:
        if not self._started:
            for line in _aligned([list(self.columns), *self._shown]):
                self._out.write(line + "\n")
            self._started = True

    def close(self) -> int:
        """Print the header if nothing printed it, a table's rows, and on a terminal the count
        line; return how many rows every part held."""
        if self._chosen == "table":
            self._table()
            if self._terminal:
                self._out.write(_count_line(self.n, len(self._shown)) + "\n")
        elif not self._started:
            self.write(())
        return self.n


def render_record(
    out: TextIO, record: Mapping[str, object], *, format: str | None, terminal: bool
) -> None:
    """Write one record to `out`: a `field value` line per field, aligned in a table and
    tab-separated in TSV, or one JSON object. A list prints space-separated and a mapping as JSON
    in a table or TSV."""
    chosen = _chosen(format, terminal)
    if chosen == "json":
        out.write(json.dumps(_jsonable(record), allow_nan=False) + "\n")
        return
    lines = [[str(key), _text(value)] for key, value in record.items()]
    written = _aligned(lines) if chosen == "table" else ("\t".join(line) for line in lines)
    for line in written:
        out.write(line + "\n")


def write_diagnostics(
    err: TextIO,
    misses: Iterable[VariantMiss],
    aliases: Iterable[RsidAlias],
    *,
    format: str | None,
    absent: Iterable[str] = (),
    store_id: str | None = None,
) -> None:
    """Write each Variant Miss and Rsid Alias to `err`: under `json` one object each, with
    `diagnostic` `miss` or `rsid_alias`; otherwise one `ogquery: ` line each, as the library
    describes it. `absent` are identifiers a Store does not hold that the library gives no
    `VariantMiss` for (plain absence): each a miss with `reason` `absent`, naming `store_id`
    where it is given (a `VariantMiss` names its Store Release itself)."""
    named = {} if store_id is None else {"store_id": store_id}
    for identifier in absent:
        if format == "json":
            err.write(json.dumps({
                "diagnostic": "miss", "identifier": identifier, "reason": "absent", **named,
            }) + "\n")  # fmt: skip
        else:
            store = "" if store_id is None else f" store_id={store_id}"
            err.write(f"ogquery: miss: identifier={identifier} reason=absent{store}\n")
    for miss in misses:
        if format == "json":
            err.write(json.dumps({
                "diagnostic": "miss", "identifier": miss.identifier,
                "release_id": miss.release_id, "reason": miss.reason, "cpra": miss.cpra,
                "variant_index": miss.variant_index,
            }) + "\n")  # fmt: skip
        else:
            err.write(f"ogquery: miss: {miss.describe()}\n")
    for alias in aliases:
        if format == "json":
            err.write(json.dumps({
                "diagnostic": "rsid_alias", "identifier": alias.identifier, "rsid": alias.rsid,
                "release_id": alias.release_id,
            }) + "\n")  # fmt: skip
        else:
            err.write(f"ogquery: rsid merged: {alias.describe()}\n")


def write_absent(err: TextIO, absent: Iterable[tuple[str, str]], *, format: str | None) -> None:
    """Write each variant an answer lacks, `(identifier, reason)`, to `err`: under `json` one
    object each, with `diagnostic` `absent`; otherwise one `ogquery: absent: ` line each."""
    for identifier, reason in absent:
        if format == "json":
            err.write(json.dumps({
                "diagnostic": "absent", "identifier": identifier, "reason": reason,
            }) + "\n")  # fmt: skip
        else:
            err.write(f"ogquery: absent: {identifier} ({reason})\n")


def write_summary(
    err: TextIO, command: str, counts: Mapping[str, int], text: str, *, format: str | None
) -> None:
    """Write a command's counts to `err`: under `json` one object, `diagnostic` `summary`, the
    `command` and each count; otherwise the line `ogquery <command>: <text>`."""
    if format == "json":
        err.write(json.dumps({"diagnostic": "summary", "command": command, **counts}) + "\n")
    else:
        err.write(f"ogquery {command}: {text}\n")


def write_error(err: TextIO, message: str, *, format: str | None, error: str = "refused") -> None:
    """Write a refusal, or with `error="bug"` a bug, to `err` as one line: `ogquery: <message>`,
    or under `json` one object, `{"error": error, "message": message}`."""
    if format == "json":
        err.write(json.dumps({"error": error, "message": message}) + "\n")
    else:
        err.write(f"ogquery: {message}\n")


def is_terminal(stream: Any) -> bool:
    """Whether `stream` is a terminal: what chooses a table over TSV when no format is named."""
    isatty = getattr(stream, "isatty", None)
    return bool(isatty is not None and isatty())
