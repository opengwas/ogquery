"""`analyses.tsv` as a reader reads it, and the in-memory index the facade keeps of it.

`analyses.tsv` is the sole source of truth for Analytical Metadata (ADR 0030,
issue #22) -- there is no SQLite `analyses` table to query anymore. Both of the
facade's access patterns (a single indexed point lookup by `analysis_id`, and a
full-table scan) translate directly to reading the file into a dict once at
store-open (`AnalysesIndex`). Reading the table is `read_analyses`, with the
standard library's csv (#464); its contract, writing and validation are
`opengwasdb.model.analyses`'.
"""

from __future__ import annotations

import csv
import re
from collections.abc import ItemsView, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ogquery.encoding.plan import R2_SCALE
from ogquery.guard import ANALYSIS, IndexSpace, ReleaseIdentity, ReleaseIdUnknown
from ogquery.manifest import ReleaseScope, release_identity, release_scope_of


class UnknownAnalysisError(ValueError):
    """A query named an `analysis_id` the Store Release does not hold.

    An empty answer would read as "no association"; a name nothing holds is a
    mistake the caller must see (#483, #474). `fields` is what a reader of the Store
    Reader contract compares; the message is for people.
    """

    def __init__(self, analysis_id: str) -> None:
        self.analysis_id = analysis_id
        super().__init__(f"unknown analysis_id {analysis_id!r}: not in this Store Release")

    @property
    def fields(self) -> dict[str, object]:
        return {"analysis_id": self.analysis_id}


@dataclass(frozen=True)
class AnalysesTable:
    """A parsed `analyses.tsv`: column order plus raw string rows.

    Rows are kept as raw strings, like `opengwasdb.ancestry.catalogue`'s
    Catalogue reader -- `analyses.tsv` is inherently a text format, and typed
    access belongs to callers that know which columns they need, not to this
    module.
    """

    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


def read_analyses(path: str | Path) -> AnalysesTable:
    """Read an `analyses.tsv` file, preserving column order and every field.

    Columns beyond the known contract (registry-only build inputs, or
    anything else) are read without error and carried through in each row's
    dict unchanged -- the superset property a manifest and a built store's
    analyses.tsv are related by.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = tuple(reader.fieldnames or ())
        rows = tuple(dict(row) for row in reader)
    return AnalysesTable(fieldnames=fieldnames, rows=rows)


def analysis_label(row: Mapping[str, str]) -> str:
    """The best-available human label for one `analyses.tsv` row.

    `analysis_label`, or the `analysis_id` when the release supplies no label --
    a store built without a label for an Analysis (and every release predating
    ADR 0034, whose table has no `analysis_label` column at all) still has to be
    browsable and sortable under something a person can read.

    Deliberately the *only* implementation of that fallback: `overview.html`'s
    Rho tab and anything else that wants a display label call this rather than
    spelling the chain out again (issue #57). It is a presentation helper, so it
    returns a label rather than writing one back into the row: a blank
    `analysis_label` in a store's `analyses.tsv` is an honest "no label was
    supplied", and `analyses_table()` hands that column through unchanged.
    """
    return row.get("analysis_label") or row.get("analysis_id", "")


def _require_own_table(store_path: Path, table: Path, scope: ReleaseScope | None) -> None:
    """A `table=` is stamped with `store_path`'s identity, so it must be the table that
    release numbers its Analyses by (`ReleaseScope.analyses_path`: its own, or a Dense
    Component's Hybrid's), by real path. Any other would number them under a stamp it does
    not hold. Where `store_path` has no manifest there is no identity to stamp: the index
    then refuses unless it is given one (`index_space`)."""
    if scope is None:
        if not (store_path / "manifest.json").is_file():
            return
        scope = release_scope_of(store_path)
    own = scope.analyses_path
    if table.resolve() != own.resolve():
        raise ReleaseIdUnknown(
            f"{table} is not the analyses.tsv the release at {store_path} numbers its Analyses "
            f"by ({own}): its rows would be stamped with that release's identity"
        )


#: The `sample_size_scope` values a release keeping per-variant N writes (spec §8).
SAMPLE_SIZE_SCOPES = frozenset({"variant_level", "analysis_level"})


class AnalysesIndex:
    """`analyses.tsv` read once, keyed by `analysis_id` and by `analysis_index`.

    Built from a release's directory, or from `table`, the `analyses.tsv` a release
    reads when it is not its own (a 0.3.0 Hybrid Dense Component's is its Hybrid's,
    `StoreRelease.analyses_path`, #472).
    """

    def __init__(
        self,
        store_path: str | Path,
        *,
        table: str | Path | None = None,
        identity: ReleaseIdentity | None = None,
        _scope: ReleaseScope | None = None,
    ):
        self._store_path = Path(store_path)
        self._identity = identity
        self._index_space = None if _scope is None else _scope.spaces.analysis
        path = Path(table) if table is not None else Path(store_path) / "analyses.tsv"
        if table is not None:
            _require_own_table(self._store_path, path, _scope)
        rows = read_analyses(path).rows
        self._by_id: dict[str, dict[str, str]] = {}
        self._by_index: dict[int, dict[str, str]] = {}
        self._sample_sizes: np.ndarray | None = None
        self._reference_ns: dict[bool, np.ndarray] = {}
        for row in rows:
            self._by_id[row["analysis_id"]] = row
            self._by_index[int(row["analysis_index"])] = row

    @property
    def index_space(self) -> IndexSpace:
        """What `analysis_index` numbers: this release's Analyses (`ogquery.guard`), learned
        from its manifest on first use, and refused where there is none to learn it from."""
        if self._index_space is None:
            found = release_identity(self._store_path, explicit=self._identity)
            self._index_space = IndexSpace(found, ANALYSIS)
        return self._index_space

    def by_id(self, analysis_id: str) -> dict[str, str] | None:
        return self._by_id.get(analysis_id)

    def require_index(self, analysis_id: str) -> int:
        """The Store-local Analysis index of `analysis_id`; raises `UnknownAnalysisError`."""
        row = self._by_id.get(analysis_id)
        if row is None:
            raise UnknownAnalysisError(analysis_id)
        return int(row["analysis_index"])

    def all(self) -> dict[int, dict[str, str]]:
        return dict(self._by_index)

    def sample_sizes(self) -> np.ndarray:
        """Each Analysis's recorded `sample_size`, indexed by `analysis_index` (float64): the
        observed sample size a row returns as `n` where no per-variant N is stored for it
        (ADR 0006 §2). NaN where it is not a positive, finite number: no value is invented.

        Never `completion_reference_n`: that is the reference N an imputed row's
        `effective_n` is made from (`reference_ns`), returned under its own name and never
        as `n` (ADR 0006 §7; opengwasdb spec §8).
        """
        if self._sample_sizes is None:
            top = max(self._by_index, default=-1)
            sizes = np.full(top + 1, np.nan, dtype=np.float64)
            for index, row in self._by_index.items():
                sizes[index] = _positive(_cell(row, "sample_size")) or np.nan
            self._sample_sizes = sizes
        return self._sample_sizes

    def reference_ns(self, *, stores_n: bool) -> np.ndarray:
        """Each Analysis's reference N, the one an imputed row's `effective_n` is made from,
        indexed by `analysis_index` (float64), where the release gives positive evidence of
        it (spec §7a, §8, §12.2; opengwasdb#587, #579):

        - where `analyses.tsv` has a `completion_reference_n` column, the value the
          completion recorded, spelt as its writer spells it (`_recorded_reference_n`). A
          blank, or a row that stops before the column, says the Analysis was not
          completed, and anything else is no reference N;
        - where it has none, an Analysis's `sample_size` only where both reference-N rules
          give it: where the release stores no per-variant N at all (`stores_n` False: no
          `encoding.n_grid` or `encoding.n`), or where the Analysis is stated
          `sample_size_scope=analysis_level`, which stores none (spec §8). The rule the
          14 December 2026 ruling changed is only that of an Analysis that keeps per-variant
          N, and for one of those the absent column is no evidence of which rule its
          completion applied (#579: a missing column alone cannot establish it).

        Everywhere else NaN, never `sample_size` given in its place: a NaN is refused by
        name on an imputed row (`Associations.with_sample_sizes`, `describe_reference_n`),
        so an Analysis with no imputed row reads without one.
        """
        if stores_n not in self._reference_ns:
            top = max(self._by_index, default=-1)
            sizes = np.full(top + 1, np.nan, dtype=np.float64)
            recorded = self._records_reference_n()
            for index, row in self._by_index.items():
                if recorded:
                    sizes[index] = _recorded_reference_n(row) or np.nan
                elif self._sample_size_is_reference(row, stores_n=stores_n):
                    sizes[index] = _as_reference(_positive(_cell(row, "sample_size"))) or np.nan
            self._reference_ns[stores_n] = sizes
        return self._reference_ns[stores_n]

    def describe_reference_n(self, index: int, *, stores_n: bool) -> str:
        """Analysis `index`'s id and what its reference N is read from, for a refusal."""
        row = self._by_index[index]
        if self._records_reference_n():
            recorded = _shown(row, "completion_reference_n")
            return f"{row['analysis_id']}, completion_reference_n {recorded}"
        if self._sample_size_is_reference(row, stores_n=stores_n):
            return f"{row['analysis_id']}, sample_size {_shown(row, 'sample_size')}"
        scope = _scope(row)
        return (
            f"{row['analysis_id']}, sample_size_scope {scope!r} in a release that keeps "
            "per-variant N and records no completion_reference_n: the reference N its "
            "completion applied (its sample_size before the 14 December 2026 ruling, its "
            "largest stored N since) is not recorded"
        )

    @staticmethod
    def _sample_size_is_reference(row: dict[str, str], *, stores_n: bool) -> bool:
        """Whether, in a release recording no `completion_reference_n`, the Analysis's
        `sample_size` is its reference N under either rule (`reference_ns`)."""
        return not stores_n or _scope(row) == "analysis_level"

    def _records_reference_n(self) -> bool:
        """Whether `analyses.tsv` has the `completion_reference_n` column (on every row or
        none, spec §7a)."""
        return any("completion_reference_n" in row for row in self._by_index.values())

    def variant_level(self) -> np.ndarray:
        """Whether each Analysis is `sample_size_scope=variant_level`, indexed by
        `analysis_index` (bool; False where no Analysis has the index).

        Asked of a 0.4.0 Dense or Hybrid release, and of any release that declares
        per-variant N (ADR 0006), whose builder states every Analysis's scope: a scope that
        is neither `variant_level` nor `analysis_level`, blank included, is refused by name
        rather than read as either. The scope is read by `_scope`, its one parser.
        """
        top = max(self._by_index, default=-1)
        flagged = np.zeros(top + 1, dtype=bool)
        for index, row in self._by_index.items():
            scope = _scope(row)
            if scope not in SAMPLE_SIZE_SCOPES:
                raise ValueError(
                    f"Analysis {index} ({row['analysis_id']}) declares sample_size_scope "
                    f"{scope!r}, which is neither of {sorted(SAMPLE_SIZE_SCOPES)}: a 0.4.0 Dense "
                    "or Hybrid release states every Analysis's scope (spec §8)"
                )
            flagged[index] = scope == "variant_level"
        return flagged

    def items(self) -> ItemsView[int, dict[str, str]]:
        """A live view over (analysis_index, row) pairs for internal iteration
        -- unlike `all()`, this doesn't copy, so it's for callers that only
        read (a caller wanting an owned dict to mutate should use `all()`)."""
        return self._by_index.items()


def _cell(row: Mapping[str, str | None], column: str) -> str:
    """`row`'s `column` as text: blank where the table has no such column (a release
    written before it) or the row stops before it (a TSV row with fewer cells than its
    header, which `csv.DictReader` reads as None). Never an error for another row's read."""
    value = row.get(column)
    return "" if value is None else value


def _shown(row: Mapping[str, str | None], column: str) -> str:
    """`row`'s `column` as a refusal names it."""
    value = row.get(column)
    return "missing (the row stops before the column)" if value is None else repr(value)


def _scope(row: Mapping[str, str | None]) -> str:
    """`sample_size_scope`, the one parser of it: stripped, and blank where absent or cut
    short. Blank is legacy omission where the release declares no per-variant N, and is
    refused by `AnalysesIndex.variant_level` where it does."""
    return _cell(row, "sample_size_scope").strip()


#: A number as `analyses.tsv` spells one: digits, an optional fraction and an optional
#: exponent. Never Python's other spellings (`1_000`, `inf`, `nan`), which no writer writes.
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _positive(text: str) -> float | None:
    """``text`` (padding stripped) as a positive, finite number spelt as `_NUMBER`; None
    where it is blank or anything else (one too large for a float64 included), never a
    value invented. What an observed sample size may be, however large."""
    text = text.strip()
    if not _NUMBER.fullmatch(text):
        return None
    value = float(text)
    return value if value > 0 and np.isfinite(value) else None


def _as_reference(value: float | None) -> float | None:
    """`value` where it can be a reference N: one whose `effective_n` a float64 holds
    (times `R2_SCALE`, the largest code, finite). None otherwise, so an imputed row's
    `effective_n` is refused by name rather than read as infinity; the same value is still
    an observed `n` (`sample_sizes`)."""
    return value if value is not None and np.isfinite(value * R2_SCALE) else None


def _recorded_reference_n(row: Mapping[str, str | None]) -> float | None:
    """`completion_reference_n` where opengwasdb's writer spells it so (`model/analyses.py`,
    `spell_reference_n`; spec §7a): a whole count without a decimal point, any other
    number as its shortest round-tripping decimal (`repr`), and nothing else -- no
    padding, `.0` or underscore. That decimal has an exponent only where `repr` writes one
    for a fraction, below 1e-4 (`1e-05`); a whole count never has one (`1e4` is refused).
    An Analysis that keeps per-variant N (`variant_level`) records its largest stored N, a
    whole count; an `analysis_level` one its `sample_size`, which may be fractional. None
    where it is not so spelt, or not `_positive` and `_as_reference`."""
    text = _cell(row, "completion_reference_n")
    value = _as_reference(_positive(text))
    if value is None or text != (str(int(value)) if value.is_integer() else repr(value)):
        return None
    if _scope(row) == "variant_level" and not value.is_integer():
        return None
    return value
