"""The Top-Hit Index, as a reader addresses it: its tiers, their keys and their rows.

A Top-Hit Index is a `top_hits/` group of one tier per significance threshold
(`p_5e_08`, ...). A tier holds the associations whose two-sided p clears that
threshold, as parallel arrays ordered by ``(analysis_index, variant_index)`` with
an ``analysis_offsets`` array addressing one Analysis's slice (spec, "Top-Hit
Index"). Writing and checking a tier are `opengwasdb.top_hits`'s; the
|z| a threshold cuts at is `ogquery.stats.z_critical`.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple

import numpy as np
import zarr

from ogquery.banded import read_slice
from ogquery.encoding.plan import SCORE_ARRAY, mask_array_name
from ogquery.error_pickling import reduce_error
from ogquery.guard import ANALYSIS, IndexSpace, ReleaseIdentity, require_space
from ogquery.manifest import ReleaseScope, group_identity

#: The group a Store's data.zarr holds the Top-Hit Index in.
TOP_HIT_GROUP = "top_hits"

#: The thresholds a Store Release indexes, loosest last. Positionally paired with
#: `TOP_HIT_COUNT_COLUMNS`, the `analyses.tsv` columns the tiers' counts land in.
TOP_HIT_THRESHOLDS = (5e-8, 5e-6, 5e-4)


class UnstoredThresholdError(ValueError):
    """A Dense or Hybrid query named a threshold looser than every Top-Hit tier the release
    stores.

    A Dense or Hybrid release answers `top_hits` from its tiers and never scans the grid
    (#483): at OGS-00016's scale a scan is hours. Any threshold at or below a stored tier is
    answered, from the tightest such tier, cut at the threshold (`index_tier`, #59); only one
    no tier is that loose is refused. The error names the thresholds the release does store,
    so the caller can ask within them. `fields` is what a reader of the Store Reader contract
    compares (#474); the message is for people.
    """

    def __init__(self, threshold: float, stored: list[float]) -> None:
        self.threshold = threshold
        self.stored = list(stored)
        named = ", ".join(f"{t:g}" for t in self.stored) or "none"
        # The contract bundle holds this message word for word (`tests/contract/expected/`):
        # it changes only with opengwasdb's bundle.
        super().__init__(
            f"threshold {threshold:g} is not a stored top-hit tier of this release "
            f"(stored: {named}); a Dense or Hybrid release answers top_hits at any "
            "threshold at or below its loosest stored tier"
        )

    @property
    def fields(self) -> dict[str, object]:
        return {"threshold": self.threshold, "stored": self.stored}

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuilt from its args and attributes, not its __init__'s (`ogquery.error_pickling`).
        return reduce_error(self)


def index_tier(threshold: float, stored: Iterable[float] = TOP_HIT_THRESHOLDS) -> float | None:
    """The stored tier a query at `threshold` reads: the tightest at or above it, None when no
    tier of `stored` is that loose (#59).

    The tier holds every hit with two-sided p at or below its own threshold, so cutting its rows
    at `threshold` (|z| >= `ogquery.stats.z_critical`) gives exactly the hits with p <=
    `threshold`, as the index build would place them. A tier is never chosen by rounding the
    threshold to its key: 4.6e-8 would read the 5e-8 tier whole, and 1e-7 no tier at all.
    """
    looser = [tier for tier in stored if tier >= threshold]
    return min(looser) if looser else None


def threshold_key(threshold: float) -> str:
    """Stable Zarr group key for a p-value threshold."""

    return f"p_{threshold:.0e}".replace("-", "_").replace("+", "")


def selects_clumps_tier(threshold: float) -> bool:
    """Whether a query at `threshold` reads the tier that can carry Clumps: the tier
    `index_tier` chooses for it is `CLUMPS_THRESHOLD`'s. A tighter threshold can filter the
    stored Clumps after reading the whole tier (#50). With explicit LD options, an Analysis
    whose rows the cut changed is clumped on the fly (#59)."""
    return index_tier(threshold) == CLUMPS_THRESHOLD


def tier_threshold(key: str, group: Any, *, missing: float | None = None) -> float:
    """The p-value threshold a tier was written for.

    Its ``threshold`` attribute; when the tier has none, `missing` if the caller
    names its own fallback, else the threshold its key spells -- the inverse of
    `threshold_key` (``p_5e_08`` -> 5e-08).
    """
    if "threshold" in group.attrs:
        return float(group.attrs["threshold"])
    if missing is not None:
        return missing
    return float(key.replace("p_", "").replace("_", "-"))


def has_index(root: Any) -> bool:
    """Whether a Store's data group holds a Top-Hit Index."""
    return TOP_HIT_GROUP in root


def index_group(root: Any) -> Any:
    """The Top-Hit Index group of a Store's data group, one tier per key."""
    return root[TOP_HIT_GROUP]


def analysis_hit_counts(root: Any, threshold: float, n_analyses: int) -> list[int]:
    """How many associations the `threshold` tier holds for each Analysis, in
    ``analysis_index`` order.

    Read from the tier's ``analysis_offsets``. An index that predates that array
    (ukb-b, and other stores built before issue #22) is counted from its
    ``analysis_index`` array instead, over `n_analyses` Analyses. A store with no
    Top-Hit Index, or no tier for `threshold`, is a KeyError, not a zero count.
    """
    group = index_group(root)[threshold_key(threshold)]
    if "analysis_offsets" in group:
        offsets = np.asarray(group["analysis_offsets"], dtype=np.int64)
        counts: list[int] = (offsets[1:] - offsets[:-1]).tolist()
        return counts
    analysis_index = np.asarray(group["analysis_index"], dtype=np.int64)
    counted: list[int] = np.bincount(analysis_index, minlength=n_analyses)[:n_analyses].tolist()
    return counted


def tier_arrays(group: Any) -> dict[str, Any]:
    """One tier's index arrays, in their compact contract dtypes.

    ``Array[:]`` already returns an ndarray. ``np.asarray`` therefore avoids
    ``astype``'s unconditional full-size copy on a valid tier while retaining
    the coercion that lets the validation logic diagnose malformed contents.
    Keeping the uint32 coordinates compact is material: OGS-00010's nominal
    tier alone has 45.7 million hits (issue #254). The tier must not be missing
    any of the arrays its format carries (`opengwasdb.top_hits.missing_arrays`).
    `abs_z` is None on a tier that does not store it: one of format 0.3.0, which
    drops it (ADR 0102, #471).

    What the validator's Top-Hit rules read: they check the tier's structure and
    cross-check its values against the planes, so they want every array as stored,
    in these dtypes, rather than `TopHitTier.read`'s rows (#473).
    """
    return {
        "rows": np.asarray(group["variant_index"][:], dtype=np.uint32),
        "cols": np.asarray(group["analysis_index"][:], dtype=np.uint32),
        "z_values": np.asarray(group["z"][:], dtype=np.float32),
        "se_values": np.asarray(group["se"][:], dtype=np.float32),
        "abs_z": np.asarray(group["abs_z"][:], dtype=np.float32) if "abs_z" in group else None,
        "offsets": np.asarray(group["analysis_offsets"][:], dtype=np.uint64),
        "imputed_values": (
            np.asarray(group["imputed"][:], dtype=np.uint8) if "imputed" in group else None
        ),
        "eaf_values": (
            np.asarray(group["eaf"][:], dtype=np.float32) if "eaf" in group else None
        ),
    }


def tier_scores(group: Any) -> np.ndarray | None:
    """One tier's `r2_pred` codes as stored (uint8), None on a tier that holds none: a
    0.4.0 Reference-Completed tier's, where 0.3.x's holds `imputed` (`tier_arrays`)."""
    return np.asarray(group[SCORE_ARRAY][:], dtype=np.uint8) if SCORE_ARRAY in group else None


class TierRows(NamedTuple):
    """The rows of one tier (or one Analysis's slice of it), in index order.

    `se`, `eaf` and `imputed` are None when the index predates the array; the
    caller decides what an older index derives them from. `imputed` is the tier's
    mask as stored: 0.3.x's flags, or, when the tier is `scored`, the `r2_pred` codes of a
    0.4.0 completed tier.
    """

    variant_index: np.ndarray
    analysis_index: np.ndarray
    z: np.ndarray
    se: np.ndarray | None
    eaf: np.ndarray | None
    imputed: np.ndarray | None


#: The Clumps of the 5e-8 tier (spec §18.1, ADR 0106): a `clumps/` group inside the tier,
#: holding the one stored Clumping Configuration, `default/`, with `lead` and `r` parallel
#: to the tier and the provenance in its `clumps` attribute.
CLUMPS_THRESHOLD = 5e-8
#: The Clumping Window, kb, opengwasdb writes the stored Clumps at: 8,000 since
#: opengwas/opengwasdb#566, and the default of an on-the-fly clump with no stored window
#: to follow. `CLUMPS_WRITTEN_KB` is every window opengwasdb has written (its `WRITTEN_KB`,
#: 10,000 before #566): a release is read at the window its `clumps` attribute records.
CLUMPS_KB = 8_000
CLUMPS_WRITTEN_KB = (10_000, CLUMPS_KB)
#: The `clumps` attribute's optional key: the ancestry an Unassigned Analysis was clumped as.
CLUMPS_UNASSIGNED_AS = "unassigned_as"
CLUMPS_GROUP = "clumps"
CLUMPS_CONFIGURATION = "default"
CLUMPS_ATTRIBUTE = "clumps"
#: Each array of the configuration, with the dtype §18.1 gives it.
CLUMPS_ARRAYS: Mapping[str, np.dtype[Any]] = {
    "lead": np.dtype(np.int32), "r": np.dtype(np.int16),
}
#: Every key the `clumps` attribute holds (§18.1), and every key of an `ld_stores` entry.
CLUMPS_ATTRIBUTE_KEYS = frozenset({
    "configuration", "threshold", "tier_rows", "score", "ties", "kb", "join", "markers",
    "ld_stores", "not_clumped", "opengwasdb", "created_at",
})
CLUMPS_ENTRY_KEYS = frozenset({
    "name", "kind", "format_version", "samples_sha256", "provenance_sha256", "location",
    "reference_assembly", "n", "k", "t_far", "t_partner", "near_bp", "far_bp", "r_scale", "r2",
    "analyses", "rows_clumped", "rows_absent", "rows_ambiguous", "indel_rows_by_sorted_spelling",
})
#: The attribute's Y Stores, by ancestry (§18.1, ADR 0109): a known key, but optional, so not in
#: `CLUMPS_ATTRIBUTE_KEYS`: a group without it still reads.
Y_STORES = "ld_stores_y"
#: An `ld_stores_y` entry's keys: an `ld_stores` entry's, without the row counts, which the
#: ancestry's `ld_stores` entry holds for all its Analyses' rows, Y's among them (§18.1).
ANCESTRY_STORE_ENTRY_KEYS = CLUMPS_ENTRY_KEYS - {
    "analyses", "rows_clumped", "rows_absent", "rows_ambiguous", "indel_rows_by_sorted_spelling",
}
Y_ENTRY_KEYS = ANCESTRY_STORE_ENTRY_KEYS
#: The attribute's MT Stores, by ancestry (§18.1): written always, optional when read, like
#: `Y_STORES`, and with entries of the same keys as a Y entry.
MT_STORES = "ld_stores_mt"
MT_ENTRY_KEYS = ANCESTRY_STORE_ENTRY_KEYS
#: Each per-ancestry store key of the attribute with the keys its entries must hold.
ANCESTRY_STORES: Mapping[str, frozenset[str]] = {
    Y_STORES: Y_ENTRY_KEYS, MT_STORES: MT_ENTRY_KEYS,
}


class MalformedClumps(ValueError):
    """A tier's `clumps/` group that is not laid out as spec §18.1 says, named with why."""


class TierClumps(NamedTuple):
    """The Clumps of a tier (or of one Analysis's slice of it), as stored (spec §18.1).

    `lead` is each row's Clump Lead as an offset in its Analysis's clump slice, or a
    negative marker; `r` the LD Store's own code of its signed r with that lead; `attribute`
    the configuration's `clumps` attribute, which names the LD Store each ancestry was
    clumped against and its `r_scale`.
    """

    lead: np.ndarray
    r: np.ndarray
    attribute: dict[str, Any]


class SharedTiers:
    """Whole top-hit tier arrays read once for many questions, kept in files until `close`.

    A walk asks one release's tiers many times (opengwas/opengwasdb#599): the whole tier,
    unrestricted and Observed-Only, each Analysis's slice, a tier without offsets filtered
    for each Analysis. Under `sharing`, each array is decoded once, written to a file of its
    own (in a directory under ``TMPDIR``, made on the first), and every later read of it --
    whole or a slice -- reads those bytes back into an array of its own. Nothing is held in
    memory between questions: on OGS-00011 the tiers are 2.5 GB, beside a 110 M-row answer."""

    def __init__(self) -> None:
        self._dir: str | None = None
        self._files: dict[tuple[str, str], tuple[str, np.dtype[Any], int]] = {}
        #: Each tier without offsets kept by Analysis: its Analyses, where each starts, and
        #: its rows (`keep_slices`).
        self._slices: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}

    def read(self, key: tuple[str, str], start: int, stop: int) -> np.ndarray | None:
        """Rows `[start, stop)` of the array `key`, or None where it was never kept."""
        found = self._files.get(key)
        if found is None:
            return None
        path, dtype, length = found
        start, stop = min(start, length), min(stop, length)
        out = np.empty(max(0, stop - start), dtype=dtype)
        with open(path, "rb", buffering=0) as handle:
            handle.seek(start * dtype.itemsize)
            view = memoryview(out).cast("B")
            while view:
                done = handle.readinto(view)
                if not done:
                    raise RuntimeError(f"a shared tier array's file {path} ends early")
                view = view[done:]
        return out

    def keep(self, key: tuple[str, str], whole: np.ndarray) -> None:
        """The array `key`, whole, kept for later reads."""
        if self._dir is None:
            self._dir = tempfile.mkdtemp(prefix="ogquery-tiers-")
        path = os.path.join(self._dir, str(len(self._files)))
        values = np.ascontiguousarray(whole)
        with open(path, "wb", buffering=0) as handle:
            view = memoryview(values).cast("B")
            while view:
                view = view[handle.write(view) or 0 :]
        self._files[key] = (path, values.dtype, len(values))

    # ── a tier without offsets, by Analysis ──────────────────────────────────

    def has_slices(self, tier: str) -> bool:
        """Whether `tier`'s rows are kept by Analysis (`keep_slices`)."""
        return tier in self._slices

    def keep_slices(self, tier: str, whole: TierRows) -> None:
        """A tier without `analysis_offsets`, by Analysis: each field of `whole` kept in the
        order of a stable sort on `analysis_index`, and where each Analysis's rows start. An
        Analysis's rows are then one slice (`slice_rows`), in the order filtering the whole
        tier gives them, where each Analysis once read the whole tier to filter it."""
        order = np.argsort(whole.analysis_index, kind="stable")
        analyses, starts = np.unique(whole.analysis_index[order], return_index=True)
        for name, values in whole._asdict().items():
            if values is not None:
                self.keep((tier, f"{name}@by_analysis"), np.asarray(values)[order])
        self._slices[tier] = (analyses.astype(np.int64), starts.astype(np.int64), len(order))

    def slice_rows(self, tier: str, analysis_index: int) -> TierRows:
        """The rows of `analysis_index` in `tier` (`keep_slices`), read from the kept files:
        that slice alone."""
        analyses, starts, total = self._slices[tier]
        at = int(np.searchsorted(analyses, analysis_index))
        held = at < len(analyses) and int(analyses[at]) == analysis_index
        start = int(starts[at]) if held else 0
        stop = (int(starts[at + 1]) if at + 1 < len(starts) else total) if held else 0

        def field(name: str) -> np.ndarray | None:
            return self.read((tier, f"{name}@by_analysis"), start, stop)

        found = {name: field(name) for name in TierRows._fields}
        return TierRows(**found)  # type: ignore[arg-type]

    def close(self) -> None:
        """Remove every kept array."""
        self._slices = {}
        self._files = {}
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None


#: The tiers the questions asked under `sharing` share; None outside it.
_SHARED: ContextVar[SharedTiers | None] = ContextVar("ogquery_shared_tiers", default=None)


@contextmanager
def sharing(tiers: SharedTiers) -> Iterator[None]:
    """Every tier read in the block reads each array of its tier whole once, and answers
    each later read of it from `tiers` (`SharedTiers`), until the caller closes them."""
    token = _SHARED.set(tiers)
    try:
        yield
    finally:
        _SHARED.reset(token)


class TopHitTier:
    """Address one threshold tier without exposing its physical arrays.

    Each of the tier's arrays is opened at most once per tier object (#244).
    zarr-python 3 reads an array's metadata from the store on every
    ``group[name]`` and every ``name in group`` -- about 1 ms each on a local
    store -- and one top-hit query touches up to seven arrays, so a reader that
    reopened them per field spent more time on metadata than on hits (OGS-00009:
    21 ms as it was, 5.8 ms opened once). A Store Release does not change while
    it is queried, so an opened array stays valid for the tier's lifetime.
    """

    def __init__(
        self,
        group: zarr.Group,
        *,
        identity: ReleaseIdentity | None = None,
        clumps_declared: bool = False,
    ):
        #: The release this tier belongs to: its indices are scoped to it (`ogquery.guard`).
        #: Learned from the release's manifest; `identity=` only where none is reachable.
        self.index_space = IndexSpace(group_identity(group, explicit=identity), ANALYSIS)
        self.group = group
        self._arrays: dict[str, zarr.Array | None] = {}
        # Whether the release's manifest declares this tier's Clumps (spec §2, §18.1):
        # `TopHitTiers` reads it from the manifest it was opened with.
        self.clumps_declared = clumps_declared
        self._offsets: np.ndarray | None = None
        # The Clumps' arrays and attribute, once found well formed (`clumps`).
        self._clumps: TierClumps | None = None

    def _array(self, name: str) -> zarr.Array | None:
        """The tier's array `name`, or None when this index predates it."""
        if name not in self._arrays:
            try:
                self._arrays[name] = self.group[name]
            except KeyError:
                self._arrays[name] = None
        return self._arrays[name]

    def _required(self, name: str) -> zarr.Array:
        array = self._array(name)
        if array is None:
            raise KeyError(f"top-hit tier {self.group.path!r} has no {name!r} array")
        return array

    def has(self, name: str) -> bool:
        """Whether this tier's index carries the array `name`."""
        return self._array(name) is not None

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.has(name)

    @property
    def mask_name(self) -> str | None:
        """The array that says which of the tier's rows are imputed (`imputed` or `r2_pred`),
        None for neither; a tier holding both is refused (`mask_array_name`)."""
        return mask_array_name(self, f"top-hit tier {self.group.path!r}")

    @property
    def scored(self) -> bool:
        """Whether the tier's mask is `r2_pred` codes, not 0.3.x's flags."""
        return self.mask_name == SCORE_ARRAY

    @property
    def has_offsets(self) -> bool:
        """Whether an Analysis's slice can be addressed by offset (older indexes cannot)."""
        return self.has("analysis_offsets")

    def offsets(self) -> np.ndarray:
        """Where each Analysis's rows start, and the last one's end (int64): the tier's
        `analysis_offsets`, read whole once, a few KB, and kept as its arrays are (#84)."""
        if self._offsets is None:
            self._offsets = np.asarray(self._required("analysis_offsets")[:]).astype(np.int64)
        return self._offsets

    def _bounds(self, analysis_index: int | range | None) -> tuple[int, int]:
        """The rows of an Analysis, or of a `range` of adjacent ones, which are one slice."""
        if analysis_index is None:
            return 0, int(self._required("z").shape[0])
        run = analysis_index
        first, stop = (run.start, run.stop) if isinstance(run, range) else (run, run + 1)
        offsets = self.offsets()
        if first < 0 or stop >= len(offsets):
            return 0, 0
        return int(offsets[first]), int(offsets[stop])

    def _read(self, name: str, bounds: tuple[int, int], dtype: str) -> np.ndarray:
        """One array's rows `bounds`: a whole tier's by band, on forked workers
        (`banded.read_slice`, opengwas/ogquery#58); under `sharing`, a slice of the whole
        array, read once."""
        start, stop = bounds
        shared = _SHARED.get()
        if shared is None:
            return np.asarray(read_slice(self._required(name), start, stop), dtype=dtype)
        key = (str(self.group.store_path), name)
        kept = shared.read(key, start, stop)
        if kept is not None:
            return np.asarray(kept, dtype=dtype)
        array = self._required(name)
        whole = np.asarray(read_slice(array, 0, int(array.shape[0])), dtype=dtype)
        shared.keep(key, whole)
        return whole if (start, stop) == (0, len(whole)) else whole[start:stop].copy()

    def _read_if_present(self, name: str, bounds: tuple[int, int], dtype: str) -> np.ndarray | None:
        return self._read(name, bounds, dtype) if self.has(name) else None

    def _require_space(
        self, analysis_index: int | range | None, expect_space: IndexSpace | None
    ) -> None:
        """A cached `analysis_index` is refused unless the space it came from is named and is
        this tier's; no index, nothing to scope."""
        if analysis_index is not None:
            require_space(self.index_space, expect_space, "an analysis index")

    def has_clumps(self) -> bool:
        """Whether the tier holds a `clumps/` group, declared or not, well formed or not."""
        return CLUMPS_GROUP in self.group

    def clumps(
        self,
        analysis_index: int | range | None = None,
        *,
        expect_space: IndexSpace | None = None,
    ) -> TierClumps | None:
        """The tier's stored Clumps, or one Analysis's slice of them, or a `range` of adjacent
        Analyses'; None where the release neither declares them nor holds a `clumps/` group
        (spec §18.1, *Reading*).

        The release's declaration (`clumps_declared`, from its manifest's `clumps` entry)
        and the group must agree: a group the manifest does not declare, which an
        interrupted step leaves, is refused rather than read, and so is a declaration with
        no group. A group not laid out as §18.1 says is refused too, naming what is wrong
        (`clumps_configuration_problem`, `clumps_array_problems`,
        `clumps_attribute_problem`). Every refusal is `MalformedClumps`. Clumps found well
        formed are not judged again: like the tier's arrays, theirs stay open (#84).
        """
        self._require_space(analysis_index, expect_space)
        if self._clumps is None:
            self._clumps = self._opened_clumps()
        if self._clumps is None:
            return None
        start, stop = self._bounds(analysis_index)
        return TierClumps(
            lead=np.asarray(self._clumps.lead[start:stop], dtype=np.int32),
            r=np.asarray(self._clumps.r[start:stop], dtype=np.int16),
            attribute=dict(self._clumps.attribute),
        )

    def _opened_clumps(self) -> TierClumps | None:
        """The Clumps' arrays, opened and not read, and their attribute, judged as `clumps` says."""
        where = f"{self.group.path}/{CLUMPS_GROUP}"
        if not self.has_clumps():
            if self.clumps_declared:
                raise MalformedClumps(
                    f"the release declares the Clumps of {self.group.path}, and the tier holds "
                    f"no {CLUMPS_GROUP}/ group (spec §2, §18.1)"
                )
            return None
        if not self.clumps_declared:
            raise MalformedClumps(
                f"{where} is not declared by the release's manifest (`clumps`, spec §2): a step "
                "that never finished, or Clumps left behind, which a reader never reads"
            )
        default = self._well_formed_clumps(where)
        return TierClumps(
            lead=default["lead"], r=default["r"], attribute=dict(default.attrs[CLUMPS_ATTRIBUTE])
        )

    def _well_formed_clumps(self, where: str) -> Any:
        """The `default/` configuration, once its group, arrays and attribute are laid out as
        §18.1 says; `MalformedClumps` naming the first thing that is not."""
        group = self.group[CLUMPS_GROUP]
        problem = clumps_configuration_problem(group)
        if problem is None:
            default = group[CLUMPS_CONFIGURATION]
            if not isinstance(default, zarr.Group):
                raise MalformedClumps(
                    f"{where}: {CLUMPS_GROUP}/{CLUMPS_CONFIGURATION} is an array, not a group "
                    "(spec §18.1)"
                )
            n_rows = int(self._required("z").shape[0])
            problem = next(iter(clumps_array_problems(default, n_rows)), None)
            problem = problem or clumps_attribute_problem(default)
            if problem is None:
                return default
        raise MalformedClumps(f"{where}: {problem} (spec §18.1)")

    def read(
        self,
        analysis_index: int | range | None = None,
        *,
        require: Iterable[str] = (),
        expect_space: IndexSpace | None = None,
    ) -> TierRows:
        """The tier's rows, or one Analysis's slice of them, or a `range` of adjacent Analyses'
        (which needs `analysis_offsets`).

        An `analysis_index` outside the index addresses an empty slice. Naming an
        optional array in `require` makes its absence a KeyError rather than a
        None, for a caller (a Ragged read) that has no fallback for it. A tier
        with no `analysis_offsets` answers one Analysis by filtering its rows on
        `analysis_index`: still the pre-built tier, and no grid is read (#483).
        """
        self._require_space(analysis_index, expect_space)
        for name in require:
            self._required(name)
        shared = _SHARED.get()
        tier = str(self.group.store_path)
        if isinstance(analysis_index, range):
            self._required("analysis_offsets")
        elif analysis_index is not None and not self.has_offsets and shared is not None:
            # Under `sharing`: the Analysis's slice of the tier kept by Analysis, read alone.
            if not shared.has_slices(tier):
                self.read(None, require=require)
            return shared.slice_rows(tier, int(analysis_index))
        elif analysis_index is not None and not self.has_offsets:
            whole = self.read(None, require=require)
            keep = whole.analysis_index == analysis_index
            return TierRows(
                variant_index=whole.variant_index[keep],
                analysis_index=whole.analysis_index[keep],
                z=whole.z[keep],
                se=None if whole.se is None else whole.se[keep],
                eaf=None if whole.eaf is None else whole.eaf[keep],
                imputed=None if whole.imputed is None else whole.imputed[keep],
            )
        bounds = self._bounds(analysis_index)
        mask = self.mask_name
        rows = TierRows(
            variant_index=self._read("variant_index", bounds, "int32"),
            analysis_index=self._read("analysis_index", bounds, "int32"),
            z=self._read("z", bounds, "float32"),
            se=self._read_if_present("se", bounds, "float32"),
            eaf=self._read_if_present("eaf", bounds, "float32"),
            imputed=None if mask is None else self._read(mask, bounds, "uint8"),
        )
        if (
            analysis_index is None and not self.has_offsets and shared is not None
            and not shared.has_slices(tier)
        ):
            # The tier read whole, as its Analyses will ask it: kept by Analysis now, from
            # this read, so no Analysis reads the whole tier again.
            shared.keep_slices(tier, rows)
        return rows


def clumps_configuration_problem(group: Any) -> str | None:
    """What is wrong with a tier's `clumps/` group's members, if anything: it holds exactly
    the one Clumping Configuration, `default/` (spec §18.1)."""
    if not isinstance(group, zarr.Group):
        return f"{CLUMPS_GROUP} is an array, not a group"
    names = sorted(name for name, _ in group.members())
    if names != [CLUMPS_CONFIGURATION]:
        return (f"{CLUMPS_GROUP}/ holds {names}; {CLUMPS_CONFIGURATION!r} is the one Clumping "
                "Configuration a release holds")
    return None


def clumps_array_problems(default: Any, n_rows: int) -> Iterable[str]:
    """What is wrong with the configuration's arrays: each of `CLUMPS_ARRAYS` present, in its
    dtype, with one entry per tier row."""
    for name, dtype in CLUMPS_ARRAYS.items():
        where = f"{CLUMPS_GROUP}/{CLUMPS_CONFIGURATION}/{name}"
        if name not in default:
            yield f"{where} is missing"
            continue
        array = default[name]
        if not isinstance(array, zarr.Array):
            yield f"{where} is a group, not an array"
            continue
        if array.dtype != dtype:
            yield f"{where} is {array.dtype}, not {dtype}"
        if array.shape != (n_rows,):
            held = f"{array.shape[0]} entries" if array.shape else "a scalar"
            yield f"{where} holds {held} and the tier {n_rows} rows"


def clumps_attribute_problem(default: Any) -> str | None:
    """What is wrong with the configuration's `clumps` attribute: present, an object, every key
    §18.1 requires there. The values are validation's to judge (`clumps.structure`)."""
    attribute = default.attrs.get(CLUMPS_ATTRIBUTE)
    where = f"{CLUMPS_GROUP}/{CLUMPS_CONFIGURATION}"
    if not isinstance(attribute, Mapping):
        return f"{where} has no {CLUMPS_ATTRIBUTE!r} attribute"
    missing = sorted(CLUMPS_ATTRIBUTE_KEYS - set(attribute))
    if missing:
        return f"{where}'s {CLUMPS_ATTRIBUTE!r} attribute lacks {missing}"
    for key in ANCESTRY_STORES:
        problem = ld_stores_problem(attribute, where, key)
        if problem:
            return problem
    return None


def ld_stores_problem(attribute: Mapping[str, Any], where: str, key: str) -> str | None:
    """What is wrong with the attribute's per-ancestry stores under `key` (`Y_STORES` or
    `MT_STORES`; any other key is a `KeyError`), if it holds any: an object of entries, each an
    object with every key `ANCESTRY_STORES` gives that key (§18.1, ADR 0109). The key is
    optional, so a group without it reads; what its entries' values mean is validation's to
    judge."""
    entry_keys = ANCESTRY_STORES[key]
    if key not in attribute:
        return None
    stores = attribute[key]
    if not isinstance(stores, Mapping):
        return f"{where}'s {key} is {stores!r}, not an object"
    for ancestry, entry in sorted(stores.items()):
        if not isinstance(entry, Mapping):
            return f"{where}'s {key}[{ancestry!r}] is {entry!r}, not an object"
        lacking = sorted(entry_keys - set(entry))
        if lacking:
            return f"{where}'s {key}[{ancestry!r}] lacks {lacking}"
    return None


def y_stores_problem(attribute: Mapping[str, Any], where: str) -> str | None:
    """What is wrong with the attribute's `ld_stores_y`: `ld_stores_problem` under `Y_STORES`."""
    return ld_stores_problem(attribute, where, Y_STORES)


def declares_clumps_of(declaration: Any, key: str) -> bool:
    """Whether a manifest's `clumps` entry (spec §2) declares the Clumps of the tier `key`."""
    return (isinstance(declaration, Mapping) and declaration.get("tier") == key
            and declaration.get("configuration") == CLUMPS_CONFIGURATION)


class TopHitTiers:
    """A store's top-hit threshold tiers, each opened once and kept (#244).

    A query facade holds one, so a repeated top-hit query reuses the tier group
    and the arrays its `TopHitTier` already opened instead of reading their
    metadata from the store again.
    """

    def __init__(
        self,
        root: zarr.Group,
        *,
        identity: ReleaseIdentity | None = None,
        clumps: Any = None,
        _scope: ReleaseScope | None = None,
    ):
        self.identity = group_identity(root, explicit=identity, _scope=_scope)
        self._root = root
        self._tiers: dict[str, TopHitTier | None] = {}
        # Each stored tier's key by its threshold, read once: choosing a tier reads every
        # tier's attributes, and a query must not do that again (#244).
        self._thresholds: dict[float, str] | None = None
        # The release's manifest's `clumps` entry (spec §2), None where it has none: which
        # tier's Clumps a reader may read (`TopHitTier.clumps`).
        self._clumps = clumps

    def tier(self, threshold: float) -> TopHitTier | None:
        """The tier for `threshold`, or None when the store has no such tier."""
        return self.by_key(threshold_key(threshold))

    def clumps_tier(self) -> TopHitTier | None:
        """Find the only tier that can carry Clumps and check its declaration."""
        key = threshold_key(CLUMPS_THRESHOLD)
        tier = self.by_key(key)
        if self._clumps is not None:
            if not declares_clumps_of(self._clumps, key):
                raise MalformedClumps(f"{self.identity}: malformed Clumps declaration")
            if tier is None:
                raise MalformedClumps(f"{self.identity} declares Clumps but has no Top-Hit tier")
        if (
            tier is not None and not tier.has_offsets
            and (tier.clumps_declared or tier.has_clumps())
        ):
            raise MalformedClumps(f"{self.identity}: Clumps require Top-Hit analysis_offsets")
        return tier

    def keys(self) -> list[str]:
        """Every tier group's key, sorted, whether or not its threshold parses."""
        try:
            group = self._root[TOP_HIT_GROUP]
        except KeyError:
            return []
        return sorted(name for name, _ in group.members())

    def by_key(self, key: str) -> TopHitTier | None:
        """The tier group `key` (`threshold_key`), or None when the store has none."""
        if key not in self._tiers:
            try:
                self._tiers[key] = TopHitTier(
                    self._root[f"{TOP_HIT_GROUP}/{key}"],
                    identity=self.identity,
                    clumps_declared=declares_clumps_of(self._clumps, key),
                )
            except KeyError:
                self._tiers[key] = None
        return self._tiers[key]

    def _keys_by_threshold(self) -> dict[float, str]:
        """Each stored tier's key, by the threshold it was written for; none without an index."""
        if self._thresholds is None:
            try:
                group = self._root[TOP_HIT_GROUP]
            except KeyError:
                self._thresholds = {}  # no index: kept too, so no query probes for it again
            else:
                self._thresholds = {tier_threshold(key, group[key]): key for key in group}
        return self._thresholds

    def stored_thresholds(self) -> list[float]:
        """The thresholds this store has a tier for, tightest first."""
        return sorted(self._keys_by_threshold())

    def at_or_above(self, threshold: float) -> tuple[float, TopHitTier] | None:
        """The tier a query at `threshold` reads (`index_tier`), with the threshold it was
        written for; None when the store has no tier that loose, or no Top-Hit Index."""
        by_threshold = self._keys_by_threshold()
        chosen = index_tier(threshold, by_threshold)
        if chosen is None:
            return None
        tier = self.by_key(by_threshold[chosen])
        assert tier is not None  # a member of the group just listed
        return chosen, tier

    def require_at_or_above(self, threshold: float) -> tuple[float, TopHitTier]:
        """`at_or_above`; `UnstoredThresholdError` when no stored tier is that loose."""
        found = self.at_or_above(threshold)
        if found is None:
            raise UnstoredThresholdError(threshold, self.stored_thresholds())
        return found

    def require(self, threshold: float) -> TopHitTier:
        """The tier for `threshold`; `UnstoredThresholdError` when there is none."""
        tier = self.tier(threshold)
        if tier is None:
            raise UnstoredThresholdError(threshold, self.stored_thresholds())
        return tier
