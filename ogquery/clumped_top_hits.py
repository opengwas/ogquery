"""Clumps on the Top-Hit Query's associations (opengwasdb#419, ADR 0106)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np

from ogquery.associations import Associations, Status
from ogquery.ld.format import REncoding
from ogquery.top_hits import (
    ANCESTRY_STORE_ENTRY_KEYS,
    MT_STORES,
    Y_STORES,
    MalformedClumps,
    TierClumps,
)

if TYPE_CHECKING:
    from ogquery.ld import LDStore

_ABSENT = -1
_IMPUTED = -2
_AMBIGUOUS = -3
_NOT_CLUMPED = -4
_HAPLOID_STORES = {"Y": Y_STORES, "MT": MT_STORES}
_STORED_KB = 10_000
STORED_THRESHOLD = 5e-8


class ClumpUnavailable(ValueError):
    """A Top-Hit Query cannot find an LD Store for the requested Analysis."""


@dataclass(frozen=True)
class TopHitClumpOptions:
    """Select an open LD Store, ancestry defaults or different clumping settings.

    The caller owns the handles. If no explicit setting is supplied, choose the LD Store's
    t_far and a 10,000-kb window, the settings used to build the stored Clumps.
    """

    ld_store: LDStore | None = None
    ld_stores: Mapping[str, LDStore] = field(default_factory=dict)
    r2: float | None = None
    kb: float | None = None


@dataclass(frozen=True)
class ClumpConfiguration:
    """The LD Store identity and clumping settings behind one row."""

    name: str
    kind: str
    format_version: str
    samples_sha256: str | None
    provenance_sha256: str
    r2: float
    kb: float


@dataclass(frozen=True, eq=False)
class ClumpedTopHits:
    """Clumped associations in genomic order and per-row Clumps details.

    `lead_variant_index` is in the associations' Variant Index space. It is -1 for a row
    outside any clump, whose r is NaN. A lead names its own index. The status says whether
    a row is a lead, a member, absent from the LD Store, ambiguous, or imputed.
    """

    associations: Associations
    lead_variant_index: np.ndarray
    r: np.ndarray
    clump_status: np.ndarray
    source: np.ndarray
    ld_store: tuple[ClumpConfiguration | None, ...]

    def _take(self, rows: np.ndarray) -> ClumpedTopHits:
        return ClumpedTopHits(
            self.associations.take(rows),
            self.lead_variant_index[rows],
            self.r[rows],
            self.clump_status[rows],
            self.source[rows],
            tuple(self.ld_store[i] for i in rows),
        )

    def _finish(self, *, observed_only: bool, limit: int | None) -> ClumpedTopHits:
        """Apply filters to completed clumps. A limit keeps every member of a selected lead."""
        result = self
        if observed_only:
            result = result._take(np.flatnonzero(result.associations.status != Status.IMPUTED))
        if limit is None:
            return result
        assoc = result.associations
        group = np.where(
            result.lead_variant_index >= 0, result.lead_variant_index, assoc.variant_index,
        )
        _, first, indices = np.unique(
            np.column_stack((assoc.analysis_index, group)), axis=0,
            return_index=True, return_inverse=True,
        )
        return result._take(np.flatnonzero(np.isin(indices, np.argsort(first)[:limit])))


def concatenate(parts: Sequence[ClumpedTopHits], empty: Associations) -> ClumpedTopHits:
    """Join Analysis slices in query order, using the ordinary answer's index spaces."""
    if not parts:
        return _result(empty, np.empty(0, dtype=np.int32), np.empty(0), "stored", ())
    return ClumpedTopHits(
        Associations.concat([part.associations for part in parts], with_n=empty.n is not None),
        np.concatenate([part.lead_variant_index for part in parts]),
        np.concatenate([part.r for part in parts]),
        np.concatenate([part.clump_status for part in parts]),
        np.concatenate([part.source for part in parts]),
        tuple(chain.from_iterable(part.ld_store for part in parts)),
    )


def _result(
    associations: Associations,
    lead: np.ndarray,
    r: np.ndarray,
    source: str,
    configurations: tuple[ClumpConfiguration | None, ...],
) -> ClumpedTopHits:
    """Convert slice offsets and markers into the public shared-index result."""
    clumped = lead >= 0
    public_lead = np.full(len(lead), -1, dtype=np.int32)
    public_lead[clumped] = associations.variant_index[lead[clumped]]
    labels = np.full(len(lead), "member", dtype=object)
    labels[lead == np.arange(len(lead))] = "lead"
    labels[lead == _ABSENT] = "absent"
    labels[lead == _IMPUTED] = "imputed"
    labels[lead == _AMBIGUOUS] = "ambiguous"
    return ClumpedTopHits(
        associations, public_lead, r, labels, np.full(len(lead), source, dtype=object),
        configurations,
    )


def _stored_configuration(entry: Mapping[str, Any], kb: float) -> ClumpConfiguration:
    return ClumpConfiguration(
        entry["name"], entry["kind"], entry["format_version"], entry["samples_sha256"],
        entry["provenance_sha256"], float(entry["r2"]), kb,
    )


def _stored_entries(
    attribute: Mapping[str, Any], ancestry: str, where: str
) -> dict[str, Mapping[str, Any]]:
    """Read only configuration and identity, since each Hybrid component counts its own rows."""
    entries: dict[str, Mapping[str, Any]] = {}
    if attribute["kb"] != _STORED_KB:
        raise MalformedClumps(f"{where}: invalid stored Clumps window {attribute['kb']!r}")
    for chrom, key in (("", "ld_stores"), *_HAPLOID_STORES.items()):
        stores = attribute.get(key, {})
        if not isinstance(stores, Mapping):
            raise MalformedClumps(f"{where}: stored Clumps {key} must be an object")
        if ancestry in stores:
            entry = stores[ancestry]
            if not isinstance(entry, Mapping) or not ANCESTRY_STORE_ENTRY_KEYS <= entry.keys():
                raise MalformedClumps(f"{where}: malformed stored Clumps {key} for {ancestry!r}")
            entries[chrom] = {name: entry[name] for name in ANCESTRY_STORE_ENTRY_KEYS}
    if "" not in entries and entries:
        raise MalformedClumps(
            f"{where}: haploid Clumps without a primary LD Store for {ancestry!r}"
        )
    return entries


def read_stored_clumps(
    associations: Associations,
    parts: Sequence[TierClumps | None],
    *,
    writer_order: np.ndarray,
    chromosomes: np.ndarray,
    ancestry: str,
    where: str,
) -> ClumpedTopHits | None:
    """Read all parts of an Analysis together. Hybrid offsets address the writer's order."""
    held = [part for part in parts if part is not None]
    if not held:
        return None
    if len(held) != len(parts):
        raise MalformedClumps(f"{where}: stored Clumps missing from a Hybrid component")
    entries = _stored_entries(held[0].attribute, ancestry, where)
    if any(_stored_entries(part.attribute, ancestry, where) != entries for part in held[1:]):
        raise MalformedClumps(f"{where}: stored Clumps configurations disagree across components")
    lead = np.concatenate([part.lead for part in held])
    codes = np.concatenate([part.r for part in held])
    rows = associations.take(writer_order)
    if len(lead) != rows.count:
        raise MalformedClumps(
            f"{where}: stored Clumps and Top-Hit associations have different lengths"
        )
    if not entries:
        if np.any(lead != _NOT_CLUMPED) or np.any(codes != REncoding.reserved_code):
            raise MalformedClumps(f"{where}: stored Clumps without an LD Store for {ancestry!r}")
        return None
    chromosomes = chromosomes[writer_order]
    _check_stored_rows(rows, lead, codes, chromosomes, where)
    r, configurations = _decode_stored_rows(entries, lead, codes, chromosomes, where)
    answer = _result(rows, lead, r, "stored", configurations)
    return answer._take(np.argsort(writer_order))


def _check_stored_rows(
    rows: Associations, lead: np.ndarray, codes: np.ndarray, chromosomes: np.ndarray, where: str
) -> None:
    clumped = lead >= 0
    leads = lead[clumped]
    if np.any((lead < _AMBIGUOUS) | (lead >= rows.count)):
        raise MalformedClumps(f"{where}: stored Clumps lead offsets or markers are out of range")
    if np.any(lead[leads] != leads) or np.any(chromosomes[clumped] != chromosomes[leads]):
        raise MalformedClumps(
            f"{where}: a stored Clump Lead does not lead itself on its chromosome"
        )
    if np.any((lead == _IMPUTED) != (rows.status == Status.IMPUTED)):
        raise MalformedClumps(f"{where}: stored Clumps markers disagree with imputed Top Hits")
    if np.any(codes[~clumped] != REncoding.reserved_code):
        raise MalformedClumps(f"{where}: stored Clumps assign an r code to a row without a lead")


def _decode_stored_rows(
    entries: Mapping[str, Mapping[str, Any]], lead: np.ndarray, codes: np.ndarray,
    chromosomes: np.ndarray, where: str,
) -> tuple[np.ndarray, tuple[ClumpConfiguration | None, ...]]:
    r = np.full(len(lead), np.nan)
    configurations: list[ClumpConfiguration | None] = [None] * len(lead)
    haploid = np.isin(chromosomes, list(_HAPLOID_STORES))
    primary = entries[""]
    for chrom, mask in (("", ~haploid), *((name, chromosomes == name) for name in _HAPLOID_STORES)):
        clumped = np.flatnonzero(mask & (lead >= 0))
        entry = entries.get(chrom)
        if entry is None:
            if len(clumped):
                raise MalformedClumps(
                    f"{where}: stored Clumps have no LD Store for chromosome {chrom}"
                )
            continue
        if entry["r_scale"] != primary["r_scale"] or not REncoding.admits(entry["r_scale"]):
            raise MalformedClumps(f"{where}: stored Clumps have an invalid r scale")
        configuration = _stored_configuration(entry, _STORED_KB)
        for index in np.flatnonzero(mask):
            configurations[index] = configuration
        encoding = REncoding(entry["r_scale"])
        try:
            r[clumped] = encoding.dequantise(codes[clumped])
        except ValueError as exc:
            raise MalformedClumps(f"{where}: stored Clumps have invalid r codes: {exc}") from exc
        if np.any(codes[clumped[lead[clumped] == clumped]] != encoding.scale):
            raise MalformedClumps(f"{where}: a stored Clump Lead does not have r = 1")
    return r, tuple(configurations)
