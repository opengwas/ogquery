"""Translate a legacy GWAS Store's ALIDs for clumping in a sorted LD Store."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ogquery.alid import parse_canonical_alid
from ogquery.alid_index import UNINDEXED
from ogquery.panel_axis import AnyVariantAxis, PanelVariantAxis


def legacy_clump_keys(
    axis: AnyVariantAxis, alids: Sequence[str]
) -> tuple[list[str], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Return the sorted LD lookup key, A1 swap and ambiguity for every ALID.

    In the reference-first spelling, a deletion and its reverse insertion at
    the same position can share one sorted key (ADR 0106 §6). Mark the input
    ambiguous whenever the whole Store's Variant Axis holds its reverse indel.
    Match through the shared axis even for a Hybrid's Dense Component.
    """
    keys = list(alids)
    swapped = np.zeros(len(keys), dtype=np.bool_)
    ambiguous = np.zeros(len(keys), dtype=np.bool_)
    indel_positions: list[int] = []
    reverse_keys: list[str] = []
    for index, alid in enumerate(alids):
        parsed = parse_canonical_alid(alid)
        if parsed is None:
            continue
        a1, a2 = parsed.effect_allele, parsed.other_allele
        locus = alid.rsplit(":", 2)[0]
        first, second = sorted((a1, a2))
        keys[index] = f"{locus}:{first}:{second}"
        swapped[index] = first != a1
        if len(a1) != len(a2):
            indel_positions.append(index)
            reverse_keys.append(f"{locus}:{a2}:{a1}")

    if reverse_keys:
        shared = axis.shared if isinstance(axis, PanelVariantAxis) else axis
        rows = shared.alid_index.search(reverse_keys)
        found = rows >= 0
        # A 0.2.x fixed-width index leaves long ALIDs to the Variant Table.
        for slot in np.flatnonzero(rows == UNINDEXED).tolist():
            found[slot] = shared.index_of(reverse_keys[slot]) is not None
        ambiguous[indel_positions] = found
    return keys, swapped, ambiguous
