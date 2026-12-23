"""A walk's domain errors cross a process pool intact (opengwas/opengwasdb#599).

A pool returns a worker's error to its parent pickled, and unpickles it by calling the
error's class with its `args`: the message alone. An error whose `__init__` takes other
arguments then fails to unpickle -- the pool's result thread dies, and the parent waits for
ever -- or is rebuilt with a message made from its message. Each error below is raised in a
forked worker and re-raised in the parent: the same class, message and attributes.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from forking import needs_fork

from ogquery import banded
from ogquery.analyses import UnknownAnalysisError
from ogquery.associations.record import InvalidAssociations, MissingSampleSize, State
from ogquery.cpra_query import NotNormalCpra
from ogquery.guard import IndexSpace, ReleaseIdentity, ReleaseMismatchError
from ogquery.identity import (
    InvalidAllele,
    MalformedIdentity,
    MissingChromosome,
    UnsupportedChromosome,
)
from ogquery.opening import UnreadableRelease
from ogquery.release import VariantTableReaderRequired
from ogquery.rho import OverflowOnlyAnalysisError
from ogquery.top_hits import UnstoredThresholdError


def _space(release: str) -> IndexSpace:
    return IndexSpace(ReleaseIdentity("OGS-00001", release), "analysis")


ERRORS: dict[str, Callable[[], BaseException]] = {
    "invalid_associations": lambda: InvalidAssociations(
        "a Dense grid",
        np.array([4, 9, 11]),
        np.array([0, 2, 2]),
        np.array([State.PARTIAL, State.FLAG_INVALID, State.PARTIAL]),
    ),
    "unknown_analysis": lambda: UnknownAnalysisError("GCST000000"),
    "not_normal_cpra": lambda: NotNormalCpra("1:10:AC:AG", "1:11:C:G"),
    "release_mismatch": lambda: ReleaseMismatchError(_space("r1"), _space("r2"), "an index"),
    "unsupported_chromosome": lambda: UnsupportedChromosome("Z", identifier="Z:1:A:C"),
    "missing_sample_size": lambda: MissingSampleSize("no reference N", ("a", "b")),
    "unreadable_release": lambda: UnreadableRelease("/a/release/z", ValueError("bad chunk")),
    "malformed_identity": lambda: MalformedIdentity("no ALID", identifier="1:1:N:C"),
    "missing_chromosome": lambda: MissingChromosome("chromosome is missing", identifier=":1:A:C"),
    "invalid_allele": lambda: InvalidAllele("allele 'N'", identifier="1:1:N:C"),
    "variant_table_reader": lambda: VariantTableReaderRequired(Path("/a/release"), "0.2.1"),
    "overflow_only": lambda: OverflowOnlyAnalysisError("d"),
    "unstored_threshold": lambda: UnstoredThresholdError(1e-3, [5e-8, 5e-6, 5e-4]),
}


def _raise(name: str) -> None:
    raise ERRORS[name]()


def _same(got: BaseException, want: BaseException) -> None:
    assert type(got) is type(want)
    assert str(got) == str(want) and got.args == want.args
    for key, value in vars(want).items():
        theirs = vars(got)[key]
        if isinstance(value, np.ndarray):
            assert np.array_equal(theirs, value)
        else:
            assert theirs == value, key


@needs_fork
@pytest.mark.parametrize("name", sorted(ERRORS))
def test_a_walk_error_crosses_a_process_pool_intact(name: str) -> None:
    with multiprocessing.get_context("fork").Pool(1) as pool:
        pending = pool.apply_async(_raise, (name,))
        with pytest.raises(BaseException) as raised:
            pending.get(timeout=30)
    _same(raised.value, ERRORS[name]())


def test_a_band_worker_s_error_is_the_band_read_s() -> None:
    """Through the walk's own pool (`banded.pooled`): the band that fails raises its error in
    the parent, intact, and the pool is not left waiting."""

    def read(band: tuple[int, int]) -> Any:
        if band[0] == 2:
            _raise("invalid_associations")
        return band

    with pytest.raises(InvalidAssociations) as raised:
        list(banded.pooled(read, [(0, 1), (1, 2), (2, 3), (3, 4)], 2))
    _same(raised.value, ERRORS["invalid_associations"]())
    assert raised.value.count == 3
