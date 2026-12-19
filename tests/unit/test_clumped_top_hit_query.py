"""Local Top-Hit Clumps fixtures for the Dense, Ragged and Hybrid adapters (#419).

Only the scratch releases' Variant Axis, Analyses and Top-Hit tiers are used. The
contract copies supply the layouts and their index spaces, including Hybrid's
non-identity panel map. These fixtures are for readers of the Top-Hit tiers.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from ogquery import ld
from ogquery.alid import RSID_DTYPE
from ogquery.alid_sidecar import write_alid_sidecar
from ogquery.clumped_top_hits import ClumpUnavailable, TopHitClumpOptions
from ogquery.position_sidecar import write_position_sidecar
from ogquery.release import open_release
from ogquery.source_alid_sidecar import write_source_alid_sidecar
from ogquery.top_hits import CLUMPS_KB, MalformedClumps

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

TESTS = Path(__file__).resolve().parents[1]
CONTRACT_RELEASES = TESTS / "contract" / "releases"
LD_STORE = TESTS / "ld" / "data" / "test-panel" / "store"
THRESHOLD = 5e-8
#: Every Clumping Window opengwasdb has stored Clumps at: 10,000 kb, then 8,000 since
#: opengwas/opengwasdb#566.
WINDOWS_KB = (10_000, 8_000)
LAYOUTS = ("dense", "ragged", "hybrid")
ANALYSIS = "assigned"
NO_ANCESTRY = "unassigned"

IMPUTED = "21:25700209:G:T"
MEMBER = "21:26000772:A:C"
LEAD = "21:26027634:C:G"
ABSENT = "21:26029000:A:T"
AMBIGUOUS = ("21:26029001:A:AT", "21:26029001:AT:A")
ALIDS = (IMPUTED, MEMBER, LEAD, ABSENT, *AMBIGUOUS)
Z = (20., 8., -11., 7., 9., 10.)
MEMBER_CODE = -408  # The Test Panel's signed r for MEMBER and LEAD at k=10 (scale 511).
RESERVED_CODE = -32768
R_SCALE = 511


@dataclass(frozen=True)
class ClumpedFixture:
    path: Path
    layout: str
    ld_store: Path
    provenance: dict[str, Any]
    kb: int


def _write_axis(path: Path, named_rows: tuple[int, ...]) -> None:
    n_rows = len(np.load(path / "variant_position.npy"))
    explicit = dict(zip(named_rows, ALIDS, strict=True))
    alids = []
    position = 0
    for index in range(n_rows):
        if index in explicit:
            alid = explicit[index]
            position = int(alid.split(":")[1])
        else:
            position += 1
            alid = f"21:{position}:A:G"
        alids.append(alid)
    write_alid_sidecar(path, alids)
    write_position_sidecar(
        path, ["21"] * n_rows, [int(alid.split(":")[1]) for alid in alids], chromosome_key=None
    )
    write_source_alid_sidecar(path, alids, alids)
    np.save(path / "variant_rsid_bytes.npy", np.empty(0, dtype=RSID_DTYPE))
    np.save(path / "variant_rsid_rows.npy", np.empty(0, dtype=np.int32))


def _ld_provenance(path: Path) -> dict[str, Any]:
    with ld.open(path) as panel:
        record = panel.provenance
        canonical = json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        return {
            "name": record["panel"]["id"],
            "kind": "ld_store",
            "format_version": record["format_version"],
            "samples_sha256": record["panel"]["samples_sha256"],
            "provenance_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "location": str(path),
            "reference_assembly": record["reference_assembly"],
            "n": record["panel"]["n"],
            "k": record["adjustment"]["k"],
            "t_far": panel.t_far,
            "t_partner": record["t_partner"],
            "near_bp": panel.near_bp,
            "far_bp": panel.far_bp,
            "r_scale": record["encoding"]["r_scale"],
            "r2": panel.t_far,
        }


def _write_tiers(
    path: Path,
    cases: tuple[int, ...],
    rows: tuple[int, ...],
    clump_lead: tuple[int, ...],
    provenance: dict[str, Any],
    kb: int,
    unassigned_as: str | None,
) -> None:
    """The selected cases hold the named rows as numbered in this component."""
    # Both Analyses contain the LD pair. Only the first has Assigned Ancestry. The second is
    # clumped too, as `unassigned_as`, when one is recorded: its MEMBER and LEAD are offsets
    # 0 and 1 of its slice, in the writer's (Dense-then-Overflow) order.
    second = tuple(i for i, case in enumerate(cases) if case in (1, 2))
    second_lead = [1 if unassigned_as else -4] * len(second)
    second_codes = [
        (MEMBER_CODE if cases[i] == 1 else R_SCALE) if unassigned_as else RESERVED_CODE
        for i in second
    ]
    n_assigned = len(cases)
    all_cases = (*cases, *(cases[i] for i in second))
    n_rows = len(all_cases)
    arrays = {
        "variant_index": np.array((*rows, *(rows[i] for i in second)), dtype=np.uint32),
        "analysis_index": np.repeat([0, 1], [n_assigned, len(second)]).astype(np.uint32),
        "analysis_offsets": np.array([0, n_assigned, n_rows], dtype=np.uint64),
        "z": np.array([Z[i] for i in all_cases], dtype=np.float32),
        "se": np.full(n_rows, 0.1, dtype=np.float32),
        "eaf": np.full(n_rows, 0.25, dtype=np.float32),
    }
    if 0 in cases:
        arrays["imputed"] = np.array([i == 0 for i in all_cases], dtype=np.uint8)

    tiers = zarr.open_group(str(path / "data.zarr"), mode="r+")["top_hits"]
    for key, threshold in (("p_5e_08", THRESHOLD), ("p_5e_06", 5e-6), ("p_5e_04", 5e-4)):
        tier = tiers.create_group(key, overwrite=True, attributes={"threshold": threshold})
        for name, data in arrays.items():
            tier.create_array(name, data=data)

    default = tiers["p_5e_08"].create_group("clumps/default")
    default.create_array("lead", data=np.array((*clump_lead, *second_lead), np.int32))
    codes = (RESERVED_CODE, MEMBER_CODE, R_SCALE, RESERVED_CODE, RESERVED_CODE, RESERVED_CODE)
    default.create_array(
        "r", data=np.array((*(codes[i] for i in cases), *second_codes), np.int16)
    )
    default.attrs["clumps"] = {
        "configuration": "default",
        "threshold": THRESHOLD,
        "tier_rows": n_rows,
        "score": "abs(z)",
        "ties": "store_variant_index",
        "kb": kb,
        "join": "r2_gt_distance_lt",
        "markers": {"absent": -1, "imputed": -2, "ambiguous": -3, "not_clumped": -4},
        "ld_stores": {
            "EUR": {
                **provenance,
                "analyses": 1,
                "rows_clumped": sum(lead >= -1 for lead in clump_lead),
                "rows_absent": clump_lead.count(-1),
                "rows_ambiguous": clump_lead.count(-3),
                "indel_rows_by_sorted_spelling": 0,
            }
        },
        "not_clumped": {"no_assigned_ancestry": 0 if unassigned_as else 1, "no_ld_store": {}},
        "opengwasdb": "0.19.0",
        "created_at": "2026-11-30T00:00:00Z",
        **({} if unassigned_as is None else {"unassigned_as": unassigned_as}),
    }
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["clumps"] = {"tier": "p_5e_08", "configuration": "default"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _clumped_release(
    tmp_path: Path, layout: str, kb: int, unassigned_as: str | None = None,
) -> ClumpedFixture:
    path = tmp_path / "release"
    shutil.copytree(CONTRACT_RELEASES / f"{layout}_completed", path)
    provenance = _ld_provenance(LD_STORE)
    (path / "analyses.tsv").write_text(
        "analysis_index\tanalysis_id\tassigned_ancestry\tn_loci_5e8\tn_unclumped_5e8\n"
        f"0\t{ANALYSIS}\tEUR\t1\t3\n"
        f"1\t{NO_ANCESTRY}\t\t\t\n",
        encoding="utf-8",
    )
    if layout == "hybrid":
        # The panel owns the first two and shared row 250. The first Overflow
        # row is the lead of a member in Dense, across both the axis and tier slices.
        _write_axis(path, (0, 1, 200, 250, 251, 252))
        _write_tiers(
            path / "dense", (0, 1, 3), (0, 1, 200), (-2, 3, -1), provenance, kb, unassigned_as,
        )
        _write_tiers(path, (2, 4, 5), (200, 251, 252), (3, -3, -3), provenance, kb, unassigned_as)
    else:
        rows = (0, 1, 2, 3, 4, 5)
        _write_axis(path, rows)
        _write_tiers(path, rows, rows, (-2, 2, 2, -1, -3, -3), provenance, kb, unassigned_as)
    return ClumpedFixture(path, layout, LD_STORE, provenance, kb)


Prepared = Callable[..., ClumpedFixture]
#: Each layout at each stored window, for a test whose outcome depends on the window.
WINDOW_PARAMS = [(layout, kb) for layout in LAYOUTS for kb in WINDOWS_KB]


def _window_id(param: tuple[str, int]) -> str:
    return f"{param[0]}-{param[1]}kb"


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Prepared:
    """`prepared(layout, kb=CLUMPS_KB, unassigned_as=None)`: the release built once per module
    and shared. **Read only**: a test that changes a release builds its own."""
    built: dict[tuple[str, int, str | None], ClumpedFixture] = {}

    def build(layout: str, kb: int = CLUMPS_KB, unassigned_as: str | None = None) -> ClumpedFixture:
        key = (layout, kb, unassigned_as)
        if key not in built:
            built[key] = _clumped_release(
                tmp_path_factory.mktemp("clumped"), layout, kb, unassigned_as,
            )
        return built[key]

    return build


@pytest.fixture(params=LAYOUTS)
def layout_release(prepared: Prepared, request: pytest.FixtureRequest) -> ClumpedFixture:
    """Each layout's shared release, at the current window; read only."""
    return prepared(request.param)


@pytest.fixture(params=WINDOW_PARAMS, ids=_window_id)
def window_release(prepared: Prepared, request: pytest.FixtureRequest) -> ClumpedFixture:
    """Each layout's shared release at each stored window; read only."""
    layout, kb = request.param
    return prepared(layout, kb)


@pytest.fixture(params=LAYOUTS)
def clumped_release(tmp_path: Path, request: pytest.FixtureRequest) -> ClumpedFixture:
    """Each layout's release, at the current window, private to a test that changes it."""
    return _clumped_release(tmp_path, request.param, CLUMPS_KB)


def test_fixture_rows_reach_each_query_adapter(layout_release: ClumpedFixture) -> None:
    release = open_release(layout_release.path)
    assert release.manifest.format_version == "0.3.0"
    assert release.manifest.primary_layout.value == layout_release.layout
    with release.query() as query:
        hits = query.top_hits(analysis_id=ANALYSIS, threshold=THRESHOLD)
        observed = query.top_hits(analysis_id=ANALYSIS, threshold=THRESHOLD, observed_only=True)
        variants = query.variants(list(ALIDS))
        assert tuple(variants[i]["alid"] for i in hits.variant_index) == ALIDS
        assert hits.z.tolist() == list(Z)
        assert tuple(variants[i]["alid"] for i in observed.variant_index) == ALIDS[1:]
        assert query.analyses_table()[1]["assigned_ancestry"] == ""


def test_fixture_has_persisted_clumps_in_every_component(layout_release: ClumpedFixture) -> None:
    release = open_release(layout_release.path)
    root = release.top_hit_tiers().require(THRESHOLD)
    assert root.clumps_declared
    root_clumps = root.clumps(0, expect_space=root.index_space)
    assert root_clumps is not None
    assert root_clumps.attribute["ld_stores"]["EUR"]["r_scale"] == R_SCALE
    unassigned = root.clumps(1, expect_space=root.index_space)
    assert unassigned is not None

    if layout_release.layout == "hybrid":
        dense = release.dense_component().top_hit_tiers().require(THRESHOLD)
        dense_clumps = dense.clumps(0, expect_space=dense.index_space)
        assert dense_clumps is not None
        # Offsets are into the Dense-then-Overflow slice.
        assert dense_clumps.lead.tolist() == [-2, 3, -1]
        assert dense_clumps.r.tolist() == [-32768, -408, -32768]
        assert root_clumps.lead.tolist() == [3, -3, -3]
        assert root_clumps.r.tolist() == [511, -32768, -32768]
        assert unassigned.lead.tolist() == [-4]
    else:
        assert root_clumps.lead.tolist() == [-2, 2, 2, -1, -3, -3]
        assert root_clumps.r.tolist() == [-32768, -408, 511, -32768, -32768, -32768]
        assert unassigned.lead.tolist() == [-4, -4]


def test_ld_fixture_has_the_signed_pair_and_reports_missing_variant() -> None:
    with ld.open(LD_STORE) as panel:
        assert panel.has([IMPUTED, MEMBER, LEAD]).tolist() == [True, True, True]
        clumps = panel.clump(
            [MEMBER, LEAD, ABSENT], [8., 11., 7.], r2=panel.t_far, kb=CLUMPS_KB
        )
    assert clumps.alid.tolist() == [MEMBER, LEAD]
    assert clumps.lead.tolist() == [LEAD, LEAD]
    assert clumps.r.tolist() == [-408 / 511, 1.]
    assert clumps.absent == (ABSENT,)


def test_query_reads_and_computes_the_same_clumps_across_layouts(
    window_release: ClumpedFixture,
) -> None:
    with (
        open_release(window_release.path).query() as query,
        ld.open(window_release.ld_store) as panel,
    ):
        stored = query.top_hits(analysis_id=ANALYSIS, clump=True)
        computed = query.top_hits(
            analysis_id=ANALYSIS, threshold=5e-6, clump=True,
            clump_options=TopHitClumpOptions(ld_stores={"EUR": panel}),
        )
        explicit_same = query.top_hits(
            analysis_id=ANALYSIS, clump=True, clump_options=TopHitClumpOptions(ld_store=panel),
        )
    assert stored.clump_status.tolist() == [
        "imputed", "member", "lead", "absent", "ambiguous", "ambiguous",
    ]
    lead_variant = int(stored.associations.variant_index[2])
    assert stored.lead_variant_index.tolist() == [-1, lead_variant, lead_variant, -1, -1, -1]
    assert stored.source.tolist() == ["stored"] * 6
    assert computed.source.tolist() == ["computed"] * 6
    assert explicit_same.source.tolist() == ["stored"] * 6
    np.testing.assert_array_equal(
        computed.associations.variant_index, stored.associations.variant_index,
    )
    np.testing.assert_array_equal(computed.lead_variant_index, stored.lead_variant_index)
    np.testing.assert_array_equal(computed.clump_status, stored.clump_status)
    np.testing.assert_array_equal(stored.r, [np.nan, -408 / 511, 1, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(computed.r, stored.r)
    # Read at the window the release records; another tier has none to follow, and names its own.
    assert {item.kb for item in stored.ld_store if item is not None} == {window_release.kb}
    assert computed.ld_store == tuple(
        None if item is None else replace(item, kb=CLUMPS_KB) for item in stored.ld_store
    )


def test_an_on_the_fly_clump_of_the_stored_tier_uses_the_stored_window(
    window_release: ClumpedFixture,
) -> None:
    with open_release(window_release.path).query() as query, ld.open(LD_STORE) as panel:
        stored = query.top_hits(analysis_id=ANALYSIS, clump=True)
        # Another r2 than the stored one, which the pair's r² (0.64) still clears.
        computed = query.top_hits(
            analysis_id=ANALYSIS, clump=True,
            clump_options=TopHitClumpOptions(ld_store=panel, r2=0.5),
        )
    assert computed.source.tolist() == ["computed"] * 6
    assert {item.kb for item in computed.ld_store if item is not None} == {window_release.kb}
    np.testing.assert_array_equal(computed.lead_variant_index, stored.lead_variant_index)
    np.testing.assert_array_equal(computed.clump_status, stored.clump_status)


@pytest.mark.parametrize("kb", [9_000, 10_000.5, None, "8000", [8_000]])
def test_a_stored_window_opengwasdb_never_wrote_is_refused_naming_it(
    tmp_path: Path, kb: object,
) -> None:
    fixture = _clumped_release(tmp_path, "dense", 8_000)
    data = zarr.open_group(fixture.path / "data.zarr", mode="r+")
    group = data["top_hits/p_5e_08/clumps/default"]
    group.attrs["clumps"] = {**group.attrs["clumps"], "kb": kb}
    with open_release(fixture.path).query() as query:
        with pytest.raises(MalformedClumps, match=re.escape(f"window kb {kb!r} ")):
            query.top_hits(analysis_id=ANALYSIS, clump=True)


def remove_stored_clumps(path: Path, *, hybrid: bool) -> None:
    """Remove the optional component and declaration from a private fixture release."""
    components = (path / "dense", path) if hybrid else (path,)
    for component in components:
        data = zarr.open_group(component / "data.zarr", mode="r+")
        del data["top_hits/p_5e_08/clumps"]
        manifest = component / "manifest.json"
        document = json.loads(manifest.read_text(encoding="utf-8"))
        del document["clumps"]
        manifest.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    ("layout", "kb"), WINDOW_PARAMS, ids=[_window_id(param) for param in WINDOW_PARAMS],
)
def test_same_tier_recomputes_the_stored_clumps_without_the_component(
    tmp_path: Path, layout: str, kb: int,
) -> None:
    clumped_release = _clumped_release(tmp_path, layout, kb)
    path = clumped_release.path
    with open_release(path).query() as query:
        stored = query.top_hits(analysis_id=ANALYSIS, clump=True, observed_only=True)
    remove_stored_clumps(path, hybrid=clumped_release.layout == "hybrid")
    with open_release(path).query() as query, ld.open(LD_STORE) as panel:
        computed = query.top_hits(
            analysis_id=ANALYSIS, clump=True, observed_only=True,
            clump_options=TopHitClumpOptions(ld_store=panel, kb=clumped_release.kb),
        )
        default = query.top_hits(
            analysis_id=ANALYSIS, clump=True, observed_only=True,
            clump_options=TopHitClumpOptions(ld_store=panel),
        )
    assert "imputed" not in computed.clump_status
    assert computed.source.tolist() == ["computed"] * 5
    np.testing.assert_array_equal(computed.lead_variant_index, stored.lead_variant_index)
    np.testing.assert_array_equal(computed.clump_status, stored.clump_status)
    np.testing.assert_array_equal(computed.r, stored.r)
    assert computed.ld_store == stored.ld_store
    # With no stored window to follow, the default is opengwasdb's current one, and named.
    assert {item.kb for item in default.ld_store if item is not None} == {CLUMPS_KB}


@pytest.mark.parametrize(("r2", "kb", "reason"), [
    (0.0, 100, ld.RefusalReason.THRESHOLD_BELOW_T_PARTNER),
    (0.02, 10_000, ld.RefusalReason.THRESHOLD_BELOW_T_FAR),
    (0.8, 10_001, ld.RefusalReason.WINDOW_OVER_FAR),
])
def test_native_ld_refusal_survives_an_empty_top_hit_slice(
    clumped_release: ClumpedFixture, r2: float, kb: float, reason: ld.RefusalReason,
) -> None:
    path = clumped_release.path
    if clumped_release.layout == "hybrid":
        roots = (path, path / "dense")
    else:
        roots = (path,)
    for component in roots:
        tier = zarr.open_group(component / "data.zarr", mode="r+")["top_hits/p_5e_06"]
        offsets = tier["analysis_offsets"]
        offsets[1:] = [offsets[1], offsets[1]]
    with open_release(path).query() as query, ld.open(LD_STORE) as panel:
        assert query.top_hits(analysis_id=NO_ANCESTRY, threshold=5e-6).count == 0
        with pytest.raises(ld.Refusal) as native:
            panel.clump([], [], r2=r2, kb=kb)
        with pytest.raises(ld.Refusal) as refused:
            query.top_hits(
                analysis_id=NO_ANCESTRY, threshold=5e-6, clump=True,
                clump_options=TopHitClumpOptions(ld_store=panel, r2=r2, kb=kb),
            )
    assert refused.value.reason == native.value.reason == reason
    assert str(refused.value) == str(native.value)


def test_unassigned_analysis_refusal_and_explicit_ld_override(
    layout_release: ClumpedFixture,
) -> None:
    with open_release(layout_release.path).query() as query, ld.open(LD_STORE) as panel:
        with pytest.raises(
            ClumpUnavailable,
            match="unassigned.*no Assigned Ancestry, no unassigned_as recorded.*no LD Store named",
        ):
            query.top_hits(analysis_id=NO_ANCESTRY, clump=True)
        answer = query.top_hits(clump=True, clump_options=TopHitClumpOptions(ld_store=panel))
    assert answer.associations.analysis_index.tolist() == [0] * 6 + [1] * 2
    assert answer.source.tolist() == ["stored"] * 6 + ["computed"] * 2


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kb", WINDOWS_KB)
@pytest.mark.parametrize(
    "threshold", [THRESHOLD, math.nextafter(THRESHOLD, 0)], ids=["5e-8", "keyed-as-5e-8"],
)
def test_an_unassigned_analysis_is_clumped_as_the_recorded_unassigned_as(
    prepared: Prepared, layout: str, kb: int, threshold: float,
) -> None:
    """Any threshold that selects the 5e-8 tier's rows (by its key) reads its Clumps too."""
    fixture = prepared(layout, kb, unassigned_as="EUR")
    with open_release(fixture.path).query() as query, ld.open(LD_STORE) as panel:
        stored = query.top_hits(analysis_id=NO_ANCESTRY, threshold=threshold, clump=True)
        # Recomputed from the ancestry mapping alone: EUR is the ancestry it is clumped as.
        computed = query.top_hits(
            analysis_id=NO_ANCESTRY, threshold=threshold, clump=True,
            clump_options=TopHitClumpOptions(ld_stores={"EUR": panel}, r2=0.5),
        )
        named = query.variants([MEMBER, LEAD])
    lead = next(index for index, row in named.items() if row["alid"] == LEAD)
    for answer in (stored, computed):
        assert answer.clump_status.tolist() == ["member", "lead"]
        assert answer.lead_variant_index.tolist() == [lead, lead]
        np.testing.assert_array_equal(answer.r, [-408 / 511, 1])
    assert stored.source.tolist() == ["stored"] * 2
    assert computed.source.tolist() == ["computed"] * 2
    assert {item.kb for item in stored.ld_store if item is not None} == {kb}
    assert {item.kb for item in computed.ld_store if item is not None} == {kb}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kb", WINDOWS_KB)
def test_a_tighter_threshold_filters_stored_clumps_or_recomputes_with_explicit_ld(
    prepared: Prepared, layout: str, kb: int,
) -> None:
    """1e-20 keeps LEAD (z = -11) and drops MEMBER (z = 8). The stored answer (#50) and
    recomputing with the recorded ancestry and window (#59) must agree."""
    fixture = prepared(layout, kb, unassigned_as="EUR")
    with open_release(fixture.path).query() as query, ld.open(LD_STORE) as panel:
        stored = query.top_hits(analysis_id=NO_ANCESTRY, threshold=1e-20, clump=True)
        with pytest.raises(ClumpUnavailable, match="unassigned_as ancestry 'EUR'"):
            query.top_hits(
                analysis_id=NO_ANCESTRY, threshold=1e-20, clump=True,
                clump_options=TopHitClumpOptions(ld_stores={"AFR": panel}),
            )
        computed = query.top_hits(
            analysis_id=NO_ANCESTRY, threshold=1e-20, clump=True,
            clump_options=TopHitClumpOptions(ld_stores={"EUR": panel}),
        )
        [lead] = query.variants([LEAD])
    for answer in (stored, computed):
        assert answer.associations.variant_index.tolist() == [lead]
        assert answer.clump_status.tolist() == ["lead"]
        assert answer.n_in_clump.tolist() == [1]
        assert {item.kb for item in answer.ld_store if item is not None} == {kb}
    assert stored.source.tolist() == ["stored"]
    assert computed.source.tolist() == ["computed"]


def test_a_clumped_answer_says_whether_its_limit_left_a_clump_out(
    layout_release: ClumpedFixture,
) -> None:
    # The Assigned Analysis's six hits are five clumps or lone rows: MEMBER joins LEAD's.
    with open_release(layout_release.path).query() as query:
        whole = query.top_hits(analysis_id=ANALYSIS, clump=True)
        cut = query.top_hits(analysis_id=ANALYSIS, clump=True, limit=1)
        every = query.top_hits(analysis_id=ANALYSIS, clump=True, limit=5)
    assert not whole.associations.truncated
    assert cut.associations.truncated
    assert every.associations.count == whole.associations.count
    assert not every.associations.truncated


def test_refuses_a_declared_component_without_its_tier(clumped_release: ClumpedFixture) -> None:
    data = zarr.open_group(clumped_release.path / "data.zarr", mode="r+")
    del data["top_hits/p_5e_08"]
    with open_release(clumped_release.path).query() as query:
        with pytest.raises(MalformedClumps, match="declares.*no Top-Hit tier"):
            query.top_hits(analysis_id=ANALYSIS, clump=True)


def test_sorted_ld_store_with_wrong_reference_assembly_is_refused(
    layout_release: ClumpedFixture, tmp_path: Path,
) -> None:
    other = tmp_path / "other-assembly"
    shutil.copytree(LD_STORE, other)
    group = zarr.open_group(other, mode="r+")
    group.attrs["ld_store"] = {**group.attrs["ld_store"], "reference_assembly": "GRCh37"}
    with open_release(layout_release.path).query() as query, ld.open(other) as panel:
        with pytest.raises(ld.InputError, match="reference assembly.*GRCh37"):
            query.top_hits(
                analysis_id=ANALYSIS, clump=True, clump_options=TopHitClumpOptions(ld_store=panel),
            )
