"""A 0.4.0 release's rsid index and alias index, read (issue opengwas/ogquery#19, part 2;
spec §1.1, §2, §4.0, §19, §20.0a; ADR 0110).

The fixture releases (`format_0_4`) hold #524's four arrays and `provenance.dbsnp`. Each test
asserts what the fixture plants before it asserts about it: the rs numbers it asks for are in
the index, the merged ones are in the alias index only, and one rsid names two rows.
"""

from __future__ import annotations

import json
import pickle
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from contract_reader import RELEASES
from format_0_4 import (
    ALIASES,
    RSID_ALIAS_FILENAMES,
    RSID_INDEX_FILENAMES,
    cpras,
    dbsnp_entry,
    rsid_names,
)

from ogquery.cpra_query import RsidAlias, RsidAliasWarning, VariantMissWarning
from ogquery.format import (
    MalformedDbsnpProvenance,
    UnsupportedCpraNormalForm,
    UnsupportedFormatVersion,
)
from ogquery.guard import ReleaseIdUnknown
from ogquery.identity import MalformedIdentity
from ogquery.release import open_release
from ogquery.resolve import resolve_rows
from ogquery.rsid_index import MalformedRsidIndex, MissingRsidIndex

HYBRID_ENTRY = pytest.mark.parametrize("entry", [".", "dense"], ids=["root", "component"])
DECLARATION_MODE = pytest.mark.parametrize(
    "refuse_declarations", [True, False], ids=["reader", "validator"]
)
INVALID_HYBRID_HALF = pytest.mark.parametrize(
    "invalid_half", [".", "dense"], ids=["invalid-root", "invalid-component"]
)
RSID_FILES = (*RSID_INDEX_FILENAMES, *RSID_ALIAS_FILENAMES)

pytestmark = pytest.mark.filterwarnings("ignore::ogquery.format.MixedCpraNormalForms")

LAYOUTS = [
    "dense_observed",
    "dense_completed",
    "ragged_observed",
    "ragged_completed",
    "hybrid_observed",
    "hybrid_completed",
]


@pytest.fixture(params=LAYOUTS)
def new(request: pytest.FixtureRequest, built_0_4: Any) -> Path:
    return Path(built_0_4(request.param))


def _query(path: Path) -> Any:
    return open_release(path).query()


def _ids(query: Any) -> list[str]:
    return [row["analysis_id"] for row in query.analyses_table().values()]


class Planted:
    """What a fixture release's rsid arrays hold, read from the arrays alone."""

    def __init__(self, release: Path) -> None:
        self.names = rsid_names(release)
        self.numbers = np.load(release / RSID_INDEX_FILENAMES[0]).tolist()
        merged = np.load(release / RSID_ALIAS_FILENAMES[0]).tolist()
        current = np.load(release / RSID_ALIAS_FILENAMES[1]).tolist()
        assert merged == sorted(ALIASES) and len(current) == len(ALIASES)
        self.aliases = dict(zip(merged, current, strict=True))
        # Row 5 and row 6 share an rsid: a multi-allelic site's.
        self.shared = self.names[5]
        assert self.shared is not None and self.names[6] == self.shared
        self.shared_rows = [r for r, n in enumerate(self.names) if n == self.shared]
        assert self.shared_rows == [5, 6]
        # A row that names one rsid alone.
        self.single_row = 10
        self.single = self.names[self.single_row]
        assert self.single is not None and self.names.count(self.single) == 1
        self.merged = min(self.aliases)
        self.current = f"rs{self.aliases[self.merged]}"
        assert f"rs{self.merged}" not in self.names, "a merged rsid names no live row"
        assert self.current in self.names
        self.current_rows = [r for r, n in enumerate(self.names) if n == self.current]
        # A row the index does not name: the table's `.`.
        self.unnamed = [r for r, n in enumerate(self.names) if n is None]
        assert self.unnamed, "the fixture plants a row with no rsid"


# --- seam 1: a hit, an alias, a miss, rs0 -----------------------------------------------


def test_rsid_resolution_searches_only_the_indexes_needed(new, monkeypatch):
    planted = Planted(new)
    axis = open_release(new).variant_axis(aliases=False)
    numbers = axis.rsid_index.names
    merged = axis._alias_index.merged
    searches = []
    searchsorted = np.searchsorted

    def record_search(index, key, *args, **kwargs):
        if index is numbers:
            searches.append(("current", int(key)))
        elif index is merged:
            searches.append(("alias", int(key)))
        return searchsorted(index, key, *args, **kwargs)

    monkeypatch.setattr(np, "searchsorted", record_search)
    for rsid, rows in (
        (planted.single, [planted.single_row]),
        (planted.shared, planted.shared_rows),
    ):
        searches.clear()
        resolved = axis.resolve_identifiers([rsid])
        assert resolved.indices.tolist() == rows
        assert resolved.aliases == () and resolved.misses == ()
        assert searches == [("current", int(rsid[2:]))]

    searches.clear()
    absent = 999999999
    assert absent not in planted.numbers and absent not in planted.aliases
    resolved = axis.resolve_identifiers([f"rs{absent}"])
    assert resolved.indices.size == 0
    assert resolved.aliases == ()
    assert [(m.identifier, m.reason) for m in resolved.misses] == [(f"rs{absent}", "rsid_absent")]
    assert searches == [("current", absent), ("alias", absent)]

    searches.clear()
    asked = f"rs{planted.merged}"
    resolved = axis.resolve_identifiers([asked])
    assert resolved.indices.tolist() == planted.current_rows
    assert resolved.aliases == (RsidAlias(asked, planted.current, axis.identity.release_id),)
    assert resolved.misses == ()
    assert searches == [
        ("current", planted.merged),
        ("alias", planted.merged),
        ("current", planted.aliases[planted.merged]),
    ]


def test_lookup_by_rsid_gives_the_rows_and_no_alias(new):
    planted = Planted(new)
    with _query(new) as q:
        found = q.lookup([planted.shared], _ids(q))
        assert found.count > 0
        assert set(found.variant_index.tolist()) <= {5, 6}
        assert found.aliases == () and found.misses == ()


def test_a_merged_rsid_finds_its_current_rows_and_reports_the_translation(new):
    planted = Planted(new)
    asked = f"rs{planted.merged}"
    release_id = open_release(new).release_id
    with _query(new) as q:
        found = q.lookup([asked], _ids(q))
        assert found.count > 0
        assert set(found.variant_index.tolist()) <= set(planted.current_rows)
        assert found.aliases == (RsidAlias(asked, planted.current, release_id),)
        rows = list(
            resolve_rows(q._analyses, q._variant_axis, found, include_variant_info=True)
        )
    assert {row["rsid"] for row in rows} == {planted.current}, "never the merged one asked"


def test_variants_warns_each_translation_as_an_rsid_alias_warning(new):
    planted = Planted(new)
    asked = f"rs{planted.merged}"
    with _query(new) as q, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = q.variants([asked, planted.single])
    aliases = [w.message for w in caught if isinstance(w.message, RsidAliasWarning)]
    assert [w.alias.identifier for w in aliases] == [asked]
    assert aliases[0].alias.rsid == planted.current
    assert not [w for w in caught if isinstance(w.message, VariantMissWarning)]
    assert set(rows) == {*planted.current_rows, planted.single_row}
    assert {rows[r]["rsid"] for r in planted.current_rows} == {planted.current}


def test_phewas_by_a_merged_rsid_reports_it_too(new):
    planted = Planted(new)
    asked = f"rs{planted.merged}"
    with _query(new) as q:
        found = q.phewas(asked)
        assert found.aliases and found.aliases[0].identifier == asked
        assert found.aliases[0].rsid == planted.current
        assert set(found.variant_index.tolist()) == {min(planted.current_rows)}


@pytest.mark.parametrize(
    "asked", ["rs999999999", "rs4294967295", "rs4294967296", "rs99999999999999"]
)
def test_an_absent_rsid_gives_no_row_and_a_named_miss(new, asked):
    """Absence, a number past uint32 included (spec §4.0, #544): no row, no alias, and an
    `rsid_absent` miss naming the identifier, so an empty answer is not "no association"."""
    with _query(new) as q:
        found = q.lookup([asked], _ids(q))
        assert found.count == 0 and found.aliases == ()
        [miss] = found.misses
        assert (miss.identifier, miss.reason, miss.cpra, miss.variant_index) == (
            asked, "rsid_absent", None, None,
        )
        with pytest.warns(VariantMissWarning) as caught:
            assert q.variants([asked]) == {}
        [warned] = [w.message for w in caught if isinstance(w.message, VariantMissWarning)]
        assert warned.miss == miss
        # A warning crosses a process boundary rebuilt as `cls(*args)` (pytest-xdist) or
        # pickled (multiprocessing): both give the record back, and the same message.
        for rebuilt in (type(warned)(*warned.args), pickle.loads(pickle.dumps(warned))):
            assert rebuilt.miss == miss and str(rebuilt) == str(warned)


@pytest.mark.parametrize("asked", ["rs0", "rs00", "rs007", "rs01"])
def test_rs0_and_a_leading_zero_are_refused(new, asked):
    with _query(new) as q:
        with pytest.raises(MalformedIdentity, match=asked):
            q.lookup([asked], _ids(q))
        with pytest.raises(MalformedIdentity, match=asked):
            q.phewas(asked)


def test_a_malformed_rsid_is_refused_before_any_row_is_looked_for(new):
    planted = Planted(new)
    with _query(new) as q:
        with pytest.raises(MalformedIdentity):
            q.lookup([planted.single, "rs0"], _ids(q))


def test_a_rows_rsid_cell_comes_from_the_index(new):
    planted = Planted(new)
    with _query(new) as q:
        table = q.variants_table()
    assert [table[row]["rsid"] for row in sorted(table)] == planted.names
    axis = open_release(new).variant_axis(aliases=False)
    got = axis.rsids_by_indices(
        np.arange(axis.n_variants), expect_space=axis.index_space
    ).tolist()
    assert got == planted.names


def test_a_resolved_row_names_its_rsid_or_dot(new):
    planted = Planted(new)
    cpra_list = cpras(new)
    asked = [cpra_list[planted.single_row], cpra_list[planted.unnamed[0]]]
    with _query(new) as q:
        found = q.lookup(asked, _ids(q))
        rows = list(
            resolve_rows(q._analyses, q._variant_axis, found, include_variant_info=True)
        )
    by_cpra = {row["cpra"]: row["rsid"] for row in rows}
    assert by_cpra[asked[0]] == planted.single
    assert by_cpra.get(asked[1], ".") == "."


def test_an_rsid_and_a_cpra_asked_together_keep_the_cpras_first(new):
    planted = Planted(new)
    cpra_list = cpras(new)
    axis = open_release(new).variant_axis(aliases=False)
    resolved = axis.resolve_identifiers([planted.single, cpra_list[20]])
    assert resolved.indices.tolist() == [20, planted.single_row]


# --- seam 2: each of the open refusals ---------------------------------------------------


def _copy(built_0_4: Any, tmp_path: Path, name: str = "ragged_observed") -> Path:
    return Path(shutil.copytree(built_0_4(name), tmp_path / "copy"))


def _resave(release: Path, name: str, edit: Any) -> None:
    array = np.load(release / name)
    np.save(release / name, edit(array))


def _refused(release: Path, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        open_release(release).variant_axis(aliases=False)


def _checked(release: Path, match: str) -> None:
    """Opening is cheap and does not read the arrays through; `check_rsid_indexes` does."""
    axis = open_release(release).variant_axis(aliases=False)
    with pytest.raises(MalformedRsidIndex, match=match):
        axis.check_rsid_indexes()


@HYBRID_ENTRY
@DECLARATION_MODE
@pytest.mark.parametrize("name", RSID_FILES)
def test_a_missing_file_of_the_four_is_refused_at_both_entry_points(
    built_0_4, tmp_path, name, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    (release / name).unlink()
    with pytest.raises(MissingRsidIndex, match=name):
        open_release(release / entry, refuse_declarations=refuse_declarations)


@HYBRID_ENTRY
@DECLARATION_MODE
@pytest.mark.parametrize("name", RSID_FILES)
def test_a_directory_at_a_declared_rsid_path_is_refused(
    built_0_4, tmp_path, name, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    path = release / name
    path.unlink()
    path.mkdir()
    with pytest.raises(MalformedRsidIndex) as error:
        open_release(release / entry, refuse_declarations=refuse_declarations)
    assert str(error.value) == f"{path}: expected a regular rsid index file"


@HYBRID_ENTRY
@DECLARATION_MODE
def test_a_hybrid_requires_its_component_manifest(built_0_4, tmp_path, entry, refuse_declarations):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    manifest = release / "dense" / "manifest.json"
    manifest.unlink()
    with pytest.raises(FileNotFoundError) as error:
        open_release(release / entry, refuse_declarations=refuse_declarations)
    assert error.value.filename == str(manifest)


@HYBRID_ENTRY
@DECLARATION_MODE
@INVALID_HYBRID_HALF
def test_a_hybrid_manifest_cannot_be_a_directory(
    built_0_4, tmp_path, entry, refuse_declarations, invalid_half
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    path = release / invalid_half / "manifest.json"
    recorded = path.read_bytes()
    path.unlink()
    path.mkdir()
    (path / "manifest.json").write_bytes(recorded)

    with pytest.raises((OSError, ReleaseIdUnknown)) as error:
        open_release(release / entry, refuse_declarations=refuse_declarations)
    if isinstance(error.value, OSError):
        assert error.value.filename == str(path)
    else:
        assert str(path) in str(error.value)


@HYBRID_ENTRY
@DECLARATION_MODE
@INVALID_HYBRID_HALF
def test_a_hybrid_refuses_a_future_format_on_either_half(
    built_0_4, tmp_path, entry, refuse_declarations, invalid_half
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    _edit_manifest(release / invalid_half, lambda m: m.update(format_version="0.5.0"))
    with pytest.raises(UnsupportedFormatVersion, match="'0.5.0'.*release series"):
        open_release(release / entry, refuse_declarations=refuse_declarations)


@HYBRID_ENTRY
@DECLARATION_MODE
@INVALID_HYBRID_HALF
def test_a_hybrids_grch37_manifest_is_refused_in_strict_mode(
    built_0_4, tmp_path, entry, refuse_declarations, invalid_half
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    _edit_manifest(release / invalid_half, lambda m: m.update(reference_assembly="GRCh37"))
    if refuse_declarations:
        with pytest.raises(UnsupportedCpraNormalForm, match="reference_assembly 'GRCh37'"):
            open_release(release / entry)
    else:
        opened = open_release(release / entry, refuse_declarations=False)
        assembly = "GRCh37" if entry == invalid_half else "GRCh38"
        assert opened.manifest.reference_assembly == assembly


@HYBRID_ENTRY
@DECLARATION_MODE
@pytest.mark.parametrize("older", [".", "dense"], ids=["older-root", "older-component"])
def test_a_hybrid_cannot_mix_cpra_and_alid_formats(
    built_0_4, tmp_path, entry, refuse_declarations, older
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")

    def older_manifest(m):
        m["format_version"] = "0.3.0"
        m.pop("cpra_normal_form")
        m["provenance"].pop("reference_sequence")
        m["provenance"].pop("admission")
        m["provenance"].pop("dbsnp", None)

    _edit_manifest(release / older, older_manifest)
    with pytest.raises(UnsupportedFormatVersion) as error:
        open_release(release / entry, refuse_declarations=refuse_declarations)
    root_version = "0.3.0" if older == "." else "0.4.0"
    component_version = "0.3.0" if older == "dense" else "0.4.0"
    assert str(error.value) == (
        f"{release / 'manifest.json'} declares format_version={root_version!r}, but "
        f"{release / 'dense' / 'manifest.json'} declares format_version={component_version!r}; "
        "a Hybrid and its Dense Component must both use CPRA or both use ALID formats"
    )


@HYBRID_ENTRY
@DECLARATION_MODE
def test_a_readable_hybrid_with_equal_invalid_declarations(
    built_0_4, tmp_path, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    for path in (release, release / "dense"):
        _edit_manifest(path, lambda m: m["cpra_normal_form"]["sequence"].update(digest="A" * 64))
    if refuse_declarations:
        with pytest.raises(UnsupportedCpraNormalForm):
            open_release(release / entry)
    else:
        opened = open_release(release / entry, refuse_declarations=False)
        assert opened.manifest.cpra_normal_form_entry["sequence"]["digest"] == "A" * 64
        with pytest.raises(UnsupportedCpraNormalForm):
            _ = opened.cpra_normal_form


def test_a_hybrid_query_validates_a_linked_components_real_parent(built_0_4, tmp_path):
    root = _copy(built_0_4, tmp_path, "hybrid_observed")
    other_root = Path(shutil.copytree(root, tmp_path / "other"))
    _edit_manifest(other_root, lambda m: m.update(format_version="0.3.0"))
    component = root / "dense"
    shutil.rmtree(component)
    component.symlink_to(other_root / "dense", target_is_directory=True)
    with pytest.raises(UnsupportedFormatVersion, match="must both use CPRA or both use ALID"):
        with _query(root):
            pass


@HYBRID_ENTRY
def test_a_hybrid_facade_reads_each_manifest_and_checks_each_rsid_path_once(
    built_0_4, tmp_path, monkeypatch, entry
):
    root = _copy(built_0_4, tmp_path, "hybrid_observed")
    reads = dict.fromkeys((root / "manifest.json", root / "dense" / "manifest.json"), 0)
    checks = dict.fromkeys((root / name for name in RSID_FILES), 0)
    original_open = Path.open
    original_lstat = Path.lstat

    def track_open(path, *args, **kwargs):
        if path in reads:
            reads[path] += 1
        return original_open(path, *args, **kwargs)

    def track_lstat(path):
        if path in checks:
            checks[path] += 1
        return original_lstat(path)

    monkeypatch.setattr(Path, "open", track_open)
    # Python 3.14's Path.lstat calls os.lstat directly.
    monkeypatch.setattr(Path, "lstat", track_lstat)
    for opens in (1, 2):
        with _query(root / entry) as query:
            assert query._variant_axis.resolve_identifiers(["rs1005"]).indices.size > 0
        assert reads == dict.fromkeys(reads, opens)
        assert checks == dict.fromkeys(checks, opens)


@pytest.mark.parametrize("opener", ["axis", "indexes"])
def test_a_standalone_reader_checks_the_rsid_paths(built_0_4, tmp_path, opener):
    from ogquery.rsid_integer_index import open_rsid_indexes
    from ogquery.variant_axis import NoVariantTable, VariantAxis

    release = _copy(built_0_4, tmp_path)
    path = release / RSID_FILES[0]
    path.unlink()
    path.mkdir()
    with pytest.raises(MalformedRsidIndex) as error:
        if opener == "axis":
            VariantAxis(release, NoVariantTable(release), format_version="0.4.0")
        else:
            open_rsid_indexes(release, 0)
    assert str(error.value) == f"{path}: expected a regular rsid index file"


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        (RSID_INDEX_FILENAMES[0], "<i4"),
        (RSID_INDEX_FILENAMES[0], "<u8"),
        (RSID_INDEX_FILENAMES[1], "<u4"),
        (RSID_INDEX_FILENAMES[1], "<i8"),
        (RSID_ALIAS_FILENAMES[0], "<i4"),
        (RSID_ALIAS_FILENAMES[1], "<u8"),
        (RSID_INDEX_FILENAMES[0], ">u4"),
    ],
)
def test_a_wrong_dtype_is_refused(built_0_4, tmp_path, name, dtype):
    release = _copy(built_0_4, tmp_path)
    _resave(release, name, lambda a: a.astype(dtype))
    _refused(release, MalformedRsidIndex, name)


@pytest.mark.parametrize("name", [*RSID_INDEX_FILENAMES, *RSID_ALIAS_FILENAMES])
def test_a_two_dimensional_array_is_refused(built_0_4, tmp_path, name):
    release = _copy(built_0_4, tmp_path)
    _resave(release, name, lambda a: a.reshape(-1, 1))
    _refused(release, MalformedRsidIndex, name)


def test_files_of_unequal_length_are_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    _resave(release, RSID_INDEX_FILENAMES[1], lambda a: a[:-1])
    _refused(release, MalformedRsidIndex, "length")
    other = tmp_path / "other"
    shutil.copytree(built_0_4("ragged_observed"), other)
    _resave(other, RSID_ALIAS_FILENAMES[1], lambda a: a[:-1])
    _refused(other, MalformedRsidIndex, "length")


def test_an_unsorted_rsid_index_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)

    def swap(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[[3, 4]] = a[[4, 3]]
        return a

    _resave(release, RSID_INDEX_FILENAMES[0], swap)
    _checked(release, "sorted")


def test_an_rs_number_of_zero_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    _resave(
        release, RSID_INDEX_FILENAMES[0], lambda a: np.concatenate([[0], a[1:]]).astype(a.dtype)
    )
    _refused(release, MalformedRsidIndex, "rs0")


def test_rows_that_do_not_rise_within_an_rs_number_are_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    planted = Planted(release)
    slots = [k for k, n in enumerate(planted.numbers) if f"rs{n}" == planted.shared]
    assert len(slots) == 2

    def swap(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[slots] = a[slots[::-1]]
        return a

    _resave(release, RSID_INDEX_FILENAMES[1], swap)
    _checked(release, "does not rise")


def test_a_row_outside_the_axis_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    n = len(cpras(release))

    def outside(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[-1] = n
        return a

    _resave(release, RSID_INDEX_FILENAMES[1], outside)
    _checked(release, "outside")


def test_a_row_named_twice_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)

    def twice(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[0] = a[1] = 3
        return a

    _resave(release, RSID_INDEX_FILENAMES[1], twice)
    _checked(release, "twice|rise")


def test_merged_numbers_that_do_not_strictly_rise_are_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    _resave(release, RSID_ALIAS_FILENAMES[0], lambda a: a[::-1].copy())
    _refused(release, MalformedRsidIndex, "strictly rising")
    other = tmp_path / "other"
    shutil.copytree(built_0_4("ragged_observed"), other)
    _resave(other, RSID_ALIAS_FILENAMES[0], lambda a: np.array([7, 7], dtype=a.dtype))
    _refused(other, MalformedRsidIndex, "strictly rising")


def test_an_alias_of_rs0_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    _resave(release, RSID_ALIAS_FILENAMES[1], lambda a: np.array([0, a[1]], dtype=a.dtype))
    _checked(release, "rs0")
    other = tmp_path / "other"
    shutil.copytree(built_0_4("ragged_observed"), other)
    _resave(other, RSID_ALIAS_FILENAMES[0], lambda a: np.array([0, a[1]], dtype=a.dtype))
    _refused(other, MalformedRsidIndex, "rs0|strictly")


def test_an_alias_whose_current_rsid_is_not_in_the_store_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    absent = 3_999_999_999
    assert absent not in Planted(release).numbers
    _resave(release, RSID_ALIAS_FILENAMES[1], lambda a: np.array([a[0], absent], dtype=a.dtype))
    _checked(release, f"rs{absent}")


def test_a_merged_number_that_is_a_live_rsid_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    live = Planted(release).numbers[3]
    _resave(release, RSID_ALIAS_FILENAMES[0], lambda a: np.array([a[0], live], dtype=a.dtype))
    _checked(release, f"rs{live}")


def _edit_manifest(release: Path, edit: Any) -> None:
    path = release / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_a_manifest_without_provenance_dbsnp_is_refused(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    _edit_manifest(release, lambda m: m["provenance"].pop("dbsnp"))
    _refused(release, MalformedDbsnpProvenance, "provenance.dbsnp")


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d.pop("aliases"), "aliases"),
        (lambda d: d.update(extra=1), "extra"),
        (lambda d: d.update(build=157), "build"),
        (lambda d: d["vcf"].update(md5="AB" * 16), "vcf.md5"),
        (lambda d: d["merged"].update(sha256="cd" * 16), "merged.sha256"),
        (lambda d: d["merged"].update(bytes="5"), "merged.bytes"),
        (lambda d: d["table"].update(format_version=3), "table.format_version"),
        (lambda d: d["table"].update(format_version=True), "table.format_version"),
        (lambda d: d["table"].update(format_version=2.0), "table.format_version"),
        (lambda d: d["table"].update(format="other"), "table.format"),
        (lambda d: d["table"].update(sequence_digest="ef" * 32), "sequence_digest"),
        (lambda d: d["variants"].update(named=-1), "variants.named"),
        (lambda d: d["variants"].update(absent=True), "variants.absent"),
        (lambda d: d.update(aliases=1.5), "aliases"),
    ],
)
def test_a_malformed_provenance_dbsnp_is_refused(built_0_4, tmp_path, edit, match):
    release = _copy(built_0_4, tmp_path)
    _edit_manifest(release, lambda m: edit(m["provenance"]["dbsnp"]))
    _refused(release, MalformedDbsnpProvenance, match)


def _table_version(version: int, disputed: int, absent: int = 0) -> Any:
    """Declare dbSNP table `version` with `disputed` variants, moving `absent` by `absent`."""

    def edit(d: dict[str, Any]) -> None:
        d["table"]["format_version"] = version
        d["variants"].update(disputed=disputed, absent=d["variants"]["absent"] + absent)

    return edit


def test_the_manifests_counts_must_equal_the_arrays(built_0_4, tmp_path):
    """Table version 1's `disputed` counts unnamed variants, so the three counts sum to the
    variants; version 2's counts named variants (the lowest of several rsids, opengwasdb
    #541), so `named + absent` does and `disputed` is at most `named`."""
    for n, (key, edit) in enumerate(
        (
        ("named", lambda d: d["variants"].update(named=d["variants"]["named"] + 1,
                                                 absent=d["variants"]["absent"] - 1)),
        ("aliases", lambda d: d.update(aliases=d["aliases"] + 1)),
        (r"named \+ absent", lambda d: d["variants"].update(absent=d["variants"]["absent"] + 1)),
        (r"named \+ absent \+ disputed", _table_version(1, 1)),
        (r"named \+ absent is", _table_version(2, 1, absent=-1)),
        (r"disputed .* more than named", _table_version(2, 10**6)),
        (None, _table_version(1, 1, absent=-1)),
        (None, _table_version(2, 1)),
        )
    ):
        release = Path(shutil.copytree(built_0_4("ragged_observed"), tmp_path / f"r{n}"))
        _edit_manifest(release, lambda m, edit=edit: edit(m["provenance"]["dbsnp"]))
        if key is None:
            manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
            assert manifest["provenance"]["dbsnp"]["variants"]["named"] >= 1  # 1 can be named
            open_release(release).variant_axis(aliases=False)
        else:
            _refused(release, MalformedDbsnpProvenance, key)


@HYBRID_ENTRY
@DECLARATION_MODE
def test_a_dense_component_carries_no_rsid_index_files(
    built_0_4, tmp_path, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    component = release / "dense"
    name = RSID_INDEX_FILENAMES[0]
    shutil.copyfile(release / name, component / name)
    with pytest.raises(MalformedDbsnpProvenance, match=f"Dense Component.*{name}"):
        open_release(release / entry, refuse_declarations=refuse_declarations)


def test_a_0_3_release_has_no_dbsnp_requirement():
    open_release(RELEASES / "dense_observed").variant_axis(aliases=False)


# --- seam 3: 0.3 reads its string index unchanged ----------------------------------------


def test_a_0_3_release_still_reads_its_string_index():
    axis = open_release(RELEASES / "dense_observed").variant_axis(aliases=False)
    assert axis.indices_by_alias("rs1003").tolist() == [3]
    assert axis.rsids_by_indices(np.array([3, 0]), expect_space=axis.index_space).tolist() == [
        "rs1003",
        None,
    ]
    resolved = axis.resolve_identifiers(["rs1003"])
    assert resolved.indices.tolist() == [3] and resolved.aliases == ()


# --- what a reader checks where it uses the arrays, though opening does not --------------


def test_an_alias_to_an_rsid_the_index_lacks_raises_when_asked_not_an_empty_answer(
    built_0_4, tmp_path
):
    release = _copy(built_0_4, tmp_path)
    planted = Planted(release)
    _resave(
        release,
        RSID_ALIAS_FILENAMES[1],
        lambda a: np.array([3_999_999_999, a[1]], dtype=a.dtype),
    )
    with _query(release) as q:
        with pytest.raises(MalformedRsidIndex, match="rs3999999999"):
            q.lookup([f"rs{planted.merged}"], _ids(q))
        # An rsid that is not that alias is unaffected.
        assert q.lookup([planted.single], _ids(q)).count > 0


def test_a_row_outside_the_axis_raises_when_its_rsid_is_asked(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    planted = Planted(release)
    n = len(cpras(release))
    slot = planted.numbers.index(int(planted.single[2:]))

    def outside(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[slot] = n
        return a

    _resave(release, RSID_INDEX_FILENAMES[1], outside)
    with _query(release) as q:
        with pytest.raises(MalformedRsidIndex, match="outside"):
            q.lookup([planted.single], _ids(q))


def test_a_sound_release_passes_the_full_check(new):
    open_release(new).variant_axis(aliases=False).check_rsid_indexes()


def test_a_0_3_release_has_no_integer_index_to_check():
    axis = open_release(RELEASES / "dense_observed").variant_axis(aliases=False)
    with pytest.raises(TypeError, match="0.4.0"):
        axis.check_rsid_indexes()


def test_associations_carry_their_aliases_through_take_remap_and_concat(new):
    planted = Planted(new)
    asked = f"rs{planted.merged}"
    with _query(new) as q:
        found = q.lookup([asked], _ids(q))
    assert found.aliases
    assert found.take(slice(0, 1)).aliases == found.aliases
    assert found.where(np.ones(found.count, dtype=bool)).aliases == found.aliases
    from ogquery.associations import Associations

    both = Associations.concat([found, found])
    assert both.aliases == found.aliases + found.aliases


# --- round 1: order and forbidden values are checked on first use, before any answer -----


def _first_use_refused(release: Path, rsid: str, match: str) -> None:
    """Opening does not read the arrays through; the first rsid answer does, and refuses."""
    with _query(release) as q:
        with pytest.raises(MalformedRsidIndex, match=match):
            q.lookup([rsid], _ids(q))


def test_swapped_interior_entries_raise_instead_of_a_bare_miss(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    numbers = np.load(release / RSID_INDEX_FILENAMES[0])
    rows = np.load(release / RSID_INDEX_FILENAMES[1])
    a, b = 3, 4
    assert 0 < a < len(numbers) - 2 and numbers[a] < numbers[b]
    numbers[[a, b]], rows[[a, b]] = numbers[[b, a]].copy(), rows[[b, a]].copy()
    np.save(release / RSID_INDEX_FILENAMES[0], numbers)
    np.save(release / RSID_INDEX_FILENAMES[1], rows)
    asked = f"rs{int(numbers[b])}"  # the one the search now misses
    _first_use_refused(release, asked, "sorted")


def test_an_interior_rs0_raises_on_first_use(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    planted = Planted(release)
    _resave(release, RSID_INDEX_FILENAMES[0], lambda a: _set(a, 3, 0))
    _first_use_refused(release, planted.single, "rs0|sorted")


def _set(array: np.ndarray, at: int, value: int) -> np.ndarray:
    array = array.copy()
    array[at] = value
    return array


def test_a_row_outside_the_axis_raises_on_first_use_whatever_is_asked(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    n = len(cpras(release))
    _resave(release, RSID_INDEX_FILENAMES[1], lambda a: _set(a, 3, n))
    # An rsid the index lacks: before, a bare miss; now the index is refused first.
    _first_use_refused(release, "rs999999999", "outside")


def test_an_unsorted_alias_index_raises_on_first_use(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    planted = Planted(release)
    first, last = np.load(release / RSID_ALIAS_FILENAMES[0])[[0, -1]].tolist()
    # Ends in order, interior entries not: only a pass over the array sees it.
    np.save(
        release / RSID_ALIAS_FILENAMES[0],
        np.array([first, 3_000_000_000, 2_000_000_000, last], dtype="<u4"),
    )
    current = int(planted.aliases[first])
    np.save(release / RSID_ALIAS_FILENAMES[1], np.array([current] * 4, dtype="<u4"))
    manifest_aliases = 4
    _edit_manifest(release, lambda m: m["provenance"]["dbsnp"].update(aliases=manifest_aliases))
    _first_use_refused(release, "rs2000000000", "strictly rising")


def test_an_interior_alias_of_rs0_raises_on_first_use(built_0_4, tmp_path):
    release = _copy(built_0_4, tmp_path)
    planted = Planted(release)
    _resave(release, RSID_ALIAS_FILENAMES[1], lambda a: _set(a, 1, 0))
    _first_use_refused(release, f"rs{planted.merged}", "rs0")


def test_the_first_use_check_runs_once_per_index(built_0_4, tmp_path, monkeypatch):
    from ogquery import rsid_integer_index as module

    release = _copy(built_0_4, tmp_path)
    calls = []
    original = module._rising
    monkeypatch.setattr(
        module, "_rising", lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    )
    planted = Planted(release)
    axis = open_release(release).variant_axis(aliases=False)
    assert not calls, "opening reads no array through"
    for _ in range(3):
        axis.resolve_identifiers([planted.single])
        axis.resolve_identifiers([f"rs{planted.merged}"])
    assert len(calls) == 2  # the rsid index's, and the alias index's


# --- round 1: an oversized rsid is absent ------------------------------------------------


@pytest.mark.parametrize("digits", [11, 12, 5_000])
def test_an_oversized_rsid_is_an_absent_rsid(new, digits):
    asked = "rs1" + "0" * (digits - 1)
    with _query(new) as q:
        found = q.lookup([asked], _ids(q))
        assert found.count == 0 and found.aliases == ()
        assert [(m.identifier, m.reason) for m in found.misses] == [(asked, "rsid_absent")]


# --- round 1: a Dense Component declares no dbsnp, from either entry point ---------------


@HYBRID_ENTRY
@DECLARATION_MODE
@pytest.mark.parametrize("value", [None, "entry"])
def test_a_dense_component_with_dbsnp_is_refused(
    built_0_4, tmp_path, value, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    dbsnp = None if value is None else dbsnp_entry(1, 1, 1)
    _edit_manifest(release / "dense", lambda m: m["provenance"].update(dbsnp=dbsnp))
    with pytest.raises(MalformedDbsnpProvenance, match="Dense Component"):
        open_release(release / entry, refuse_declarations=refuse_declarations)


# --- strict release admission for the complete rsid and alias declaration ---------


def _without_rsid_support(release: Path) -> None:
    for name in RSID_FILES:
        (release / name).unlink()
    _edit_manifest(release, lambda m: m["provenance"].pop("dbsnp"))


@HYBRID_ENTRY
@DECLARATION_MODE
def test_a_hybrid_without_dbsnp_and_its_indexes_is_refused_at_open(
    built_0_4, tmp_path, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    _without_rsid_support(release)
    with pytest.raises(MissingRsidIndex, match="provenance.dbsnp"):
        open_release(release / entry, refuse_declarations=refuse_declarations)


@pytest.mark.parametrize("layout", ["dense_observed", "ragged_observed"])
def test_a_standalone_release_without_dbsnp_and_its_indexes_is_refused_at_open(
    built_0_4, tmp_path, layout
):
    release = _copy(built_0_4, tmp_path, layout)
    _without_rsid_support(release)
    with pytest.raises(MissingRsidIndex, match="provenance.dbsnp"):
        _query(release)


def test_a_direct_axis_without_dbsnp_and_its_indexes_is_refused(built_0_4, tmp_path):
    from ogquery.variant_axis import NoVariantTable, VariantAxis

    release = _copy(built_0_4, tmp_path)
    _without_rsid_support(release)
    with pytest.raises(MissingRsidIndex, match="provenance.dbsnp"):
        VariantAxis(release, NoVariantTable(release), format_version="0.4.0")


def test_a_private_validation_axis_can_check_cpras_without_reading_rsid_files(
    built_0_4, tmp_path
):
    from ogquery.variant_axis import NoVariantTable, VariantAxis

    release = _copy(built_0_4, tmp_path)
    first = cpras(release)[0]
    _without_rsid_support(release)
    axis = VariantAxis(
        release, NoVariantTable(release), format_version="0.4.0", _rsid_support=False
    )
    try:
        assert axis.resolve_identifiers([first]).indices.tolist() == [0]
        with pytest.raises(MissingRsidIndex):
            axis.resolve_identifiers(["rs1005"])
        with pytest.raises(MissingRsidIndex):
            axis.rsids_by_indices(np.array([0]), expect_space=axis.index_space)
        with pytest.raises(MissingRsidIndex):
            axis.check_rsid_indexes()
    finally:
        axis.close()


@HYBRID_ENTRY
@DECLARATION_MODE
@pytest.mark.parametrize("files", ["all", "partial", "directory"])
def test_the_index_without_the_declaration_is_refused_at_open(
    built_0_4, tmp_path, files, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    if files == "partial":
        (release / RSID_INDEX_FILENAMES[0]).unlink()
    elif files == "directory":
        for name in RSID_FILES:
            (release / name).unlink()
        (release / RSID_FILES[0]).mkdir()
    _edit_manifest(release, lambda m: m["provenance"].pop("dbsnp"))
    with pytest.raises(MalformedDbsnpProvenance, match="provenance.dbsnp"):
        open_release(release / entry, refuse_declarations=refuse_declarations)


@HYBRID_ENTRY
@DECLARATION_MODE
def test_the_declaration_without_any_index_file_is_refused_at_open(
    built_0_4, tmp_path, entry, refuse_declarations
):
    release = _copy(built_0_4, tmp_path, "hybrid_observed")
    for name in RSID_FILES:
        (release / name).unlink()
    with pytest.raises(MissingRsidIndex, match="provenance.dbsnp is declared"):
        open_release(release / entry, refuse_declarations=refuse_declarations)
