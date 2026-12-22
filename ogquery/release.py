"""A Store Release, opened read-only: its paths, its manifest and its arrays.

`open_release` reads a release's manifest and refuses a `format_version` this
build cannot interpret before anything else is read (ADR 0038 §2).
`StoreRelease` is the opened release every reader holds: where its artifacts
live, its Zarr data group opened read-only, its Hybrid Dense Component, its
Variant Axis, and the query facade over it.

From format 0.3.0 a Hybrid's Dense Component carries no Variant Axis and no
`analyses.tsv` of its own (#472): opened as a release, its `variant_axis` is the
shared one seen through `dense_to_shared.npy` (`panel_axis.PanelVariantAxis`), and
its `analyses_path` is the root's. Every reader of the component -- the query
facade, completion, the validator, the Indexed Variant Subset builder -- gets
them from here, so none reads a second copy.

Writing to a release -- staging, publishing, amending its provenance, opening
its arrays for writing or its `index.sqlite` -- is `opengwasdb.store.open`'s,
whose `OpenGWASDBStore` is this class with those added (#464). So is the Store
Variant Table's 0.2.x access (`opengwasdb.variants.legacy_table`): a 0.2 release
opened with no `legacy` opener has no Variant Axis, and `variant_axis` refuses it
(`VariantTableReaderRequired`), naming its `format_version` and how to make it a 0.3.0
one: `ogdb rewrite-release` for a 0.2.3 release, a rebuild from source for any earlier
one. A 0.3.0 release needs none: its axis reads the sidecars, and its
table refuses every read (`NoVariantTable`, #474).
"""

from __future__ import annotations

import json
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ogquery.arrays import open_group
from ogquery.encoding.plan import UnsupportedEncoding
from ogquery.enums import CompletionState, PrimaryStorageLayout
from ogquery.error_pickling import reduce_error
from ogquery.format import (
    LAST_0_2_FORMAT_VERSION,
    CpraNormalForm,
    MalformedDbsnpProvenance,
    UnsupportedCpraNormalForm,
    UnsupportedFormatVersion,
    carries_cpra,
    carries_variant_offsets,
    check_format_version,
    cpra_normal_form,
    dense_component_shares_axis,
    record_opened,
    require_equal_declarations,
)
from ogquery.guard import ReleaseIdUnknown
from ogquery.hybrid import DENSE_SUBDIR, DENSE_TO_SHARED_FILENAME
from ogquery.manifest import ReleaseScope, StoreManifest, release_scope_of
from ogquery.npy_sidecar import load_release_array
from ogquery.opening import UnreadableRelease, reading_release
from ogquery.panel_axis import AnyVariantAxis, PanelVariantAxis
from ogquery.rsid_index import MalformedRsidIndex
from ogquery.rsid_integer_index import _rsid_paths, require_rsid_support_consistent
from ogquery.top_hits import TopHitTiers
from ogquery.variant_axis import (
    LegacyTableOpener,
    LegacyVariantTable,
    NoVariantTable,
    VariantAxis,
)

if TYPE_CHECKING:
    from ogquery.facade import HybridStoreQuery, RaggedStoreQuery, StoreQuery


#: opengwasdb's command that rewrites a release of `REWRITABLE_FORMAT_VERSION` as 0.3.0,
#: which the Store Reader reads alone. It refuses every other version.
REWRITE_COMMAND = "ogdb rewrite-release"

#: The one version `REWRITE_COMMAND` rewrites: 0.2.3, the last of the 0.2 series, whose
#: features 0.3.0 keeps (`format.LAST_0_2_FORMAT_VERSION`). A 0.1.0 or 0.2.0-0.2.2 release
#: lacks one of them -- reference-first indels, the SE count -- and is rebuilt from source.
REWRITABLE_FORMAT_VERSION = LAST_0_2_FORMAT_VERSION


class VariantTableReaderRequired(ValueError):
    """A 0.2.x or 0.1.0 release opened without a reader for its Store Variant Table.

    Those formats answer a query's variants from `variants.tsv.gz` (BGZF and tabix), which
    needs pysam, and from `index.sqlite`; ogquery reads neither. The caller either passes
    a reader, `open_release(path, legacy=...)`, as opengwasdb's `open_store` does, or makes
    the release a 0.3.0 one: a 0.2.3 release is rewritten with `REWRITE_COMMAND`, and any
    earlier one is rebuilt from source, since the rewrite refuses it (opengwasdb's
    `store.rewrite`). The message says which applies. A `ValueError`, as the refusal was
    before it had a name.
    """

    def __init__(self, path: Path, format_version: str) -> None:
        self.path = path
        self.format_version = format_version
        if format_version == REWRITABLE_FORMAT_VERSION:
            remedy = (
                f"Rewrite it as 0.3.0 with `{REWRITE_COMMAND}` (opengwasdb), which ogquery "
                "reads alone"
            )
        else:
            remedy = (
                f"Rebuild it from source at format 0.3.0, which ogquery reads alone; "
                f"`{REWRITE_COMMAND}` rewrites only a {REWRITABLE_FORMAT_VERSION} release"
            )
        super().__init__(
            f"{path} is format_version {format_version}, whose queries read its Store "
            "Variant Table (a BGZF/tabix file), and it was opened without a reader for its "
            f"Store Variant Table. {remedy}, or pass open_release(..., legacy=...), as "
            "opengwasdb's open_store does"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuilt from its args and attributes, not its __init__'s (`ogquery.error_pickling`).
        return reduce_error(self)


def release_paths(path: Path) -> dict[str, Path]:
    return {
        "manifest": path / "manifest.json",
        "data": path / "data.zarr",
        "index": path / "index.sqlite",
        "analyses": path / "analyses.tsv",
        "variant_table": path / "variants.tsv.gz",
        "variant_tabix": path / "variants.tsv.gz.tbi",
        "variant_offsets": path / "variant_offsets.npy",
    }


def release_arrays(release: str | Path) -> Any:
    """The `data.zarr` group of the release at `release`, read-only.

    The one read-only open of a release's arrays: `StoreRelease.arrays` is this, for
    an opened release, and a reader holding only a path -- a staged release not yet
    published, a Hybrid's Dense Component, a builder adding to a release -- calls it
    directly (#473).
    """
    return open_group(release_paths(Path(release))["data"])


class ReleasePaths:
    """Artifact-path properties shared by an opened release and a staged one.

    Both ``StoreRelease`` (and so ``OpenGWASDBStore``) and ``StagedRelease`` set ``_paths`` (via
    ``release_paths()``) in ``__post_init__`` and inherit these instead of
    each re-deriving the same suffixes off ``self.path``.
    """

    _paths: dict[str, Path]

    @property
    def manifest_path(self) -> Path:
        return self._paths["manifest"]

    @property
    def data_path(self) -> Path:
        return self._paths["data"]

    @property
    def index_path(self) -> Path:
        return self._paths["index"]

    @property
    def analyses_path(self) -> Path:
        return self._paths["analyses"]

    @property
    def variant_table_path(self) -> Path:
        return self._paths["variant_table"]

    @property
    def variant_tabix_path(self) -> Path:
        return self._paths["variant_tabix"]

    @property
    def variant_offsets_path(self) -> Path:
        return self._paths["variant_offsets"]


#: What refuses `open_release`: a path the system cannot open (`OSError`, `MissingRsidIndex`
#: among them), a manifest that is not JSON, a format this build cannot read
#: (`UnsupportedFormatVersion`, and its `UnsupportedCpraNormalForm` and
#: `MalformedDbsnpProvenance`), a manifest with no `encoding` block (`UnsupportedEncoding`), a
#: release whose identity cannot be read (`ReleaseIdUnknown`), a malformed rsid index
#: (`MalformedRsidIndex`) and damaged metadata (`UnreadableRelease`, ogquery#69). Caught around
#: `open_release` alone; anything else is a bug.
OPENING_REFUSALS = (
    OSError,
    json.JSONDecodeError,
    UnreadableRelease,
    UnsupportedFormatVersion,
    UnsupportedEncoding,
    ReleaseIdUnknown,
    MalformedRsidIndex,
)


@dataclass(frozen=True)
class StoreRelease(ReleasePaths):
    """A local Store Release opened from an explicit path, read-only.

    Frozen: the manifest a caller holds never changes under them. `legacy` opens
    the release's 0.2.x Store Variant Table (`LegacyTableOpener`); it is carried
    to the Hybrid Dense Component, and it is what `variant_axis` reads through.
    Direct construction uses the supplied manifest for metadata. Index spaces are
    discovered from the manifest on disk when needed.
    """

    path: Path
    manifest: StoreManifest
    legacy: LegacyTableOpener | None = field(default=None, repr=False, compare=False)
    _discovered_scope: InitVar[ReleaseScope | None] = field(default=None, kw_only=True)
    _paths: dict[str, Path] = field(init=False, repr=False)
    _verified_scope: ReleaseScope | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _component_scope: ReleaseScope | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _shared_axis_scope: ReleaseScope | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _rsid_support: bool | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self, _discovered_scope: ReleaseScope | None) -> None:
        object.__setattr__(self, "_paths", release_paths(self.path))
        object.__setattr__(self, "_verified_scope", _discovered_scope)

    @property
    def _scope(self) -> ReleaseScope:
        scope = self._verified_scope
        if scope is None:
            scope = release_scope_of(self.path)
            object.__setattr__(self, "_verified_scope", scope)
        return scope

    def _shared_root_for_scope(self, scope: ReleaseScope) -> Path | None:
        hybrid = scope.hybrid_root
        if hybrid is None or not dense_component_shares_axis(scope.manifest.format_version):
            return None
        given = self.path.parent
        return given if given.resolve() == hybrid else hybrid

    @property
    def shared_root(self) -> Path | None:
        """The Hybrid release whose Variant Axis and `analyses.tsv` this one reads: set
        for a Dense Component from format 0.3.0 (#472), None when there is no manifest
        on disk yet or the release carries its own axis."""
        try:
            # A directly constructed release may gain its Hybrid root after this lookup.
            scope = self._verified_scope or release_scope_of(self.path)
        except ReleaseIdUnknown as error:
            if isinstance(error.__cause__, FileNotFoundError):
                return None
            raise
        return self._shared_root_for_scope(scope)

    @property
    def analyses_path(self) -> Path:
        root = self.shared_root
        return super().analyses_path if root is None else release_paths(root)["analyses"]

    @property
    def release_id(self) -> str:
        return self.manifest.release_id

    @property
    def cpra_normal_form(self) -> CpraNormalForm:
        """The form this release's keys and signs take (spec §21.2): its manifest entry from
        0.4.0, derived from its stamp before."""
        return cpra_normal_form(self.manifest)

    def dense_component(self) -> StoreRelease:
        """Open a Hybrid release's nested Dense Component release.

        The Dense Component (ADR 0026) is a Dense Store Release at
        ``<store>/dense``, built and completed by the unchanged dense machinery --
        it is opened the same way any release is. From 0.3.0 its Variant Axis and
        `analyses_path` are its Hybrid's (`shared_root`, #472).
        """
        self._require_hybrid()
        return open_release(self.path / DENSE_SUBDIR, legacy=self.legacy)

    def _dense_component_for_query(self) -> StoreRelease:
        """The component whose manifest was checked when this Hybrid was opened."""
        scope = self._component_scope
        if scope is None:
            return self.dense_component()
        component = StoreRelease(
            self.path / DENSE_SUBDIR, scope.manifest, self.legacy, _discovered_scope=scope
        )
        # The root's open already recorded the shared CPRA form for a 0.4.0 pair.
        if not carries_cpra(self.manifest.format_version):
            record_opened(component.cpra_normal_form, component.release_id)
        return component

    def _require_hybrid(self) -> None:
        if self.manifest.primary_layout is not PrimaryStorageLayout.HYBRID:
            raise ValueError(
                "dense_component() is only valid for a Hybrid release "
                f"(primary_layout={self.manifest.primary_layout})"
            )

    def arrays(self) -> Any:
        """Open this release's ``data.zarr`` group read-only (`release_arrays`)."""
        return release_arrays(self.path)

    def top_hit_tiers(self, root: Any = None) -> TopHitTiers:
        """This release's Top-Hit tiers, read from `root` (its `data.zarr`, opened here if
        None), knowing which tier's Clumps its manifest declares (spec §2, §18.1).

        `root` must be this release's own `data.zarr`, by its real path: a Hybrid and its
        Dense Component share an identity, but the component's tiers hold panel rows, so
        identity alone cannot tell one's arrays from the other's. A `data.zarr` that is a
        link into another release is not its own either, with `root` or without."""
        own = self._own_data()
        scope = self._scope
        if root is None:
            root = self.arrays()
        self._require_own_arrays(root, own)
        return TopHitTiers(root, clumps=self.manifest.clumps, _scope=scope)

    def _own_data(self) -> Path:
        """The real path of this release's `data.zarr`, refused where it resolves out of
        the release's own directory (a link into another release)."""
        own = (self.path / "data.zarr").resolve()
        if own.parent != self.path.resolve():
            raise ReleaseIdUnknown(
                f"{self.path / 'data.zarr'} resolves to {own}, outside the release at "
                f"{self.path}: its arrays are another release's"
            )
        return own

    def _require_own_arrays(self, root: Any, own: Path) -> None:
        local = getattr(root.store, "root", None)
        found = None if local is None else Path(local).resolve()
        if found != own or str(getattr(root, "path", "")).strip("/"):
            where = repr(root.store) if found is None else f"{found}/{root.path}".rstrip("/")
            raise ReleaseIdUnknown(
                f"the arrays at {where} are not the data.zarr of the release at {self.path} "
                f"({own}): its tiers are read from its own arrays"
            )

    def variant_axis(self, *, aliases: bool) -> AnyVariantAxis:
        """This release's Variant Axis; `aliases` also consults `variant_aliases`. For a
        0.3.0 Hybrid's Dense Component, the shared axis in its panel rows (#472)."""
        shared_root = self._shared_root_for_scope(self._scope)
        if shared_root is not None:
            # The Dense Component's rows, named by the shared axis: one ALID, position
            # and rsID index, the root's (#472). A 0.3.0 release has no `variant_aliases`.
            scope = self._shared_axis_scope
            if scope is None:
                root = open_release(shared_root, legacy=self.legacy)
            else:
                root = StoreRelease(
                    shared_root, scope.manifest, self.legacy, _discovered_scope=scope
                )
                if not carries_cpra(scope.manifest.format_version):
                    record_opened(root.cpra_normal_form, root.release_id)
                object.__setattr__(root, "_rsid_support", self._rsid_support)
            return PanelVariantAxis(
                root.own_variant_axis(aliases=False),
                load_release_array(self.path / DENSE_TO_SHARED_FILENAME),
            )
        return self.own_variant_axis(aliases=aliases)

    def own_variant_axis(self, *, aliases: bool) -> VariantAxis:
        """The Variant Axis this release's own files hold: every release's but a 0.3.0
        Dense Component's, which holds none and is refused (`DenseComponentSharesAxis`)."""
        scope = self._scope
        version = scope.manifest.format_version
        if self.legacy is not None:
            table: LegacyVariantTable = self.legacy(self.path, aliases=aliases)
        elif carries_variant_offsets(version):
            raise VariantTableReaderRequired(self.path, version)
        else:
            # 0.3.0 reads its sidecars, never the table (ADR 0105 §7, §8, #474).
            table = NoVariantTable(self.path)
        return VariantAxis(
            self.path,
            table,
            format_version=version,
            _scope=scope,
            _rsid_support=self._rsid_support,
        )

    def query(self) -> StoreQuery | RaggedStoreQuery | HybridStoreQuery:
        """The query facade over this release, by its layout (ADR 0033)."""
        from ogquery.facade import query_release

        return query_release(self)


def open_release(
    path: str | Path,
    *,
    legacy: LegacyTableOpener | None = None,
    refuse_declarations: bool = True,
) -> StoreRelease:
    """Open a local Store Release directory, read-only.

    The function intentionally opens exactly the path supplied by the
    caller. Release discovery and default selection belong to a higher-level
    catalogue. Raises ``UnsupportedFormatVersion`` if the release declares a
    format_version this build cannot interpret (ADR 0038 §2).

    A Hybrid needs a Dense Component manifest. Mixing CPRA and ALID formats in a
    Hybrid raises ``UnsupportedFormatVersion``. A 0.4.0 root missing the dbSNP
    declaration and indexes, or declaring dbSNP provenance with missing rsid files,
    raises ``MissingRsidIndex``. A declared rsid path that is not a regular file
    raises ``MalformedRsidIndex``. Rsid paths
    without that declaration, or a Dense Component carrying rsid paths or its own
    declaration, raise ``MalformedDbsnpProvenance``.

    By default each 0.4.0 manifest must declare a valid CPRA form, including its assembly,
    reference sequence and admission provenance. ``refuse_declarations=False`` allows a
    validator to open the release and judge those entries individually. A release with an
    invalid declaration is omitted from the opened-form registry. Format compatibility,
    equality of a Hybrid's shared declarations and consistency of dbSNP provenance with
    the rsid files are checked in both modes.
    """
    store_path = Path(path)
    manifest = _load_manifest(store_path)
    check_format_version(manifest.format_version, source=f"release at {store_path}")
    scope = release_scope_of(store_path, manifest=manifest)
    release = StoreRelease(store_path, manifest, legacy, _discovered_scope=scope)
    # The open-time metadata pass -- the Hybrid pair, the Zarr preflight, the tiers and subsets
    # enumerated -- raises a damaged `zarr.json` as `UnreadableRelease` (ogquery#69).
    with reading_release(store_path):
        partner = _check_release_envelope(release)
        # Refused here when the entry is absent, present where it is forbidden, or not 0.4.0's.
        try:
            form = release.cpra_normal_form
            if partner is not None and carries_cpra(manifest.format_version):
                cpra_normal_form(partner)
        except UnsupportedCpraNormalForm:
            if refuse_declarations:
                raise
            return release
        if carries_cpra(manifest.format_version):
            _require_mask_arrays(release, partner)
    record_opened(form, manifest.release_id)
    return release


def _load_manifest(directory: Path) -> StoreManifest:
    """`directory`'s `manifest.json`; one that is not JSON is `UnreadableRelease`, naming it."""
    location = directory / "manifest.json"
    with reading_release(location):
        return StoreManifest._load_file(location)


def _require_mask_arrays(release: StoreRelease, partner: StoreManifest | None) -> None:
    """Refuse a 0.4.0 release whose components hold the wrong mask arrays, before any query:
    a Reference-Completed component carrying `imputed`, or no `r2_pred`, and an Observed-Only
    one carrying either, judged by `record.resolve_mask` (spec §15) for the primary planes and
    for every Top-Hit tier and Indexed Variant Subset beside them (a tier of an older index may
    hold no mask; one that holds a mask holds the right one). A Hybrid's Ragged Overflow is
    observed by construction; its Dense Component is judged by its own manifest. A release
    without a `data.zarr` has no arrays to judge."""
    # Imported here: the association readers import this module's neighbours.
    from ogquery.associations.record import resolve_mask
    from ogquery.indexed import INDEXED_SUBSETS_GROUP
    from ogquery.stored import sequence_arrays
    from ogquery.top_hits import TOP_HIT_GROUP

    path, manifest = release.path, release.manifest
    layout = manifest.primary_layout

    def completed(owner: StoreManifest) -> bool:
        return owner.completion_state is CompletionState.REFERENCE_COMPLETED

    #: (directory, owner manifest, mask required, what, the component is a sequence)
    parts: list[tuple[Path, StoreManifest, bool, str, bool]] = []
    if layout is PrimaryStorageLayout.HYBRID:
        if partner is not None:
            parts.append((path, manifest, False, "Ragged Overflow", True))
            parts.append(
                (path / DENSE_SUBDIR, partner, completed(partner), "Dense Component", False)
            )
    elif layout is PrimaryStorageLayout.RAGGED:
        parts.append((path, manifest, completed(manifest), "Ragged component", True))
    else:
        parts.append((path, manifest, completed(manifest), "Dense grid", False))
    for directory, owner, required, what, sequence in parts:
        if not (directory / "data.zarr").is_dir():
            continue
        source = f"{what} of the release at {path}"
        root = release_arrays(directory)
        resolve_mask(
            sequence_arrays(directory) if sequence else root,
            required=required,
            format_version=owner.format_version,
            source=source,
        )
        groups = [
            (f"{source}: top-hit tier {name!r}", root[TOP_HIT_GROUP][name])
            for name in (sorted(root[TOP_HIT_GROUP].group_keys()) if TOP_HIT_GROUP in root else ())
        ]
        if INDEXED_SUBSETS_GROUP in root:
            groups += [
                (f"{source}: Indexed Variant Subset {name!r}", root[INDEXED_SUBSETS_GROUP][name])
                for name in sorted(root[INDEXED_SUBSETS_GROUP].group_keys())
            ]
        for where, group in groups:
            resolve_mask(
                group,
                required=required,
                format_version=owner.format_version,
                source=where,
                may_lack=True,
            )


def _require_no_rsid_support_on_component(component: StoreManifest, path: Path) -> None:
    """A Hybrid's Dense Component shares the root's Variant Axis (spec §2, §16)."""
    if "dbsnp" in component.provenance:
        raise MalformedDbsnpProvenance(
            f"{path / 'manifest.json'} is a Hybrid's Dense Component; provenance.dbsnp "
            "belongs in the root manifest (spec §2)"
        )
    present = _rsid_paths(path)
    if present:
        raise MalformedDbsnpProvenance(
            f"{path} is a Hybrid's Dense Component, which shares the root's rsid index files "
            f"(spec §2, §16); found {', '.join(present)} in the component"
        )


def _check_release_envelope(release: StoreRelease) -> StoreManifest | None:
    """Preflight rsid files and check a Hybrid's pair, returning the partner's manifest."""
    root, root_manifest = release.path, release.manifest
    hybrid_root = release._scope.hybrid_root
    partner = None
    if release.manifest.primary_layout is PrimaryStorageLayout.HYBRID:
        component = root / DENSE_SUBDIR
        component_manifest = _load_manifest(component)
        _require_hybrid_envelope(root, root_manifest, component, component_manifest)
        partner = component_manifest
        component_scope = release_scope_of(
            component, manifest=component_manifest, _hybrid_scope=release._scope
        )
        if component_scope.hybrid_root == release._scope.path:
            object.__setattr__(release, "_component_scope", component_scope)
    elif hybrid_root is not None:
        root = release.shared_root or hybrid_root
        parent_manifest = release._scope.hybrid_manifest
        assert parent_manifest is not None
        root_manifest = parent_manifest
        _require_hybrid_envelope(root, root_manifest, release.path, release.manifest)
        partner = root_manifest
        if release.shared_root is not None:
            root_scope = release_scope_of(root, manifest=root_manifest)
            object.__setattr__(release, "_shared_axis_scope", root_scope)
    if carries_cpra(root_manifest.format_version):
        has_rsid_support = require_rsid_support_consistent(root, root_manifest.provenance)
        object.__setattr__(release, "_rsid_support", has_rsid_support)
    return partner


def _require_hybrid_envelope(
    root: Path, root_manifest: StoreManifest, component: Path, manifest: StoreManifest
) -> None:
    # StoreManifest.from_dict has already checked whether each version is supported.
    cpra = carries_cpra(root_manifest.format_version)
    if carries_cpra(manifest.format_version) != cpra:
        raise UnsupportedFormatVersion(
            f"{root / 'manifest.json'} declares format_version={root_manifest.format_version!r}, "
            f"but {component / 'manifest.json'} declares "
            f"format_version={manifest.format_version!r}; "
            "a Hybrid and its Dense Component must both use CPRA or both use ALID formats"
        )
    if cpra:
        require_equal_declarations(
            root_manifest, str(root / "manifest.json"), manifest, str(component / "manifest.json")
        )
        _require_no_rsid_support_on_component(manifest, component)
