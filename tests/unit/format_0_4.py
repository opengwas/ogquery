"""A 0.4.0-shaped copy of a contract-bundle release, written to spec §4.0 and §21.5.

The bundle's releases are format 0.3.0 and are opengwasdb's, read only; the 0.4.0 bundle is
built by opengwasdb's integration branch (ogquery#18). Until it lands, ogquery's tests need
a 0.4.0 release, so this makes one from a 0.3.0 release, the way `format_0_2` makes a 0.2 one:

- the `variant_alid_*` sidecar is replaced by the `variant_cpra_*` one, and the
  `variant_source_alid_*` sidecar by the `variant_source_cpra_*` one (§21.5), each laid out
  as its 0.3.0 original (`ogquery.alid_sidecar.encode_alids`, `encode_source_alids`);
- every SNV's key is respelt REF:ALT with **ALT the allele its statistics were signed for**
  (0.3.0's A1, the effect allele), so the stored values are the ones the 0.3.0 release holds
  and every read must give them back unchanged; an indel keeps its reference-first key,
  `A1` as REF. Every new CPRA is asserted normal by shape (`trim_alleles` changes nothing);
- `variant_rsid_bytes.npy` / `variant_rsid_rows.npy` are replaced by #524's integer rsid index
  (`variant_rsid_index*.npy`, spec §4.0) holding each row's `rs<digits>` name, and its alias
  index (`variant_rsid_alias_*.npy`), which `ALIASES` plants; a 0.3 cell that is not one
  rsid (`rs77;rs78`, `.`) names no rsid. Row 6 is given row 5's rsid, so one rsid names two
  rows, as a multi-allelic site's does;
- each manifest (a Hybrid's Dense Component's too) is restamped 0.4.0 and gains
  `cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission` (§2), and the
  root's `provenance.dbsnp` (a Dense Component declares none); each
  Indexed Variant Subset's `source_format_version` is restamped;
- `variants.tsv.gz` is rewritten with 0.4.0's columns (`ref`, `alt`, `cpra`, `source_cpra`
  where 0.3's `effect_allele`, `other_allele`, `alid`, `source_alid` stood), plain gzip, which
  the tests' table reader reads as it reads a BGZF file.

`as_0_4(release, keys=..., resign=...)` can also **re-sign** rows, so a release carries values
a 0.3.0 release does not: `keys` names each row's CPRA, and every row in `resign` has its stored
z negated and its EAF complemented, as a build signs a statistic for ALT when the source's
effect allele was REF (§5, §9). That is only possible on a release whose `z` is `int16_fixed`
and whose `eaf` is `float32` (`dense_ranges`), where the stored planes are what is written.

One limit the tests accept: the rows are not re-sorted by (REF, ALT) as §4.0 sorts a
Variant Table, so rows at one position may stand in 0.3.0's allele order (no read depends on
it: the CPRA sidecar sorts its own keys).
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from format_0_2 import _alids, _restamp

from ogquery.alid_sidecar import AlidSidecar, write_alid_sidecar
from ogquery.cpra import trim_alleles
from ogquery.cpra_sidecar import CPRA_SIDECAR_FILENAMES, SOURCE_CPRA_SIDECAR_FILENAMES
from ogquery.encoding.codec import se_float16
from ogquery.npy_sidecar import release_maps
from ogquery.source_alid_sidecar import SourceAlidSidecar, write_source_alid_sidecar

#: A sequence digest as the manifest records one: 64 lower-case hex characters.
DIGEST = "263979d2475a76b5396c58dbeee0138d3548cf5011f53f2189662466c789e258"


def normal_form_entry(assembly: str = "GRCh38", digest: str = DIGEST) -> dict[str, Any]:
    """A 0.4.0 manifest's `cpra_normal_form` entry (spec §2)."""
    return {
        "alleles": "ref_alt",
        "signed_for": "alt",
        "indels": "left_aligned",
        "sequence": {"assembly": assembly, "digest": digest},
    }


def reference_sequence_entry(assembly: str = "GRCh38", digest: str = DIGEST) -> dict[str, Any]:
    """A 0.4.0 manifest's `provenance.reference_sequence` (spec §2): seven keys."""
    return {
        "assembly": assembly,
        "digest": digest,
        "sha256": "ab" * 32,
        "format": "ogquery-byte-genome",
        "format_version": "1.0",
        "path": "/reference/GRCh38.byte-genome",
        "source": {"fasta": "GRCh38.primary.fa.gz", "sha256": "cd" * 32},
    }


def admission_entry() -> dict[str, Any]:
    """A 0.4.0 manifest's `provenance.admission` (spec §2)."""
    return {"rules": "admission/17", "dropped": {"ref_mismatch": 0, "contig_not_primary": 3}}


#: The alias index a fixture release holds: merged rs number -> the rs number it was merged
#: into, the first and last rs numbers the rsid index names. Neither merged number is in it.
ALIASES: dict[int, str] = {7: "first", 4_000_000_000: "last"}

RSID_INDEX_FILENAMES = ("variant_rsid_index.npy", "variant_rsid_index_rows.npy")
RSID_ALIAS_FILENAMES = ("variant_rsid_alias_merged.npy", "variant_rsid_alias_current.npy")


def dbsnp_entry(
    named: int, aliases: int, n_variants: int, digest: str = DIGEST, disputed: int = 0
) -> dict[str, Any]:
    """A 0.4.0 root manifest's `provenance.dbsnp` (spec §4.0): seven keys."""
    return {
        "build": "157",
        "reference": "GRCh38.p14",
        "vcf": {
            "name": "GCF_000001405.40.gz", "bytes": 1234, "md5": "ab" * 16, "sha256": "cd" * 32,
        },
        "merged": {
            "name": "refsnp-merged.json.bz2", "bytes": 567, "md5": "ef" * 16, "sha256": "01" * 32,
        },
        "table": {
            "format": "opengwasdb-dbsnp-rsids", "format_version": 1, "sequence_digest": digest,
        },
        "variants": {
            "named": named, "absent": n_variants - named - disputed, "disputed": disputed,
        },
        "aliases": aliases,
    }


def rsid_numbers(cells: Sequence[str]) -> list[int | None]:
    """Each 0.3 table cell's rs number, None where it is not exactly one `rs<digits>`."""
    out: list[int | None] = []
    for cell in cells:
        found = re.fullmatch(r"rs([1-9][0-9]*)", cell)
        out.append(None if found is None else int(found.group(1)))
    return out


def write_rsid_indexes(release: Path, numbers: Sequence[int | None]) -> dict[int, int]:
    """The rsid index of `numbers` (each row's rs number or None) and `ALIASES`' alias index,
    written as spec §4.0 lays them out; returns the alias pairs written."""
    named = sorted((n, row) for row, n in enumerate(numbers) if n is not None)
    np.save(release / RSID_INDEX_FILENAMES[0], np.array([n for n, _ in named], dtype="<u4"))
    np.save(release / RSID_INDEX_FILENAMES[1], np.array([r for _, r in named], dtype="<i4"))
    held = [n for n, _ in named]
    pairs = {
        merged: held[0] if end == "first" else held[-1] for merged, end in ALIASES.items()
    }
    assert not set(pairs) & set(held), "a merged rs number names no live row"
    np.save(release / RSID_ALIAS_FILENAMES[0], np.array(sorted(pairs), dtype="<u4"))
    np.save(
        release / RSID_ALIAS_FILENAMES[1], np.array([pairs[m] for m in sorted(pairs)], dtype="<u4")
    )
    return pairs


def rsid_names(release: Path) -> list[str | None]:
    """Every row's rsid as the release's rsid index names it (`rsN`, None for a row it does
    not name), read from the arrays alone."""
    numbers = np.load(release / RSID_INDEX_FILENAMES[0])
    rows = np.load(release / RSID_INDEX_FILENAMES[1])
    n = len(cpras(release))
    out: list[str | None] = [None] * n
    for number, row in zip(numbers.tolist(), rows.tolist(), strict=True):
        assert out[row] is None
        out[row] = f"rs{number}"
    return out


def cpra_of(alid: str) -> str:
    """The 0.4.0 key of the 0.3.0 row `alid`: an SNV REF:ALT with ALT its A1, an indel as it was."""
    chrom, pos, a1, a2 = alid.split(":")
    if len(a1) == len(a2):
        chrom, pos, ref, alt = chrom, pos, a2, a1
    else:
        ref, alt = a1, a2
    assert trim_alleles(int(pos), ref, alt) == (int(pos), ref, alt), f"{alid} is not normal"
    return f"{chrom}:{pos}:{ref}:{alt}"


def as_0_4(
    release: Path,
    *,
    keys: Sequence[str] | None = None,
    resign: Collection[int] = (),
) -> Path:
    """The 0.3.0 release at `release`, rewritten as a 0.4.0 one in place (module docstring).

    `keys` gives each row's CPRA where the default (`cpra_of`) is not wanted, and `resign` the
    rows whose stored z and EAF are re-signed for ALT."""
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.3.0", f"{release} is not a 0.3.0 release"
    if manifest["primary_layout"] == "ragged" and (
        manifest["completion_state"] == "reference_completed"
    ):
        _se_as_float16(release)
    alids = _alids(release)
    sources = _sources(release, alids)
    numbers = _rsid_numbers_of_table(release)
    cpras = [cpra_of(alid) for alid in alids] if keys is None else list(keys)
    assert len(cpras) == len(alids)
    for cpra in cpras:
        _, pos, ref, alt = cpra.split(":")
        assert trim_alleles(int(pos), ref, alt) == (int(pos), ref, alt), f"{cpra} is not normal"
    renamed = dict(zip(alids, cpras, strict=True))
    values = [None if s is None else renamed.get(s, s) for s in sources]
    write_alid_sidecar(release, cpras, filenames=CPRA_SIDECAR_FILENAMES)
    write_source_alid_sidecar(release, values, cpras, filenames=SOURCE_CPRA_SIDECAR_FILENAMES)
    for name in (*AlidSidecar.FILENAMES, *SourceAlidSidecar.FILENAMES):
        (release / name).unlink()
    for name in ("variant_rsid_bytes.npy", "variant_rsid_rows.npy"):
        (release / name).unlink()
    write_rsid_indexes(release, numbers)
    _write_table(release, cpras, values, numbers)
    if resign:
        _resign(release, resign)
    scores = _completed_with_scores(release)
    if scores and manifest.get("primary_layout") == "ragged":
        _add_n_plane(release)
    if manifest.get("primary_layout") in ("dense", "hybrid"):
        _state_blank_scopes(release)
    named = int(len(np.load(release / RSID_INDEX_FILENAMES[0])))
    aliases = int(len(np.load(release / RSID_ALIAS_FILENAMES[0])))
    _restamp_manifest(release / "manifest.json", dbsnp_entry(named, aliases, len(cpras)))
    if (release / "dense" / "manifest.json").exists():
        _restamp_manifest(release / "dense" / "manifest.json")
    if scores:
        _record_sample_sizes(release)
    if scores and manifest.get("primary_layout") == "ragged":
        _record_largest_n(release)
    for zarr_root in (release / "data.zarr", release / "dense" / "data.zarr"):
        for subset in sorted((zarr_root / "indexed_subsets").glob("*/zarr.json")):
            _restamp(subset, "source_format_version", "0.4.0")
    return release


#: Each Analysis's `sample_size`, written into a completed 0.4.0 fixture's `analyses.tsv`
#: (the bundle's completed releases record none): the reference N an imputed cell's
#: `effective_n` is made from.
SAMPLE_SIZES = (10_000, 25_000)


def score_code(variant_index: int, analysis_index: int) -> int:
    """The `r2_pred` code a 0.4.0 fixture gives its imputed cell (variant, Analysis): in
    1..253, a function of the cell alone, so every copy of the cell (grid, CSR, by-variant
    index, top-hit tier, Indexed Variant Subset) holds the same one. Its variant index is
    the component's own (a Hybrid's Dense Component numbers its panel rows)."""
    return 1 + (variant_index * 37 + analysis_index * 101) % 253


def _completed_with_scores(release: Path) -> bool:
    """Replace every `imputed` mask under `release` by the `r2_pred` score plane 0.4.0
    stores in its place (spec §4.0 of the 0.4.0 amendment; opengwasdb#556): `uint8`, fill
    255, the same shape, chunks and shards, code `score_code` where the mask said imputed and
    255 elsewhere. Returns whether any mask was found, i.e. the release is completed."""
    found = False
    for data in (release / "data.zarr", release / "dense" / "data.zarr"):
        if data.is_dir():
            found |= _convert_group(zarr.open_group(str(data), mode="r+"))
    return found


def _cells_of(group: Any, mask: Any) -> tuple[np.ndarray, np.ndarray]:
    """Each cell of `mask`'s variant and Analysis index, in the array's own shape."""
    names = set(group.array_keys())
    if "analysis_index" in names and "variant_index" in names:  # a top-hit tier
        return np.asarray(group["variant_index"][:]), np.asarray(group["analysis_index"][:])
    if "analysis_index" in names:  # the by-variant copy: rows are grouped by variant
        offsets = np.asarray(group["offsets"][:], dtype=np.int64)
        variants = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        return variants, np.asarray(group["analysis_index"][:])
    if "offsets" in names:  # the CSR: rows are grouped by Analysis
        offsets = np.asarray(group["offsets"][:], dtype=np.int64)
        analyses = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        return np.asarray(group["variant_index"][:]), analyses
    if "variant_index" in names:  # an Indexed Variant Subset: (analysis, subset variant)
        variants = np.asarray(group["variant_index"][:])
        n_analyses = mask.shape[0]
        return (
            np.broadcast_to(variants, mask.shape),
            np.broadcast_to(np.arange(n_analyses)[:, None], mask.shape),
        )
    rows, cols = np.indices(mask.shape)  # the Dense grid
    return rows, cols


def _convert_group(group: Any) -> bool:
    found = False
    for name, member in list(group.members()):
        if isinstance(member, zarr.Group):
            found |= _convert_group(member)
        elif name == "imputed":
            flags = np.asarray(member[...])
            variants, analyses = _cells_of(group, member)
            codes = np.full(flags.shape, 255, dtype=np.uint8)
            for cell in zip(*np.nonzero(flags == 1), strict=True):
                codes[cell] = score_code(int(variants[cell]), int(analyses[cell]))
            made = group.create_array(
                "r2_pred",
                shape=member.shape,
                chunks=member.chunks,
                shards=member.shards,
                dtype="uint8",
                fill_value=255,
            )
            made[...] = codes
            del group["imputed"]
            found = True
    return found


def _se_as_float16(release: Path) -> None:
    """Re-encode the 0.3.0 completed Ragged release at `release` with `float16` SE.

    An N plane beside `int8_residual` SE was refused by the encoding plan until
    opengwas/opengwasdb#586 lifted ADR 0067 §4's rule; the fixture keeps the `float16` SE that
    rule asked of a completed Ragged release carrying N. Every SE is
    decoded by the 0.3.0 reader first, then stored as `float16` in the sequence and its
    by-variant copy; the residual model's side arrays go, and the manifest declares it."""
    from ogquery.release import open_release

    with open_release(release).query() as q:
        found = [q.analysis(row["analysis_id"]) for row in q.analyses_table().values()]
    root = zarr.open_group(str(release / "data.zarr"), mode="r+")
    ragged = root["ragged"]
    # The one rounding rule for a float16 SE (`codec.se_float16`), shared by every copy of a cell.
    se = se_float16(np.concatenate([f.se for f in found]))
    by_cell = {
        (int(v), int(a)): value
        for f in found
        for v, a, value in zip(
            f.variant_index, f.analysis_index, se_float16(f.se), strict=True
        )
    }
    # A Top-Hit tier holds each hit's decoded SE, which is the plane's float16 value.
    for name in sorted(root["top_hits"].group_keys()):
        tier = root["top_hits"][name]
        held = [
            by_cell[(int(v), int(a))]
            for v, a in zip(tier["variant_index"][:], tier["analysis_index"][:], strict=True)
        ]
        tier["se"][...] = np.array(held, dtype=np.float16).astype(np.float32)
    copy = ragged["by_variant"]
    variants, analyses = _cells_of(copy, copy["imputed"])
    copied = np.array(
        [by_cell[(int(v), int(a))] for v, a in zip(variants, analyses, strict=True)],
        dtype=np.float16,
    )
    for group, values in ((ragged, se), (copy, copied)):
        like = group["se"]
        shape, chunks, shards = like.shape, like.chunks, like.shards
        for name in ("se", "se_exception_index", "se_exception_value", "se_coefficients"):
            if name in group:
                del group[name]
        made = group.create_array(
            "se", shape=shape, chunks=chunks, shards=shards, dtype="float16", fill_value=np.nan
        )
        made[...] = values
    path = release / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["encoding"]["se"] = {"kind": "float16"}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def source_n(variant_index: int, analysis_index: int) -> int:
    """The source sample size a completed Ragged fixture's N plane holds on its observed cell
    (variant, Analysis): the fixture's `sample_size` is 50,000, and N varies per cell."""
    return 40_000 + variant_index * 7 + analysis_index


def _add_n_plane(release: Path) -> None:
    """Give the completed Ragged fixture at `release` a per-association N plane (ADR 0067), as
    0.4.0 completion carries it: observed rows hold `source_n`, imputed rows `N_MISSING`.
    Written to the sequence and to the by-variant copy, and declared in the manifest."""
    from ogquery.encoding.plan import N_MISSING

    path = release / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["encoding"]["n"] = {"kind": "uint32"}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _set_analysis_column(release, "sample_size_scope", "variant_level")
    ragged = zarr.open_group(str(release / "data.zarr"), mode="r+")["ragged"]
    for group in (ragged, ragged["by_variant"]):
        variants, analyses = _cells_of(group, group["r2_pred"])
        scored = np.asarray(group["r2_pred"][:]) != 255
        values = np.array(
            [
                N_MISSING if imputed else source_n(int(v), int(a))
                for imputed, v, a in zip(scored, variants, analyses, strict=True)
            ],
            dtype=np.uint32,
        )
        like = group["r2_pred"]
        made = group.create_array(
            "n", shape=like.shape, chunks=like.chunks, shards=like.shards,
            dtype="uint32", fill_value=N_MISSING,
        )
        made[...] = values


def _set_analysis_column(release: Path, column: str, value: str) -> None:
    """Set `column` of every Analysis row of `release`'s `analyses.tsv` to `value`."""
    path = release / "analyses.tsv"
    lines = path.read_text(encoding="utf-8").split("\n")
    at = lines[0].lstrip("#").split("\t").index(column)
    for i, line in enumerate(lines[1:], start=1):
        if line and not line.startswith("#"):
            cells = line.split("\t")
            cells[at] = value
            lines[i] = "\t".join(cells)
    path.write_text("\n".join(lines), encoding="utf-8")


def _state_blank_scopes(release: Path) -> None:
    """Write `analysis_level` where the 0.3 fixture at `release` leaves an Analysis's
    `sample_size_scope` blank: a 0.4.0 Dense or Hybrid builder states every Analysis's scope
    (spec §8), and the reader refuses a blank one (ADR 0006 §6). A stated scope stays."""
    path = release / "analyses.tsv"
    lines = path.read_text(encoding="utf-8").split("\n")
    at = lines[0].lstrip("#").split("\t").index("sample_size_scope")
    for i, line in enumerate(lines[1:], start=1):
        if line and not line.startswith("#"):
            cells = line.split("\t")
            cells[at] = cells[at].strip() or "analysis_level"
            lines[i] = "\t".join(cells)
    path.write_text("\n".join(lines), encoding="utf-8")


def _record_sample_sizes(release: Path) -> None:
    """Give each Analysis of the completed fixture at `release` its `SAMPLE_SIZES` where the
    bundle records none; a fixture's own `sample_size` (Ragged 50,000, Hybrid 1,000) stays."""
    path = release / "analyses.tsv"
    lines = path.read_text(encoding="utf-8").split("\n")
    columns = lines[0].lstrip("#").split("\t")
    size = columns.index("sample_size")
    for i, line in enumerate(lines[1:], start=1):
        if line and not line.startswith("#"):
            cells = line.split("\t")
            if not cells[size]:
                cells[size] = str(SAMPLE_SIZES[int(cells[0])])
            lines[i] = "\t".join(cells)
    path.write_text("\n".join(lines), encoding="utf-8")


def _record_largest_n(release: Path) -> None:
    """Record `completion_reference_n` for the completed Ragged fixture at `release`, as a
    0.4.0 completion since opengwasdb#587 does: each Analysis keeps per-variant N in its
    plane (`_add_n_plane`), so its reference N is the largest N it stores. Without it the
    fixture would be a completion whose reference N no evidence states, which the reader
    refuses (opengwasdb#579)."""
    from ogquery.encoding.plan import N_MISSING

    ragged = zarr.open_group(str(release / "data.zarr"), mode="r")["ragged"]
    offsets = np.asarray(ragged["offsets"][:])
    n = np.asarray(ragged["n"][:])
    largest = []
    for a in range(len(offsets) - 1):
        held = n[int(offsets[a]) : int(offsets[a + 1])]
        largest.append(int(held[held != N_MISSING].max()))
    path = release / "analyses.tsv"
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line]
    rows = [f"{lines[0]}\tcompletion_reference_n"]
    rows += [f"{line}\t{largest[int(line.split(chr(9))[0])]}" for line in lines[1:]]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _rsid_numbers_of_table(release: Path) -> list[int | None]:
    """Each row's rs number from the 0.3 table, with row 6 given row 5's: one rsid, two rows."""
    with gzip.open(release / "variants.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        cells = [line.rstrip("\n").split("\t")[6] for line in f if not line.startswith("#")]
    numbers = rsid_numbers(cells)
    assert numbers[5] is not None and numbers[6] is not None, "rows 5 and 6 name an rsid each"
    numbers[6] = numbers[5]
    return numbers


def _write_table(
    release: Path, cpras: list[str], sources: list[str | None], numbers: list[int | None]
) -> None:
    """`variants.tsv.gz` as 0.4.0 spells it: the table's columns keep their positions, and
    `ref`, `alt`, `cpra` and `source_cpra` stand where 0.3's allele, ALID and source columns did."""
    with gzip.open(release / "variants.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        old = [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]
    lines = ["#chromosome\tposition\tvariant_index\tref\talt\tcpra\trsid\tsource_cpra"]
    for fields, cpra, source, number in zip(old, cpras, sources, numbers, strict=True):
        chrom, pos, index, _a1, _a2, _alid, _rsid, _source = fields
        rsid = "." if number is None else f"rs{number}"
        c, p, ref, alt = cpra.split(":")
        assert (c, p) == (chrom, pos), "a row keeps its position"
        lines.append("\t".join([chrom, pos, index, ref, alt, cpra, rsid, source or "."]))
    with gzip.open(release / "variants.tsv.gz", "wt", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")


def _resign(release: Path, rows: Collection[int]) -> None:
    """Negate the stored z and complement the stored EAF of `rows`, for a Dense release whose
    planes are written as they read (module docstring)."""
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    encoding = manifest["encoding"]
    assert encoding["z"]["kind"] == "int16_fixed" and encoding["eaf"]["kind"] == "float32", (
        "only a release with int16_fixed z and float32 eaf can be re-signed as stored"
    )
    group = zarr.open_group(str(release / "data.zarr"), mode="r+")
    index = sorted(rows)
    z, eaf = group["z"], group["eaf"]
    codes = z[:]
    assert int(codes[index].min()) > -32768, "a z code is not the missing marker"
    codes[index] = -codes[index]
    z[:] = codes
    frequencies = eaf[:]
    frequencies[index] = np.float32(1) - frequencies[index]
    eaf[:] = frequencies


def copy_as_0_4(release: Path, into: Path) -> Path:
    """A 0.4.0 copy of the bundle release at `release`, under `into`."""
    return as_0_4(Path(shutil.copytree(release, into / release.name)))


def cpras(release: Path) -> list[str]:
    """Every row's CPRA, read from a 0.4.0 release's CPRA sidecar."""
    from ogquery.cpra_sidecar import CpraSidecar

    sidecar = CpraSidecar.open(release)
    assert sidecar is not None, f"{release} has no CPRA sidecar"
    out = [str(c) for c in sidecar.alids(np.arange(sidecar.n_rows)).tolist()]
    release_maps(sidecar)
    return out


def _sources(release: Path, alids: list[str]) -> list[str | None]:
    """Each row's 0.3.0 `source_alid`, from its sidecar."""
    sidecar = AlidSidecar.open(release)
    sources = SourceAlidSidecar.open(release)
    assert sidecar is not None and sources is not None, f"{release} has no 0.3.0 sidecars"
    values: list[str | None] = sources.values(np.arange(len(alids)), sidecar.alids).tolist()
    release_maps(sidecar)
    release_maps(sources)
    return values


def _restamp_manifest(path: Path, dbsnp: dict[str, Any] | None = None) -> None:
    _restamp(path, "format_version", "0.4.0")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assembly = manifest["reference_assembly"]
    manifest["cpra_normal_form"] = normal_form_entry(assembly)
    manifest["provenance"]["reference_sequence"] = reference_sequence_entry(assembly)
    manifest["provenance"]["admission"] = admission_entry()
    if dbsnp is not None:
        manifest["provenance"]["dbsnp"] = dbsnp
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
