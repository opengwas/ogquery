"""Which variant identity an LD Store or a Genotype Store holds, and when one joins a release
(opengwasdb ld-store §2, §7, §13; opengwasdb ADR 0108 §9 and ADR 0111; opengwasdb#462).

A store holds one of two identities, and its `format_version` says which:

- **Sorted** (LD Store 0.1.0 and 0.2.0, Genotype Store 0.1.0): keys spell both alleles sorted, an
  indel's too, and r is signed for A1, the allele sorted first. Its form is derived from the
  version, `SORTED_FORM`, and such a store records no `cpra_normal_form`.
- **CPRA** (LD Store 0.3.0, Genotype Store 0.2.0): keys are CPRAs, `chrom:pos:REF:ALT` normalised
  against GRCh38, and r is signed for ALT, as a 0.4.0 Store Release's statistics are. Such a store
  records a `cpra_normal_form` entry, exactly a 0.4.0 release's, and is refused at open without one.

`stored_form` is the one place a store's version is read for its form, and `key_columns` the one
place the form names the variant table's columns. `require_ld_joinable` is the join guard every
lookup of a release's variants in a store calls before it compares a key.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

from ogquery.format import (
    CPRA_ASSEMBLY,
    CPRA_NORMAL_FORM_VALUES,
    CpraNormalForm,
    CpraNormalFormMismatch,
    CpraSequence,
)
from ogquery.genome import SHA256_HEX
from ogquery.ld.format.semantics import InputError

#: The LD Store format that keys variants by CPRA and signs r for ALT (ld-store §13).
LD_CPRA_SINCE: Final = (0, 3, 0)
#: The Genotype Store format that does the same (genotype-store spec; opengwasdb#462).
GENOTYPE_CPRA_SINCE: Final = (0, 2, 0)
#: The provenance key a CPRA store records its form under, as a 0.4.0 manifest does.
CPRA_NORMAL_FORM_KEY: Final = "cpra_normal_form"
#: The form of a store whose keys are sorted: both alleles sorted, r signed for A1, indels as
#: their record spelt them, against no recorded sequence. It equals the form ogquery derives for
#: a Store Release of format 0.2.1 or earlier, so such a release and such a store join directly.
SORTED_FORM: Final = CpraNormalForm("sorted", "a1", "as_spelt", None)
#: The form ogquery derives for a 0.2.2 to 0.3.x Store Release: what a sorted store joins by
#: translating the release's reference-first indels to the sorted spelling (opengwasdb ADR 0106 §6).
_REFERENCE_FIRST_FORM: Final = CpraNormalForm(
    "snv_sorted_indel_reference_first", "a1", "as_spelt", None
)


def _release(version: object) -> tuple[int, ...] | None:
    if not isinstance(version, str):
        return None
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return None


def carries_cpra(version: object, since: tuple[int, ...] = LD_CPRA_SINCE) -> bool:
    """Whether a store of `version` holds CPRA keys and ALT-signed r: `since` or later (the LD
    Store's `LD_CPRA_SINCE` by default; a Genotype Store passes `GENOTYPE_CPRA_SINCE`)."""
    release = _release(version)
    return release is not None and release >= since


def stored_form(
    record: Mapping[str, Any], *, since: tuple[int, ...], location: str
) -> CpraNormalForm:
    """The form of the store whose provenance is `record`, named `location` in a refusal.

    A store of `since` or later must record `cpra_normal_form`, exactly the entry a 0.4.0 Store
    Release records (store-format §2): `alleles` `ref_alt`, `signed_for` `alt`, `indels`
    `left_aligned`, and a `sequence` of the store's `reference_assembly`, GRCh38, and a sequence
    digest. An earlier store must not record one: its form is `SORTED_FORM`. Anything else is an
    `InputError`, raised at open, since a reader that guessed would sign r for the wrong allele.
    """
    entry = record.get(CPRA_NORMAL_FORM_KEY, _ABSENT)
    version = record.get("format_version")
    if not carries_cpra(version, since):
        if entry is not _ABSENT:
            raise InputError(
                f"{location}: a store of format {version!r} records {CPRA_NORMAL_FORM_KEY}, "
                "which only a CPRA store carries (ld-store §7, §13); its keys are sorted"
            )
        return SORTED_FORM
    return _declared(entry, record.get("reference_assembly"), version, location)


_ABSENT: Final = object()


#: The root attribute each store kind records its provenance under, and the version it took
#: CPRA keys from: an LD Store's `ld_store`, a Genotype Store's `genotype_store`.
_KINDS: Final = {"ld_store": LD_CPRA_SINCE, "genotype_store": GENOTYPE_CPRA_SINCE}


def form_of_root(attrs: Mapping[str, Any], location: str) -> CpraNormalForm:
    """The form of the store whose root attributes are `attrs`, whichever kind it is: the one
    call a variant table makes, so the LD Store and the Genotype Store take one rule."""
    for key, since in _KINDS.items():
        record = attrs.get(key)
        if isinstance(record, dict):
            return stored_form(record, since=since, location=location)
    raise InputError(f"{location}: neither an LD Store nor a Genotype Store ({sorted(_KINDS)})")


def _declared(entry: object, assembly: object, version: object, location: str) -> CpraNormalForm:
    where = f"{location}: {CPRA_NORMAL_FORM_KEY} of a store of format {version!r}"
    expected = dict(CPRA_NORMAL_FORM_VALUES)
    if not isinstance(entry, dict) or set(entry) != {*expected, "sequence"}:
        raise InputError(
            f"{where} must be an object of exactly {sorted([*expected, 'sequence'])} "
            f"(ld-store §7); it is {'absent' if entry is _ABSENT else repr(entry)}"
        )
    for key, value in expected.items():
        if entry[key] != value:
            raise InputError(f"{where}: {key} must be {value!r}, not {entry[key]!r}")
    sequence = entry["sequence"]
    if not isinstance(sequence, dict) or set(sequence) != {"assembly", "digest"}:
        raise InputError(f"{where}: sequence must be {{assembly, digest}}, not {sequence!r}")
    if sequence["assembly"] != CPRA_ASSEMBLY or assembly != CPRA_ASSEMBLY:
        raise InputError(
            f"{where}: a CPRA store is on {CPRA_ASSEMBLY}, and this one's sequence is on "
            f"{sequence['assembly']!r} with reference_assembly {assembly!r}"
        )
    digest = sequence["digest"]
    if not isinstance(digest, str) or not SHA256_HEX.fullmatch(digest):
        raise InputError(f"{where}: sequence.digest must be 64 lower-case hex, not {digest!r}")
    return CpraNormalForm(
        entry["alleles"], entry["signed_for"], entry["indels"], CpraSequence(CPRA_ASSEMBLY, digest)
    )


def cpra_entry(digest: str) -> dict[str, Any]:
    """The `cpra_normal_form` entry a CPRA store records, for a Byte Genome of sequence digest
    `digest`: what a builder writes, and the only value `stored_form` accepts."""
    return {
        **CPRA_NORMAL_FORM_VALUES,
        "sequence": {"assembly": CPRA_ASSEMBLY, "digest": digest},
    }


@dataclass(frozen=True)
class KeyColumns:
    """The variant table's identity columns for one form (ld-store §2): the key, its two alleles
    in the key's order, and the frequency of the allele r is signed for."""

    key: str
    first: str
    second: str
    frequency: str


#: A sorted store's: the ALID, A1 and A2, and A1's frequency.
SORTED_COLUMNS: Final = KeyColumns("alid", "a1", "a2", "a1_frequency")
#: A CPRA store's: the CPRA, REF and ALT, and ALT's frequency.
CPRA_COLUMNS: Final = KeyColumns("cpra", "ref", "alt", "alt_frequency")


def key_columns(form: CpraNormalForm) -> KeyColumns:
    """The identity columns of a store of `form`: `CPRA_COLUMNS` when it signs for ALT, else
    `SORTED_COLUMNS`. A form neither store writes is refused (ValueError)."""
    if form == SORTED_FORM:
        return SORTED_COLUMNS
    if (form.alleles, form.signed_for, form.indels) == tuple(CPRA_NORMAL_FORM_VALUES.values()):
        return CPRA_COLUMNS
    raise ValueError(f"no LD store holds keys of the form {form.describe()}")


class _HasForm(Protocol):
    @property
    def cpra_normal_form(self) -> CpraNormalForm: ...
    @property
    def release_id(self) -> str: ...


def require_ld_joinable(release: _HasForm, store: _HasForm) -> None:
    """Raise `CpraNormalFormMismatch` unless `release`'s variants may be looked up in `store`.

    They may when the two forms are equal: a 0.4.0 Store Release in a CPRA store on the same
    sequence, or a release of format 0.2.1 or earlier in a sorted store. They may also when the
    store is sorted and the release is of 0.2.2 to 0.3.x, whose reference-first indels a caller
    translates to the sorted spelling, flipping r for each one it swaps (opengwasdb ADR 0106 §6).
    Every other pair is refused, naming both, with no override: a 0.4.0 release in a sorted store
    would look an SNV whose REF sorts second up under its own key and read r signed for the other
    allele, and a 0.3 release in a CPRA store would read ALT-signed r as signed for A1.
    """
    ours, theirs = release.cpra_normal_form, store.cpra_normal_form
    if ours == theirs or (theirs == SORTED_FORM and ours == _REFERENCE_FIRST_FORM):
        return
    raise CpraNormalFormMismatch(
        f"cannot look up release {release.release_id!r} ({ours.describe()}) in the LD store "
        f"{store.release_id!r} ({theirs.describe()}): their keys or signs differ, so a lookup "
        "would miss variants or read r signed for the other allele. A 0.4.0 release needs a "
        "CPRA LD store (format 0.3.0) built on its sequence, and a 0.3 release a sorted one; "
        "there is no override (ADR 0108 §9)"
    )


__all__ = [
    "CPRA_COLUMNS",
    "CPRA_NORMAL_FORM_KEY",
    "GENOTYPE_CPRA_SINCE",
    "LD_CPRA_SINCE",
    "SORTED_COLUMNS",
    "SORTED_FORM",
    "KeyColumns",
    "carries_cpra",
    "cpra_entry",
    "form_of_root",
    "key_columns",
    "require_ld_joinable",
    "stored_form",
]
