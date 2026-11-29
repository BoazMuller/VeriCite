"""BibTeX parsing (pipeline step 1; bibtexparser v2).

``parse_bib`` turns a ``.bib`` file into ``{key: BibRef}`` with plain-text title (LaTeX markup
and protective braces removed), author list, year and normalised DOI. ``lookup`` matches a cite
key exactly first and case-insensitively second (BibTeX itself is case-insensitive about keys).

``Bibliography.fields`` keeps a few more raw fields per entry (journal, eprint, url, ...) as
plain text: reference resolution uses them (a DOI in ``url``, an arXiv ``eprint``) and the
resolution agent sees them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import bibtexparser
from pylatexenc.latex2text import LatexNodes2Text

from vericite.schemas import BibRef

_L2T = LatexNodes2Text()

# Raw fields kept for reference resolution (step 2), as plain text.
EXTRA_FIELDS = (
    "journal",
    "booktitle",
    "publisher",
    "volume",
    "number",
    "pages",
    "eprint",
    "archiveprefix",
    "primaryclass",
    "url",
    "note",
    "howpublished",
    "institution",
    "school",
    "type",
)


def latex_to_plain(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        text = _L2T.latex_to_text(value)
    except Exception:  # noqa: BLE001 - pylatexenc raises assorted errors on odd input
        text = value
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    return text or None


def split_authors(value: str | None) -> list[str]:
    """Split a BibTeX author field on top-level " and " (not inside braces)."""
    return [a for a, _ in split_authors_raw(value)]


def split_authors_raw(value: str | None) -> list[tuple[str, bool]]:
    """(plain name, is corporate) per author."""
    if not value:
        return []
    parts, depth, start, i = [], 0, 0, 0
    low = value.lower()
    while i < len(value):
        c = value[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0 and low.startswith(" and ", i):
            parts.append(value[start:i])
            i += 5
            start = i
            continue
        i += 1
    parts.append(value[start:])
    out = [(latex_to_plain(p), is_corporate(p)) for p in parts]
    return [(a, c) for a, c in out if a]


def parse_year(value: str | None) -> int | None:
    if not value:
        return None
    m = re.search(r"(?<!\d)(1[5-9]\d\d|20\d\d|21\d\d)(?!\d)", value)
    return int(m.group(1)) if m else None


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    doi = value.strip().strip("{}").strip()
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", doi, flags=re.IGNORECASE)
    doi = doi.replace("\\_", "_").strip()
    return doi.lower() or None


def is_corporate(raw_author: str) -> bool:
    """True for a fully braced author such as ``{World Bank}`` (not to be split into names)."""
    s = raw_author.strip()
    return s.startswith("{") and s.endswith("}") and s.count("{") == 1


def last_name(author: str, corporate: bool = False) -> str:
    """'Black, Fischer' -> 'Black'; 'Fischer Black' -> 'Black'; corporate names stay whole."""
    if corporate:
        return author
    if "," in author:
        return author.split(",", 1)[0].strip()
    parts = author.split()
    return parts[-1] if parts else author


@dataclass
class Bibliography:
    entries: dict[str, BibRef] = field(default_factory=dict)
    entry_types: dict[str, str] = field(default_factory=dict)
    failed_blocks: int = 0
    duplicate_keys: list[str] = field(default_factory=list)
    corporate_authors: set[str] = field(default_factory=set)
    fields: dict[str, dict[str, str]] = field(default_factory=dict)  # key -> EXTRA_FIELDS

    def lookup(self, key: str) -> BibRef | None:
        if key in self.entries:
            return self.entries[key]
        low = key.lower()
        for k, v in self.entries.items():
            if k.lower() == low:
                return v
        return None

    def __len__(self) -> int:
        return len(self.entries)


def _field(entry, name: str) -> str | None:
    f = entry.fields_dict.get(name) or entry.fields_dict.get(name.capitalize())
    if f is None:
        for k, v in entry.fields_dict.items():
            if k.lower() == name:
                f = v
                break
    return None if f is None else str(f.value)


def parse_bib_string(text: str) -> Bibliography:
    library = bibtexparser.parse_string(text)
    bib = Bibliography(failed_blocks=len(library.failed_blocks))
    for entry in library.entries:
        key = entry.key
        if key in bib.entries:
            bib.duplicate_keys.append(key)
            continue
        authors = split_authors_raw(_field(entry, "author") or _field(entry, "editor"))
        bib.corporate_authors |= {a for a, corp in authors if corp}
        bib.entries[key] = BibRef(
            key=key,
            title=latex_to_plain(_field(entry, "title")),
            authors=[a for a, _ in authors],
            year=parse_year(_field(entry, "year") or _field(entry, "date")),
            doi=normalize_doi(_field(entry, "doi")),
        )
        bib.entry_types[key] = entry.entry_type
        extra = {}
        for name in EXTRA_FIELDS:
            raw = _field(entry, name)
            value = raw.strip() if name in ("url", "eprint") and raw else latex_to_plain(raw)
            if value:
                extra[name] = value
        bib.fields[key] = extra
    # Duplicate keys are reported by bibtexparser as failed blocks; record their keys too.
    for block in library.failed_blocks:
        k = getattr(block, "key", None)
        if k and k not in bib.duplicate_keys:
            bib.duplicate_keys.append(k)
    return bib


def parse_bib(path: Path | str) -> Bibliography:
    return parse_bib_string(Path(path).read_text(encoding="utf-8", errors="replace"))
