"""User-supplied PDFs ("bring your own PDF", plan §14): a legally obtained copy of a cited paper
that has no open-access full text replaces the fetch for its bib key.

* :func:`user_pdf_document`: the PDF's text (``fulltext.pdf_to_text``) as a full-text
  :class:`SourceDocument` with origin ``user_pdf`` and a content-hash doc_id
  (``user_pdf:<16 hex of sha256>``), so identical bytes reuse the index cache. ``None`` when the
  PDF has no extractable text (scanned) or is unreadable; the pipeline then falls back to the
  normal fetch.
* :func:`check_match`: a free, deterministic check that the PDF is the cited work: the share of
  the bib title's content words found in the first pages or the PDF metadata title, and
  whether any bib author surname appears there.
* :func:`pdfs_signature`: a short hash of the key -> bytes mapping, part of the run_id so the
  user's approval covers exactly the PDFs that run.

The bytes stay in memory (the app keeps them in the draft only, D20); only the extracted
passages reach the per-document index cache like any fetched text.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass

from vericite.fetch.fulltext import pdf_to_text
from vericite.fetch.segment import segment_document
from vericite.latex.bib import last_name
from vericite.resolve.deterministic import normalize_title
from vericite.schemas import BibRef, SourceDocument

TITLE_SHARE = 0.7  # share of the bib title's content words that must appear
MATCH_PAGES = 2  # pages read for the match check
MIN_TEXT_CHARS = 200  # less extractable text than this counts as "no text" (a scanned PDF)

_STOP = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "into", "is", "of", "on",
    "or", "the", "to", "with", "its", "via", "vs", "do", "does", "how", "what", "when", "why",
}  # fmt: skip


def pdf_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pdf_doc_id(data: bytes) -> str:
    return f"user_pdf:{pdf_hash(data)[:16]}"


def pdfs_signature(pdfs: Mapping[str, bytes] | None) -> str:
    """Hex digest of the (bib key, sha256 of the bytes) pairs; "" for no PDFs. Independent of
    the order the PDFs were added in."""
    return hashes_signature({k: pdf_hash(v) for k, v in (pdfs or {}).items()})


def hashes_signature(hashes: Mapping[str, str]) -> str:
    """:func:`pdfs_signature` from precomputed sha256 hex digests (bib key -> digest)."""
    if not hashes:
        return ""
    h = hashlib.sha256()
    for key in sorted(hashes):
        h.update(key.encode() + b"\0" + hashes[key].encode() + b"\n")
    return h.hexdigest()


def user_pdf_document(data: bytes, title: str | None = None) -> SourceDocument | None:
    """Full-text document from a user's PDF, or ``None`` if it has no extractable text."""
    text = pdf_to_text(data)
    if text is None or len(text.strip()) < MIN_TEXT_CHARS:
        return None
    doc, _ = segment_document(
        text, pdf_doc_id(data), title=title, origin="user_pdf", coverage="full_text"
    )
    return doc if any(not p.text.startswith("#") for p in doc.passages) else None


@dataclass(frozen=True)
class PdfMatch:
    """Whether an uploaded PDF looks like the cited work (``None``: nothing to compare)."""

    has_text: bool
    title_match: bool | None
    author_match: bool | None
    title_share: float = 0.0

    @property
    def ok(self) -> bool:
        return self.has_text and self.title_match is not False and self.author_match is not False

    @property
    def problem(self) -> str | None:
        """Very short text for the UI ("No text in PDF", "Title differs", ...); None if ok."""
        if not self.has_text:
            return "No text in PDF"
        if self.title_match is False and self.author_match is False:
            return "Title and author differ"
        if self.title_match is False:
            return "Title differs"
        if self.author_match is False:
            return "Author differs"
        return None


def _head(data: bytes, pages: int = MATCH_PAGES) -> tuple[str, str, str]:
    """(text of the first pages, metadata title, metadata author); empty strings on failure."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages[:pages])
        meta = reader.metadata or {}
        title = str(meta.get("/Title") or "")
        author = str(meta.get("/Author") or "")
    except Exception:  # noqa: BLE001 - pypdf raises many error types on broken files
        return "", "", ""
    return text, title, author


def _words(text: str) -> set[str]:
    return set(normalize_title(text).split())


def check_match(data: bytes, bib: BibRef | None) -> PdfMatch:
    """Compare the PDF's first pages and metadata with the bib entry (free, deterministic)."""
    text, meta_title, meta_author = _head(data)
    has_text = len(text.strip()) >= 50  # a scanned PDF has (almost) none
    if bib is None:
        return PdfMatch(has_text, None, None)
    found = _words(f"{text} {meta_title} {meta_author}")
    title_match, share = None, 0.0
    tokens = {w for w in normalize_title(bib.title).split() if len(w) > 1 and w not in _STOP}
    if tokens:
        share = len(tokens & found) / len(tokens)
        title_match = share >= TITLE_SHARE
    author_match = None
    surnames = [normalize_title(last_name(a)) for a in bib.authors]
    surnames = [s for s in surnames if s]
    if surnames:
        author_match = any(set(s.split()) <= found for s in surnames)
    return PdfMatch(has_text, title_match, author_match, round(share, 2))
