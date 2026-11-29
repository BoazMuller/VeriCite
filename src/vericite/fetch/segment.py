"""Cleaning and sentence segmentation of fetched full texts (Appendix A1-A3; pipeline step 3).

Used by the live tool only. The Citation-Integrity documents are already split into sentences
whose ids are the gold evidence ids, so experiments must not re-segment them; they only pass
through :func:`is_retrievable` (headings and back matter out), see ``fetch/index.py``.

Input is plain text with blank-line-separated paragraphs. Headings are either Markdown
(``## Methods``, as produced from PMC XML/HTML) or a short line that is a known section name,
optionally numbered (``2. Methods``, ``REFERENCES``). The fetch step (build step 7) turns
XML/HTML/PDF into this form.

A1 cleaning:
* drop the reference list, acknowledgements, funding, author contributions, competing
  interests and similar back matter (:data:`BACKMATTER`);
* drop the author/affiliation block (front-matter paragraphs before the abstract or the first
  section that look like names, affiliations, e-mails, dates or copyright lines);
* drop page headers/footers (bare page numbers; short lines repeated on many pages);
* keep figure/table captions as ordinary passages;
* keep inline LaTeX math as its source string (``$\\sigma^2$``), protected from the splitter.

A2: sentences are split with pysbd (handles "et al.", "Fig. 2", "e.g.", "i.e.", decimals).
A3: each sentence is one passage (``pid = "<paragraph>_<sentence>"``, the dataset's format);
:func:`window_text` gives the sentence with +-1 neighbour for the prompt.
"""

from __future__ import annotations

import functools
import re
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from vericite.schemas import Passage, SourceDocument

BACKMATTER = re.compile(
    r"^\W*(?:\d+(?:\.\d+)*\.?\s+)?"  # optional numbering
    r"(references?|referenes|bibliography|literature\s+cited|works\s+cited|cited\s+literature"
    r"|acknowledge?ments?|funding(?:\s+\w+)?|financial\s+support|role\s+of\s+the\s+funding\s+source"
    r"|authors?['’]?\s*contributions?|author\s+information|contributors"
    r"|competing\s+(?:financial\s+)?interests?|conflicts?\s+of\s+interests?"
    r"|declarations?\s+of\s+(?:competing\s+)?interests?|disclosures?|footnotes)\b",
    re.IGNORECASE,
)

_KNOWN_SECTIONS = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(abstract|summary|introduction|background|methods?|materials\s+and\s+methods"
    r"|methodology|results?|results\s+and\s+discussion|discussion|conclusions?|limitations"
    r"|supplementary\s+(?:material|information|data)|appendix|keywords?)\s*:?$",
    re.IGNORECASE,
)
_MD_HEADING = re.compile(r"^(#{1,6})\s*(.*?)\s*#*\s*$")
_FRONT_MATTER_HINT = re.compile(
    r"@|\buniversit|\bdepartment\b|\binstitut|\bhospital\b|\bschool of\b|\bcollege\b"
    r"|\bcorrespond|\breceived\b|\baccepted\b|\bpublished\b|©|\bcopyright\b|\bdoi\b|\bkeywords?\b"
    r"|\blicen[cs]e\b|\borcid\b",
    re.IGNORECASE,
)
_PAGE_NUMBER = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_INLINE_MATH = re.compile(r"(?<!\\)\$(?!\$)(?:\\.|[^$\\\n])+?(?<!\\)\$|\\\((?:.|\n)+?\\\)")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


# --------------------------------------------------------------------------------------------
# Sentence splitting (A2)
# --------------------------------------------------------------------------------------------


@functools.cache
def _segmenter():
    with warnings.catch_warnings():  # pysbd 0.3.4 has invalid escape sequences
        warnings.simplefilter("ignore", SyntaxWarning)
        import pysbd

    return pysbd.Segmenter(language="en", clean=False)


def split_sentences(text: str) -> list[str]:
    """pysbd sentences, whitespace-trimmed, with inline math kept intact."""
    text = text.strip()
    if not text:
        return []
    protected, spans = protect_math(text)
    out = []
    for s in _segmenter().segment(protected):
        s = restore_math(s, spans).strip()
        if s:
            out.append(s)
    return out


def protect_math(text: str) -> tuple[str, list[str]]:
    """Replace inline math with placeholders so the splitter never breaks inside it."""
    spans: list[str] = []

    def sub(m: re.Match) -> str:
        spans.append(m.group(0))
        return f"mathspan{len(spans) - 1}x"

    return _INLINE_MATH.sub(sub, text), spans


def restore_math(text: str, spans: Sequence[str]) -> str:
    return re.sub(r"mathspan(\d+)x", lambda m: spans[int(m.group(1))], text)


# --------------------------------------------------------------------------------------------
# Structure and cleaning (A1)
# --------------------------------------------------------------------------------------------


@dataclass
class Block:
    section: str | None
    text: str
    is_heading: bool = False


@dataclass
class CleanReport:
    paragraphs_in: int = 0
    dropped_backmatter: int = 0
    dropped_front_matter: int = 0
    dropped_page_lines: int = 0
    dropped_sections: list[str] = field(default_factory=list)


def heading_name(line: str) -> str | None:
    """Section name if ``line`` is a heading, else None."""
    line = line.strip()
    if not line or "\n" in line:
        return None
    m = _MD_HEADING.match(line)
    if m:
        return m.group(2) or None
    # A back-matter word starting a long sentence is not a heading.
    if (_KNOWN_SECTIONS.match(line) or BACKMATTER.match(line)) and len(line.split()) <= 6:
        return re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", line).rstrip(":").strip()
    return None


def is_backmatter(section: str | None) -> bool:
    return bool(section) and bool(BACKMATTER.match(section))


def is_retrievable(p: Passage, *, drop_backmatter: bool = True) -> bool:
    """False for heading lines ('#' Markdown) and, by default, back-matter passages (A1)."""
    if p.text.lstrip().startswith("#"):
        return False
    return not (drop_backmatter and is_backmatter(p.section))


def strip_page_artifacts(lines: list[str], min_repeats: int = 3) -> tuple[list[str], int]:
    """Drop bare page numbers and short lines repeated >= min_repeats times (running heads)."""
    counts = Counter(ln.strip() for ln in lines if ln.strip())
    out, dropped = [], 0
    for ln in lines:
        s = ln.strip()
        if s and (
            _PAGE_NUMBER.match(s) or (counts[s] >= min_repeats and len(s) <= 80 and not _is_md(s))
        ):
            dropped += 1
            continue
        out.append(ln)
    return out, dropped


def _is_md(line: str) -> bool:
    return bool(_MD_HEADING.match(line))


def _paragraphs(text: str) -> list[str]:
    text = _HYPHEN_BREAK.sub(r"\1\2", text.replace("\r\n", "\n"))
    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        # A heading line glued to its first paragraph becomes its own block.
        if len(lines) > 1 and heading_name(lines[0]):
            out.append(lines[0])
            lines = lines[1:]
        out.append(" ".join(lines))
    return out


def clean_blocks(text: str) -> tuple[list[Block], CleanReport]:
    """Paragraph blocks with their section, after A1 cleaning."""
    report = CleanReport()
    lines, report.dropped_page_lines = strip_page_artifacts(text.split("\n"))
    paras = _paragraphs("\n".join(lines))
    report.paragraphs_in = len(paras)

    # Front matter = before the first heading (other than a level-1 title) or the abstract.
    first_section = next(
        (i for i, p in enumerate(paras) if heading_name(p) and not p.startswith("# ")), None
    )
    blocks: list[Block] = []
    section: str | None = None
    for i, p in enumerate(paras):
        name = heading_name(p)
        if name is not None:
            section = name
            if is_backmatter(name):
                report.dropped_sections.append(name)
            blocks.append(Block(section, p, is_heading=True))
            continue
        if is_backmatter(section):
            report.dropped_backmatter += 1
            continue
        in_front = first_section is not None and i < first_section and i > 0
        if in_front and len(p) < 400 and _FRONT_MATTER_HINT.search(p):
            report.dropped_front_matter += 1
            continue
        blocks.append(Block(section, p))
    # Back-matter headings themselves are not kept either.
    blocks = [b for b in blocks if not (b.is_heading and is_backmatter(b.section))]
    return blocks, report


def segment_document(
    text: str,
    doc_id: str,
    *,
    title: str | None = None,
    origin: str = "oa_link",
    coverage: str = "full_text",
    oa_url: str | None = None,
    oa_version: str | None = None,
) -> tuple[SourceDocument, CleanReport]:
    """Clean (A1), split into sentences (A2) and wrap as a ``SourceDocument`` (A3).

    Headings are kept as their own '#'-prefixed passages (like the dataset) so section
    structure stays visible; :func:`is_retrievable` filters them out of the index.
    """
    blocks, report = clean_blocks(text)
    passages: list[Passage] = []
    for par_idx, b in enumerate(blocks):
        if b.is_heading:
            heading = b.text if b.text.lstrip().startswith("#") else f"## {b.text}"
            passages.append(Passage(pid=f"{par_idx}_0", text=heading, section=b.section))
            continue
        for s_idx, s in enumerate(split_sentences(b.text)):
            passages.append(Passage(pid=f"{par_idx}_{s_idx}", text=s, section=b.section))
    if title is None:
        title = next((b.text.lstrip("#").strip() for b in blocks if b.text), None)
    doc = SourceDocument(
        doc_id=doc_id,
        title=title,
        passages=passages,
        origin=origin,  # type: ignore[arg-type]
        coverage=coverage,  # type: ignore[arg-type]
        oa_url=oa_url,
        oa_version=oa_version,
    )
    return doc, report


# --------------------------------------------------------------------------------------------
# Neighbour windows (A3)
# --------------------------------------------------------------------------------------------


def window_indices(passages: Sequence[Passage], idx: int, window: int = 1) -> list[int]:
    """Indices of passage ``idx`` and up to ``window`` neighbours on each side.

    Neighbours never cross a section boundary or a heading line.
    """
    sec = passages[idx].section
    out = [idx]
    for step in (-1, 1):
        j = idx
        for _ in range(window):
            j += step
            if not 0 <= j < len(passages):
                break
            p = passages[j]
            if p.section != sec or p.text.lstrip().startswith("#"):
                break
            out.append(j)
    return sorted(out)


def window_text(passages: Sequence[Passage], idx: int, window: int = 1) -> str:
    return " ".join(passages[j].text for j in window_indices(passages, idx, window))
