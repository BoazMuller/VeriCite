"""Reference resolution in code (pipeline step 2a; plan §2.2; D11, D15).

For one bib entry:

1. **DOI present** (the ``doi`` field, a ``doi.org`` URL in ``url``, or an arXiv ``eprint``,
   which has the DOI ``10.48550/arXiv.<id>``): look the DOI up on OpenAlex, then Crossref.
   Status ``doi``. Guardrail against a mistyped DOI (plan §8 "wrong resolution"): when the bib
   entry has a title and the DOI's title matches it with a fuzzy score below
   ``doi_title_floor`` (60), the DOI is not trusted and step 2 runs instead.
2. **No (usable) DOI**: search the title on OpenAlex, then Semantic Scholar (top 5 each).
   Accept the best candidate with fuzzy title score >= ``title_threshold`` (90) and the same
   year as the bib entry. Status ``search_match``. An entry without a year is accepted only if
   the first author's surname also matches. Ties go to the candidate whose first author
   matches, then to a journal/conference article over other types (peer reviews, errata), then
   to one with a DOI.
3. Otherwise ``unresolved``: the entry goes to the Haiku agent (step 2b, ``resolve/agent.py``).

Title score = rapidfuzz ``token_sort_ratio`` (0-100) on normalised titles: accents folded,
HTML/MathML tags dropped, lower case, punctuation removed, whitespace collapsed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from rapidfuzz import fuzz

from vericite.latex.bib import last_name
from vericite.resolve.tools import Candidate, Scholar, arxiv_id, normalize_doi
from vericite.schemas import BibRef, Resolution

ARTICLE_TYPES = {
    "article",
    "journal-article",
    "proceedings-article",
    "preprint",
    "JournalArticle",
    "Conference",
    "Review",
    "review",
    "book-chapter",
    "posted-content",
}


@dataclass(frozen=True)
class ResolveSettings:
    title_threshold: float = 90.0  # plan §2.2 step 2a
    doi_title_floor: float = 60.0  # below this the bib DOI is treated as wrong
    n_candidates: int = 5

    @classmethod
    def from_config(cls, cfg: Mapping) -> ResolveSettings:
        r = cfg.get("resolution", {}) or {}
        return cls(
            title_threshold=float(r.get("title_threshold", 90)),
            doi_title_floor=float(r.get("doi_title_floor", 60)),
            n_candidates=int(r.get("n_candidates", 5)),
        )


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    t = re.sub(r"<[^>]+>", " ", title)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[^0-9a-z]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def title_score(a: str | None, b: str | None) -> float:
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return float(fuzz.token_sort_ratio(na, nb))


def surname(author: str | None) -> str:
    return normalize_title(last_name(author)) if author else ""


def first_author_matches(bib: BibRef, cand: Candidate) -> bool:
    if not bib.authors or not cand.authors:
        return False
    want = surname(bib.authors[0])
    have = normalize_title(cand.authors[0]).split()
    return bool(want) and bool(have) and (want == have[-1] or want in have)


def bib_doi(bib: BibRef, fields: Mapping[str, str] | None = None) -> str | None:
    """The entry's DOI: ``doi`` field, a doi.org URL, or an arXiv eprint's 10.48550 DOI."""
    if bib.doi:
        return normalize_doi(bib.doi)
    fields = fields or {}
    url = fields.get("url", "")
    m = re.search(r"doi\.org/(10\.\S+)", url, re.IGNORECASE)
    if m:
        return normalize_doi(m.group(1))
    ax = bib_arxiv(fields)
    return f"10.48550/arxiv.{ax}".lower() if ax else None


def bib_arxiv(fields: Mapping[str, str] | None) -> str | None:
    fields = fields or {}
    eprint = fields.get("eprint")
    prefix = (fields.get("archiveprefix") or "").lower()
    if eprint and (prefix in ("", "arxiv")) and arxiv_id(eprint):
        return arxiv_id(eprint)
    for key in ("url", "note", "howpublished", "journal"):
        ax = arxiv_id(fields.get(key))
        if ax:
            return ax
    return None


def _resolution(bib: BibRef, status: str, cand: Candidate | None, reason: str) -> Resolution:
    if cand is None:
        return Resolution(cite_key=bib.key, status="unresolved", reason=reason)  # type: ignore[arg-type]
    return Resolution(
        cite_key=bib.key,
        status=status,  # type: ignore[arg-type]
        doi=cand.doi,
        title=cand.title,
        year=cand.year,
        oa_urls=list(cand.oa_urls),
        ids=dict(cand.ids),
        reason=reason,
    )


def acceptable(bib: BibRef, cand: Candidate, threshold: float) -> tuple[bool, float]:
    """(title >= threshold and year rule holds, title score)."""
    score = title_score(bib.title, cand.title)
    if score < threshold:
        return False, score
    if bib.year is not None:
        return cand.year == bib.year, score
    return first_author_matches(bib, cand), score


def best_candidate(
    bib: BibRef, cands: list[Candidate], threshold: float
) -> tuple[Candidate | None, float]:
    ok = []
    best_score = 0.0
    for c in cands:
        accepted, score = acceptable(bib, c, threshold)
        best_score = max(best_score, score)
        if accepted:
            ok.append(
                (first_author_matches(bib, c), c.type in ARTICLE_TYPES, c.doi is not None, score, c)
            )
    if not ok:
        return None, best_score
    ok.sort(key=lambda t: t[:4], reverse=True)
    return ok[0][4], ok[0][3]


def resolve_deterministic(
    bib: BibRef,
    scholar: Scholar,
    fields: Mapping[str, str] | None = None,
    settings: ResolveSettings | None = None,
) -> Resolution:
    s = settings or ResolveSettings()
    notes: list[str] = []
    doi = bib_doi(bib, fields)
    if doi:
        cand = scholar.openalex_work(doi) or scholar.crossref_work(doi)
        if cand is None:
            notes.append(f"DOI {doi} not found on OpenAlex or Crossref")
        else:
            score = title_score(bib.title, cand.title) if bib.title else None
            if score is None or score >= s.doi_title_floor:
                if not cand.doi:
                    cand.doi = doi
                if "arxiv" not in cand.ids and bib_arxiv(fields):
                    cand.ids["arxiv"] = bib_arxiv(fields) or ""
                got = f"; title match {score:.0f}" if score is not None else ""
                return _resolution(bib, "doi", cand, f"DOI found on {cand.source}{got}")
            notes.append(f"DOI {doi} title mismatch (score {score:.0f}); not trusted")
    if bib.title:
        for search in (scholar.openalex_search, scholar.s2_search):
            cands = search(bib.title, s.n_candidates)
            cand, score = best_candidate(bib, cands, s.title_threshold)
            source = "OpenAlex" if search == scholar.openalex_search else "Semantic Scholar"
            if cand is not None:
                if "arxiv" not in cand.ids and bib_arxiv(fields):
                    cand.ids["arxiv"] = bib_arxiv(fields) or ""
                year = f", year {cand.year}" if cand.year else ""
                return _resolution(
                    bib, "search_match", cand, f"{source} title search: title {score:.0f}{year}"
                )
            notes.append(
                f"{source}: {len(cands)} candidates, best title {score:.0f}"
                + (" (year mismatch or below threshold)" if cands else "")
            )
    else:
        notes.append("no title to search")
    return _resolution(bib, "unresolved", None, "; ".join(notes))
