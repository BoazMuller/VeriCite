"""Scholarly search tools (pipeline step 2; plan §2.2 steps 2a/2b, §2.5; D15).

Thin clients for Crossref, OpenAlex and Semantic Scholar on top of :class:`HttpClient` (polite
rate limits, disk cache, no personal data sent). Every work is normalised to a
:class:`Candidate`. Two users:

* ``resolve/deterministic.py`` calls :class:`Scholar` directly (DOI lookup, title search);
* the resolution agent (``resolve/agent.py``) gets the three searches as client-side tools
  through :class:`ToolBox`, which numbers every candidate it shows (``c1``, ``c2``, ...) so the
  agent's answer can be checked against what the tools actually returned.

No API key is used. OpenAlex and Crossref are queried without a ``mailto`` (common pool);
Semantic Scholar's unauthenticated pool is rate limited to about one request per second.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from vericite.fetch.http import HttpClient

OPENALEX = "https://api.openalex.org/works"
CROSSREF = "https://api.crossref.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper"
OPENALEX_SELECT = (
    "id,doi,title,display_name,publication_year,authorships,primary_location,type,ids,"
    "open_access,best_oa_location,locations"
)
CROSSREF_SELECT = "DOI,title,author,issued,container-title,type"
S2_FIELDS = "title,year,authors,externalIds,venue,openAccessPdf,publicationTypes"
MAX_RESULT_CHARS = 4000  # cap on one tool result shown to the agent
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([^\s?#/]+(?:/\d+)?)", re.IGNORECASE)
_PMC_ID = re.compile(r"PMC\d+", re.IGNORECASE)


@dataclass
class Candidate:
    source: str  # "openalex" | "crossref" | "semantic_scholar"
    title: str | None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    venue: str | None = None
    type: str | None = None
    ids: dict[str, str] = field(default_factory=dict)  # openalex, pmcid, pmid, arxiv, s2
    oa_urls: list[str] = field(default_factory=list)


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.I)
    doi = doi.strip().strip(".").lower()
    return doi if doi.startswith("10.") else None


def arxiv_id(text: str | None) -> str | None:
    """arXiv id from a URL, an ``arXiv:`` string or a 10.48550 DOI (version suffix dropped)."""
    if not text:
        return None
    m = _ARXIV_URL.search(text) or re.search(
        r"(?:arxiv[:.]\s*|10\.48550/arxiv\.)([a-z\-.]*/?\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})",
        text,
        re.IGNORECASE,
    )
    if not m:
        bare = re.fullmatch(r"\s*(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?\s*", text)
        return bare.group(1) if bare else None
    found = m.group(1).removesuffix(".pdf")
    return re.sub(r"v\d+$", "", found)


def pmcid(value: str | None) -> str | None:
    """'PMC1234' from 'PMC1234', '1234' or a PMC URL."""
    if not value:
        return None
    m = _PMC_ID.search(value)
    if m:
        return m.group(0).upper()
    digits = re.search(r"(\d+)/?$", value.strip())
    return f"PMC{digits.group(1)}" if digits else None


def _short_id(url: str | None) -> str | None:
    return url.rstrip("/").rsplit("/", 1)[-1] if url else None


# --------------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------------


def from_openalex(w: Mapping[str, Any]) -> Candidate:
    ids_in = w.get("ids") or {}
    ids: dict[str, str] = {}
    if w.get("id"):
        ids["openalex"] = _short_id(w["id"]) or ""
    if ids_in.get("pmid"):
        ids["pmid"] = _short_id(ids_in["pmid"]) or ""
    if ids_in.get("pmcid"):
        p = pmcid(ids_in["pmcid"])
        if p:
            ids["pmcid"] = p
    oa_urls: list[str] = []
    for loc in [w.get("best_oa_location") or {}, *(w.get("locations") or [])]:
        for key in ("landing_page_url", "pdf_url"):
            url = loc.get(key)
            if url:
                ax = arxiv_id(url)
                if ax and "arxiv" not in ids:
                    ids["arxiv"] = ax
                if loc.get("is_oa") and url not in oa_urls:
                    oa_urls.append(url)
    oa = (w.get("open_access") or {}).get("oa_url")
    if oa and oa not in oa_urls:
        oa_urls.insert(0, oa)
    src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
    return Candidate(
        source="openalex",
        title=w.get("title") or w.get("display_name"),
        authors=[
            (a.get("author") or {}).get("display_name", "")
            for a in (w.get("authorships") or [])
            if (a.get("author") or {}).get("display_name")
        ],
        year=w.get("publication_year"),
        doi=normalize_doi(w.get("doi")),
        venue=src,
        type=w.get("type"),
        ids={k: v for k, v in ids.items() if v},
        oa_urls=oa_urls,
    )


def from_crossref(m: Mapping[str, Any]) -> Candidate:
    year = None
    for key in ("issued", "published", "published-print", "published-online"):
        parts = (m.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            year = int(parts[0][0])
            break
    authors = []
    for a in m.get("author") or []:
        name = " ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name")
        if name:
            authors.append(name)
    title = (m.get("title") or [None])[0]
    venue = (m.get("container-title") or [None])[0]
    doi = normalize_doi(m.get("DOI"))
    ids = {"arxiv": arxiv_id(doi)} if doi and doi.startswith("10.48550/") else {}
    return Candidate(
        source="crossref",
        title=re.sub(r"<[^>]+>", "", title) if title else None,
        authors=authors,
        year=year,
        doi=doi,
        venue=venue,
        type=m.get("type"),
        ids={k: v for k, v in ids.items() if v},
    )


def from_s2(p: Mapping[str, Any]) -> Candidate:
    ext = p.get("externalIds") or {}
    ids: dict[str, str] = {}
    if p.get("paperId"):
        ids["s2"] = p["paperId"]
    if ext.get("ArXiv"):
        ids["arxiv"] = str(ext["ArXiv"])
    if ext.get("PubMed"):
        ids["pmid"] = str(ext["PubMed"])
    if ext.get("PubMedCentral"):
        ids["pmcid"] = pmcid(str(ext["PubMedCentral"])) or ""
    pdf = (p.get("openAccessPdf") or {}).get("url")
    types = p.get("publicationTypes") or []
    return Candidate(
        source="semantic_scholar",
        title=p.get("title"),
        authors=[a.get("name", "") for a in (p.get("authors") or []) if a.get("name")],
        year=p.get("year"),
        doi=normalize_doi(ext.get("DOI")),
        venue=p.get("venue") or None,
        type=types[0] if types else None,
        ids={k: v for k, v in ids.items() if v},
        oa_urls=[pdf] if pdf else [],
    )


# --------------------------------------------------------------------------------------------
# API clients
# --------------------------------------------------------------------------------------------


class Scholar:
    """Crossref / OpenAlex / Semantic Scholar lookups through one :class:`HttpClient`."""

    def __init__(self, http: HttpClient, n: int = 5):
        self.http = http
        self.n = n

    def openalex_raw(self, doi: str) -> dict[str, Any] | None:
        """The OpenAlex work for a DOI (all fields, incl. the abstract index), or None."""
        r = self.http.get(f"{OPENALEX}/doi:{quote(doi, safe='/')}")
        return r.json() if r.ok else None

    def openalex_work(self, doi: str) -> Candidate | None:
        w = self.openalex_raw(doi)
        return from_openalex(w) if w else None

    def crossref_work(self, doi: str) -> Candidate | None:
        r = self.http.get(f"{CROSSREF}/{quote(doi, safe='/')}")
        if not r.ok:
            return None
        return from_crossref(r.json().get("message") or {})

    def openalex_search(self, query: str, n: int | None = None) -> list[Candidate]:
        r = self.http.get(
            OPENALEX, {"search": query, "per-page": n or self.n, "select": OPENALEX_SELECT}
        )
        if not r.ok:
            return []
        return [from_openalex(w) for w in (r.json().get("results") or [])[: n or self.n]]

    def crossref_search(self, query: str, n: int | None = None) -> list[Candidate]:
        r = self.http.get(
            CROSSREF,
            {"query.bibliographic": query, "rows": n or self.n, "select": CROSSREF_SELECT},
        )
        if not r.ok:
            return []
        items = (r.json().get("message") or {}).get("items") or []
        return [from_crossref(m) for m in items[: n or self.n]]

    def s2_search(self, query: str, n: int | None = None) -> list[Candidate]:
        r = self.http.get(
            f"{S2}/search", {"query": query, "limit": n or self.n, "fields": S2_FIELDS}
        )
        if not r.ok:
            return []
        return [from_s2(p) for p in (r.json().get("data") or [])[: n or self.n]]

    def s2_raw(self, paper_id: str) -> dict[str, Any] | None:
        """A Semantic Scholar paper ('DOI:10...', 'ARXIV:...' or a paperId) with its abstract."""
        r = self.http.get(f"{S2}/{quote(paper_id, safe=':/')}", {"fields": S2_FIELDS + ",abstract"})
        return r.json() if r.ok else None


# --------------------------------------------------------------------------------------------
# Agent tools
# --------------------------------------------------------------------------------------------

TOOL_SOURCES = {
    "crossref_search": "crossref",
    "openalex_search": "openalex",
    "semantic_scholar_search": "semantic_scholar",
}


def format_candidate(cid: str, c: Candidate) -> str:
    authors = "; ".join(c.authors[:4]) + (
        f" (+{len(c.authors) - 4} more)" if len(c.authors) > 4 else ""
    )
    title = (c.title or "(no title)")[:300]
    parts = [
        f"{cid}",
        f"title: {title}",
        f"authors: {authors or '(none listed)'}",
        f"year: {c.year if c.year is not None else 'unknown'}",
        f"venue: {(c.venue or 'unknown')[:120]}",
        f"doi: {c.doi or 'none'}",
        f"type: {c.type or 'unknown'}",
    ]
    if c.ids.get("arxiv"):
        parts.append(f"arxiv: {c.ids['arxiv']}")
    return " | ".join(parts)


class ToolBox:
    """Executes the agent's tool calls and remembers every candidate it showed (by id)."""

    def __init__(self, scholar: Scholar, n: int = 5):
        self.scholar = scholar
        self.n = n
        self.candidates: dict[str, Candidate] = {}
        self.calls: list[dict[str, Any]] = []  # (tool, query, candidate ids) per executed call

    def _search(self, tool: str, query: str) -> list[Candidate]:
        if tool == "crossref_search":
            return self.scholar.crossref_search(query, self.n)
        if tool == "openalex_search":
            return self.scholar.openalex_search(query, self.n)
        return self.scholar.s2_search(query, self.n)

    def execute(self, name: str, tool_input: Mapping[str, Any]) -> tuple[str, bool]:
        """(result text, is_error) for one tool call."""
        if name not in TOOL_SOURCES:
            return f"Unknown tool {name!r}.", True
        query = str(tool_input.get("query") or "").strip()
        if not query:
            return "The query is empty; give a non-empty query.", True
        found = self._search(name, query[:500])
        ids = []
        lines = []
        for c in found:
            cid = f"c{len(self.candidates) + 1}"
            self.candidates[cid] = c
            ids.append(cid)
            lines.append(format_candidate(cid, c))
        self.calls.append({"tool": name, "query": query, "candidates": ids})
        if not lines:
            return f"{TOOL_SOURCES[name]}: no results for this query.", False
        text = f"{TOOL_SOURCES[name]}: {len(lines)} candidates\n" + "\n".join(lines)
        return text[:MAX_RESULT_CHARS], False
