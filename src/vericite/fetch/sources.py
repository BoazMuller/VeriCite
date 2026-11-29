"""Open-access fetch chain (pipeline step 3; plan §2.2, §2.4; D15, D18; Appendix A1-A3, A15).

For one resolved reference, the first source that yields a usable full text wins:

1. **Unpaywall** by DOI (``email`` parameter from ``UNPAYWALL_EMAIL``, loaded with
   python-dotenv; the step is skipped if it is not set). Its OA locations are tried with PMC and
   arXiv copies first (structured XML/HTML), then the best location, then the others; for each,
   a PMC or arXiv URL goes to steps 2/3's parsers, otherwise the landing page HTML and then the
   PDF. ``origin="unpaywall"``, ``oa_version`` = Unpaywall's ``version`` of that location.
2. **PMC full-text XML** via the PMCID (from resolution, or NCBI idconv by DOI): Europe PMC
   ``fullTextXML``, then NCBI efetch. ``origin="pmc"``.
3. **arXiv**: HTML (``arxiv.org/html/<id>``), then the LaTeX e-print source, then the PDF.
   ``origin="arxiv"``, ``oa_version="submittedVersion"``.
4. **OA link** from OpenAlex (best OA location, ``open_access.oa_url``), Semantic Scholar
   (``openAccessPdf``) and the resolution: HTML or PDF (pypdf). ``origin="oa_link"``.
5. **Abstract** from OpenAlex (``abstract_inverted_index``), Semantic Scholar or PubMed.
   ``coverage="abstract_only"``, ``origin="abstract_only"``.
6. Nothing: ``coverage="unverifiable"``, ``origin="none"``, no passages.

A full text counts only if its body (outside the abstract) has at least
``fetch.min_full_text_chars`` characters, so a landing page that shows just the abstract, or a
paywall page, falls through to the next source. Texts from generic pages (landing HTML, PDFs)
must also contain most of the resolved title's content words (a wrong-paper guard). XML and HTML
are preferred over PDF throughout.

Texts are cleaned and split by ``fetch/segment.py`` (A1-A3) into a :class:`SourceDocument` whose
``doc_id`` is the DOI (else ``arxiv:<id>``, ``openalex:<id>`` or ``s2:<id>``). Documents are
cached per doc_id under ``~/.vericite/cache/docs/`` (A15; open-access texts only, local, never
redistributed); a result with a transient network failure is not cached, so it is retried on the
next run. HTTP goes through :class:`~vericite.fetch.http.HttpClient` (polite rate limits,
timeouts, generic User-Agent, its own response cache).
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from vericite.fetch.fulltext import (
    body_chars,
    html_to_text,
    jats_has_body,
    jats_to_text,
    latex_to_text,
    main_tex_from_eprint,
    pdf_to_text,
)
from vericite.fetch.http import HttpClient, Response
from vericite.fetch.index import slug
from vericite.fetch.segment import segment_document
from vericite.resolve.deterministic import normalize_title
from vericite.resolve.tools import (
    OPENALEX,
    S2,
    S2_FIELDS,
    Scholar,
    arxiv_id,
    normalize_doi,
    pmcid,
)
from vericite.schemas import Resolution, SourceDocument

FETCH_VERSION = "fetch-v1"  # bump to invalidate the document cache after a parser change
DEFAULT_DOC_CACHE = Path("~/.vericite/cache/docs").expanduser()
TOOL = "citation-support-checker"  # generic tool name for NCBI's `tool` parameter
UNPAYWALL = "https://api.unpaywall.org/v2/{doi}"
EUROPEPMC_XML = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
ARXIV_HTML = "https://arxiv.org/html/{id}"
ARXIV_EPRINT = "https://arxiv.org/e-print/{id}"
ARXIV_PDF = "https://arxiv.org/pdf/{id}"
ACCEPT_DOC = "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.5"
_STOP = {
    "with",
    "from",
    "into",
    "that",
    "this",
    "their",
    "between",
    "using",
    "among",
    "after",
    "during",
    "based",
    "study",
    "analysis",
}


@dataclass(frozen=True)
class FetchSettings:
    min_full_text_chars: int = 3000
    title_word_share: float = 0.6
    max_locations: int = 4
    max_links: int = 4
    min_abstract_chars: int = 150

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> FetchSettings:
        f = cfg.get("fetch", {}) or {}
        return cls(
            min_full_text_chars=int(f.get("min_full_text_chars", 3000)),
            title_word_share=float(f.get("title_word_share", 0.6)),
            max_locations=int(f.get("max_locations", 4)),
            max_links=int(f.get("max_links", 4)),
            min_abstract_chars=int(f.get("min_abstract_chars", 150)),
        )


@dataclass
class FetchResult:
    doc: SourceDocument
    attempts: list[dict[str, Any]] = field(default_factory=list)  # step, url, outcome
    from_cache: bool = False


@dataclass
class _Text:
    title: str | None
    text: str
    url: str
    kind: str  # "jats" | "html" | "latex" | "pdf"


@dataclass
class _Ctx:
    res: Resolution
    doi: str | None
    ids: dict[str, str]
    title: str | None
    openalex: dict[str, Any] | None = None
    openalex_done: bool = False
    s2: dict[str, Any] | None = None
    s2_done: bool = False
    idconv_done: bool = False


def load_unpaywall_email() -> str | None:
    """UNPAYWALL_EMAIL from the environment / env file (python-dotenv). Never printed."""
    from dotenv import load_dotenv

    load_dotenv()
    value = os.environ.get("UNPAYWALL_EMAIL", "").strip()
    return value or None


def rebuild_inverted_index(index: Mapping[str, list[int]] | None) -> str | None:
    """OpenAlex ``abstract_inverted_index`` {word: [positions]} -> text."""
    if not index:
        return None
    words: dict[int, str] = {}
    for word, positions in index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words)) or None


def parse_pubmed_abstract(xml_text: str) -> str | None:
    """AbstractText parts of a PubMed efetch record; labelled parts as "LABEL: text"."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    parts = []
    for node in root.iter("AbstractText"):
        text = " ".join("".join(node.itertext()).split())
        if text:
            label = node.get("Label")
            parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts) or None


def title_found(text: str, title: str | None, share: float = 0.6) -> bool:
    """True if at least ``share`` of the title's content words occur in the text's opening."""
    if not title:
        return True
    words = {w for w in normalize_title(title).split() if len(w) > 3 and w not in _STOP}
    if not words:
        return True
    head = set(normalize_title(text[:30000]).split())
    return len(words & head) / len(words) >= share


def doc_id_for(res: Resolution) -> str:
    if res.status == "unresolved":
        return f"unresolved:{res.cite_key}"
    if res.doi:
        return normalize_doi(res.doi) or res.doi.lower()
    for key in ("arxiv", "openalex", "s2", "pmcid"):
        if res.ids.get(key):
            return f"{key}:{res.ids[key]}"
    return f"key:{res.cite_key}"


class SourceFetcher:
    """Runs the fetch chain for resolved references and caches the documents."""

    def __init__(
        self,
        http: HttpClient,
        *,
        email: str | None = None,
        scholar: Scholar | None = None,
        cache_dir: Path | str | None = DEFAULT_DOC_CACHE,
        settings: FetchSettings | None = None,
    ):
        self.http = http
        self.email = email
        self.scholar = scholar or Scholar(http)
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        self.s = settings or FetchSettings()

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], http: HttpClient, *, email: str | None = None, **kw
    ) -> SourceFetcher:
        f = cfg.get("fetch", {}) or {}
        return cls(
            http,
            email=email if email is not None else load_unpaywall_email(),
            cache_dir=kw.pop("cache_dir", f.get("doc_cache", DEFAULT_DOC_CACHE)),
            settings=FetchSettings.from_config(cfg),
            **kw,
        )

    # -- document cache -------------------------------------------------------------------------

    def _path(self, doc_id: str) -> Path | None:
        return self.cache_dir / f"{slug(doc_id)}.json" if self.cache_dir is not None else None

    def cached(self, doc_id: str) -> FetchResult | None:
        path = self._path(doc_id)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            if data.get("version") != FETCH_VERSION:
                return None
            return FetchResult(
                SourceDocument.model_validate(data["doc"]), data.get("attempts", []), True
            )
        except (OSError, ValueError, KeyError):
            return None

    def _store(self, result: FetchResult) -> None:
        path = self._path(result.doc.doc_id)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": FETCH_VERSION,
            "fetched": datetime.now(UTC).isoformat(timespec="seconds"),
            "doc": result.doc.model_dump(),
            "attempts": result.attempts,
        }
        path.write_text(json.dumps(data))

    # -- chain ----------------------------------------------------------------------------------

    def fetch(self, res: Resolution, *, use_cache: bool = True) -> FetchResult:
        doc_id = doc_id_for(res)
        if res.status == "unresolved":
            return FetchResult(self._unverifiable(doc_id, res.title), [], False)
        if use_cache:
            hit = self.cached(doc_id)
            if hit is not None:
                return hit
        ctx = _Ctx(res, normalize_doi(res.doi), dict(res.ids), res.title)
        log: list[dict[str, Any]] = []
        steps: tuple[Callable[[_Ctx, str, list], SourceDocument | None], ...] = (
            self._unpaywall,
            self._pmc,
            self._arxiv,
            self._oa_links,
            self._abstract,
        )
        doc = None
        for step in steps:
            doc = step(ctx, doc_id, log)
            if doc is not None:
                break
        if doc is None:
            doc = self._unverifiable(doc_id, ctx.title)
        result = FetchResult(doc, log, False)
        if not any(a.get("transient") for a in log):
            self._store(result)
        return result

    # -- helpers --------------------------------------------------------------------------------

    @staticmethod
    def _unverifiable(doc_id: str, title: str | None) -> SourceDocument:
        return SourceDocument(
            doc_id=doc_id, title=title, passages=[], origin="none", coverage="unverifiable"
        )

    def _get(
        self, log: list, step: str, url: str, params: Mapping[str, Any] | None = None, **kw
    ) -> Response:
        r = self.http.get(url, params, **kw)
        entry: dict[str, Any] = {"step": step, "url": r.url, "status": r.status}
        if r.status == 0 or r.status == 429 or r.status >= 500:
            entry["transient"] = True
            entry["error"] = r.error
        log.append(entry)
        return r

    def _full_text(
        self, got: _Text | None, ctx: _Ctx, *, generic: bool, log: list, step: str
    ) -> _Text | None:
        if got is None:
            return None
        chars = body_chars(got.text)
        if chars < self.s.min_full_text_chars:
            log.append({"step": step, "url": got.url, "outcome": f"too short ({chars} chars)"})
            return None
        if generic and not title_found(got.text, ctx.title, self.s.title_word_share):
            log.append({"step": step, "url": got.url, "outcome": "title not found in text"})
            return None
        return got

    def _document(
        self,
        got: _Text,
        doc_id: str,
        ctx: _Ctx,
        *,
        origin: str,
        oa_url: str | None,
        oa_version: str | None,
        log: list,
        step: str,
    ) -> SourceDocument:
        doc, _ = segment_document(
            got.text,
            doc_id,
            title=ctx.title or got.title,
            origin=origin,
            coverage="full_text",
            oa_url=oa_url,
            oa_version=oa_version,
        )
        log.append({"step": step, "url": got.url, "outcome": f"full text ({got.kind})"})
        return doc

    def _pmc_text(self, pmc: str, log: list, step: str) -> _Text | None:
        r = self._get(log, step, EUROPEPMC_XML.format(pmcid=pmc), accept="application/xml")
        if r.ok and jats_has_body(r.content):
            title, text = jats_to_text(r.content)
            return _Text(title, text, r.url, "jats")
        r = self._get(
            log,
            step,
            EFETCH,
            {"db": "pmc", "id": pmc.removeprefix("PMC"), "retmode": "xml", "tool": TOOL},
        )
        if r.ok and jats_has_body(r.content):
            title, text = jats_to_text(r.content)
            return _Text(title, text, r.url, "jats")
        return None

    def _arxiv_text(self, axid: str, ctx: _Ctx, log: list, step: str) -> _Text | None:
        r = self._get(log, step, ARXIV_HTML.format(id=axid), accept="text/html")
        if r.ok and "html" in r.content_type:
            title, text = html_to_text(r.text)
            got = self._full_text(
                _Text(title, text, r.url, "html"), ctx, generic=False, log=log, step=step
            )
            if got:
                return got
        r = self._get(log, step, ARXIV_EPRINT.format(id=axid))
        if r.ok:
            tex = main_tex_from_eprint(r.content)
            if tex:
                title, text = latex_to_text(tex)
                got = self._full_text(
                    _Text(title, text, r.url, "latex"), ctx, generic=False, log=log, step=step
                )
                if got:
                    return got
        r = self._get(log, step, ARXIV_PDF.format(id=axid), accept="application/pdf")
        if r.ok and r.content[:5] == b"%PDF-":
            text = pdf_to_text(r.content)
            if text:
                return self._full_text(
                    _Text(None, text, r.url, "pdf"), ctx, generic=False, log=log, step=step
                )
        return None

    def _url_text(self, url: str, ctx: _Ctx, log: list, step: str) -> _Text | None:
        """Full text behind one OA URL (PMC / arXiv URLs use their own parsers)."""
        pmc = re.search(
            r"(?:ncbi\.nlm\.nih\.gov/pmc/articles|europepmc\.org/(?:articles|abstract/PMC)|pmc\.ncbi\.nlm\.nih\.gov/articles)/(PMC\d+)",
            url,
            re.I,
        )
        if pmc:
            got = self._pmc_text(pmc.group(1).upper(), log, step)
            return self._full_text(got, ctx, generic=False, log=log, step=step)
        ax = arxiv_id(url) if "arxiv.org" in url.lower() else None
        if ax:
            return self._arxiv_text(ax, ctx, log, step)
        r = self._get(log, step, url, accept=ACCEPT_DOC)
        if not r.ok:
            return None
        if r.content[:5] == b"%PDF-" or "pdf" in r.content_type:
            text = pdf_to_text(r.content)
            got = _Text(None, text, r.url, "pdf") if text else None
        elif "html" in r.content_type or r.content.lstrip()[:1] == b"<":
            title, text = html_to_text(r.text)
            got = _Text(title, text, r.url, "html")
        else:
            return None
        return self._full_text(got, ctx, generic=True, log=log, step=step)

    def _openalex(self, ctx: _Ctx, log: list) -> dict[str, Any] | None:
        if not ctx.openalex_done:
            ctx.openalex_done = True
            url = None
            if ctx.doi:
                url = f"{OPENALEX}/doi:{quote(ctx.doi, safe='/')}"
            elif ctx.ids.get("openalex"):
                url = f"{OPENALEX}/{ctx.ids['openalex']}"
            if url:
                r = self._get(log, "openalex", url)
                ctx.openalex = r.json() if r.ok else None
        return ctx.openalex

    def _s2(self, ctx: _Ctx, log: list) -> dict[str, Any] | None:
        if not ctx.s2_done:
            ctx.s2_done = True
            pid = (
                f"DOI:{ctx.doi}"
                if ctx.doi
                else ctx.ids.get("s2")
                or (f"ARXIV:{ctx.ids['arxiv']}" if ctx.ids.get("arxiv") else None)
            )
            if pid:
                r = self._get(
                    log,
                    "semantic_scholar",
                    f"{S2}/{quote(pid, safe=':/')}",
                    {"fields": S2_FIELDS + ",abstract"},
                )
                ctx.s2 = r.json() if r.ok else None
        return ctx.s2

    def _pmcid(self, ctx: _Ctx, log: list) -> str | None:
        if ctx.ids.get("pmcid"):
            return ctx.ids["pmcid"]
        if not ctx.doi or ctx.idconv_done:
            return None
        ctx.idconv_done = True
        r = self._get(log, "pmc", IDCONV, {"ids": ctx.doi, "format": "json", "tool": TOOL})
        if not r.ok:
            return None
        try:
            records = r.json().get("records", [])
        except ValueError:
            return None
        for rec in records:
            if rec.get("pmid") and "pmid" not in ctx.ids:
                ctx.ids["pmid"] = str(rec["pmid"])
            if rec.get("pmcid"):
                ctx.ids["pmcid"] = pmcid(rec["pmcid"]) or rec["pmcid"]
                return ctx.ids["pmcid"]
        return None

    # -- steps ----------------------------------------------------------------------------------

    def _unpaywall(self, ctx: _Ctx, doc_id: str, log: list) -> SourceDocument | None:
        if not ctx.doi:
            return None
        if not self.email:
            log.append({"step": "unpaywall", "outcome": "skipped: UNPAYWALL_EMAIL not set"})
            return None
        r = self._get(
            log, "unpaywall", UNPAYWALL.format(doi=quote(ctx.doi, safe="/")), {"email": self.email}
        )
        if not r.ok:
            return None
        try:
            data = r.json()
        except ValueError:
            return None
        locs: list[dict[str, Any]] = []
        for loc in [data.get("best_oa_location"), *(data.get("oa_locations") or [])]:
            if loc and loc not in locs:
                locs.append(loc)

        def rank(loc: dict[str, Any]) -> int:
            urls = " ".join(
                str(loc.get(k) or "") for k in ("url", "url_for_landing_page", "url_for_pdf")
            )
            return 0 if re.search(r"PMC\d+|arxiv\.org", urls, re.I) else 1

        locs.sort(key=rank)  # stable: PMC / arXiv copies first, otherwise Unpaywall's order
        for loc in locs[: self.s.max_locations]:
            urls = [loc.get("url_for_landing_page"), loc.get("url_for_pdf"), loc.get("url")]
            for url in dict.fromkeys(u for u in urls if u):
                got = self._url_text(url, ctx, log, "unpaywall")
                if got:
                    return self._document(
                        got,
                        doc_id,
                        ctx,
                        origin="unpaywall",
                        oa_url=url,
                        oa_version=loc.get("version"),
                        log=log,
                        step="unpaywall",
                    )
        log.append({"step": "unpaywall", "outcome": "no usable OA location" if locs else "not OA"})
        return None

    def _pmc(self, ctx: _Ctx, doc_id: str, log: list) -> SourceDocument | None:
        pmc = self._pmcid(ctx, log)
        if not pmc:
            return None
        got = self._full_text(
            self._pmc_text(pmc, log, "pmc"), ctx, generic=False, log=log, step="pmc"
        )
        if got is None:
            return None
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/"
        return self._document(
            got, doc_id, ctx, origin="pmc", oa_url=url, oa_version=None, log=log, step="pmc"
        )

    def _arxiv(self, ctx: _Ctx, doc_id: str, log: list) -> SourceDocument | None:
        axid = ctx.ids.get("arxiv") or arxiv_id(ctx.doi)
        if not axid:
            return None
        got = self._arxiv_text(axid, ctx, log, "arxiv")
        if got is None:
            return None
        return self._document(
            got,
            doc_id,
            ctx,
            origin="arxiv",
            oa_url=f"https://arxiv.org/abs/{axid}",
            oa_version="submittedVersion",
            log=log,
            step="arxiv",
        )

    def _oa_links(self, ctx: _Ctx, doc_id: str, log: list) -> SourceDocument | None:
        links: list[tuple[str, str | None]] = [(u, None) for u in ctx.res.oa_urls]
        w = self._openalex(ctx, log)
        if w:
            best = w.get("best_oa_location") or {}
            for key in ("landing_page_url", "pdf_url"):
                if best.get(key):
                    links.append((best[key], best.get("version")))
            oa = (w.get("open_access") or {}).get("oa_url")
            if oa:
                links.append((oa, best.get("version")))
        p = self._s2(ctx, log)
        if p and (p.get("openAccessPdf") or {}).get("url"):
            links.append((p["openAccessPdf"]["url"], None))
        seen: dict[str, str | None] = {}
        for url, version in links:
            if url and url not in seen:
                seen[url] = version
        for url, version in list(seen.items())[: self.s.max_links]:
            got = self._url_text(url, ctx, log, "oa_link")
            if got:
                return self._document(
                    got,
                    doc_id,
                    ctx,
                    origin="oa_link",
                    oa_url=url,
                    oa_version=version,
                    log=log,
                    step="oa_link",
                )
        return None

    def _abstract(self, ctx: _Ctx, doc_id: str, log: list) -> SourceDocument | None:
        candidates: list[tuple[str, str | None]] = []
        w = self._openalex(ctx, log)
        if w:
            candidates.append(
                ("openalex", rebuild_inverted_index(w.get("abstract_inverted_index")))
            )
        p = self._s2(ctx, log)
        if p:
            candidates.append(("semantic_scholar", p.get("abstract")))
        for source, text in candidates:
            if text and len(text) >= self.s.min_abstract_chars:
                return self._abstract_doc(text, doc_id, ctx, log, source)
        pmid = ctx.ids.get("pmid")
        if not pmid:
            self._pmcid(ctx, log)  # idconv also yields the PMID
            pmid = ctx.ids.get("pmid")
        if pmid:
            r = self._get(
                log, "pubmed", EFETCH, {"db": "pubmed", "id": pmid, "retmode": "xml", "tool": TOOL}
            )
            text = parse_pubmed_abstract(r.text) if r.ok else None
            if text and len(text) >= self.s.min_abstract_chars:
                return self._abstract_doc(text, doc_id, ctx, log, "pubmed")
        return None

    def _abstract_doc(
        self, text: str, doc_id: str, ctx: _Ctx, log: list, source: str
    ) -> SourceDocument:
        title = ctx.title
        body = (f"# {title}\n\n" if title else "") + f"## Abstract\n\n{' '.join(text.split())}"
        doc, _ = segment_document(
            body, doc_id, title=title, origin="abstract_only", coverage="abstract_only"
        )
        log.append({"step": "abstract", "outcome": f"abstract ({source})"})
        return doc
