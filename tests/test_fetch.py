"""Fetch step: HTTP client, full-text converters and the fetch chain (all HTTP mocked)."""

import gzip
import io
import json
import tarfile

import httpx
import pytest
from live_fakes import Router, body_sentences, fixture, http_client, make_pdf

from vericite.fetch.fulltext import (
    body_chars,
    html_to_text,
    jats_to_text,
    latex_to_text,
    main_tex_from_eprint,
    pdf_to_text,
)
from vericite.fetch.http import USER_AGENT, RateLimiter
from vericite.fetch.index import retrievable_passages
from vericite.fetch.sources import (
    FetchSettings,
    SourceFetcher,
    doc_id_for,
    rebuild_inverted_index,
    title_found,
)
from vericite.schemas import Resolution

DOI = "10.2807/1560-7917.es.2020.25.12.2000256"
TITLE = (
    "Estimating the infection and case fatality ratio for coronavirus disease (COVID-19) using "
    "age-adjusted data from the outbreak on the Diamond Princess cruise ship, February 2020"
)
EMAIL = "someone@example.org"


def resolution(**kw) -> Resolution:
    base = {"cite_key": "russell2020", "status": "doi", "doi": DOI, "title": TITLE, "year": 2020}
    return Resolution(**(base | kw))


def fetcher(router: Router, tmp_path, email=None, **kw) -> SourceFetcher:
    http = http_client(router, tmp_path / "http")
    return SourceFetcher(http, email=email, cache_dir=tmp_path / "docs", **kw)


def article_html(title: str, n: int = 60, *, references: bool = True) -> str:
    paras = "".join(f"<p>{s}</p>" for s in body_sentences("hamster", n))
    refs = (
        '<section class="ltx_bibliography"><h2>References</h2><ul><li>Smith J. A paper.</li>'
        "</ul></section>"
        if references
        else ""
    )
    return (
        f"<html><head><title>{title} | Journal</title><script>var x = 1;</script></head><body>"
        f'<nav class="menu"><a>Home</a><p>Menu text</p></nav><h1>{title}</h1>'
        f"<h2>Introduction</h2>{paras}<h2>Results</h2><p>The rate was "
        '<math alttext="\\sigma^{2}"><mi>σ</mi></math> in all groups.</p>'
        f"<figure><figcaption>Figure 1. Lesions in hamster lungs.</figcaption></figure>{refs}"
        "<footer><p>Copyright footer</p></footer></body></html>"
    )


# --------------------------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------------------------


def test_http_generic_user_agent_email_only_as_param_and_cached(tmp_path):
    router = Router().add(r"api\.unpaywall\.org", {"is_oa": False})
    http = http_client(router, tmp_path)
    r1 = http.get("https://api.unpaywall.org/v2/10.1/x", {"email": EMAIL})
    r2 = http.get("https://api.unpaywall.org/v2/10.1/x", {"email": EMAIL})
    assert r1.ok and r2.ok and r2.from_cache and len(router.requests) == 1
    req = router.requests[0]
    assert req.headers["user-agent"] == USER_AGENT
    assert all(EMAIL not in v for v in req.headers.values())
    assert req.url.params["email"] == EMAIL  # Unpaywall requires it
    assert EMAIL not in r1.url  # the shown / cached URL has no private parameter
    cached = "".join(p.read_text(errors="ignore") for p in tmp_path.rglob("*.json"))
    assert EMAIL not in cached and not list(tmp_path.rglob(f"*{EMAIL}*"))


def test_http_retries_429_with_retry_after_and_caches_404(tmp_path):
    seen = []

    def flaky(request):
        seen.append(1)
        if len(seen) == 1:
            return httpx.Response(429, headers={"retry-after": "7"})
        return httpx.Response(200, json={"ok": True})

    sleeps: list[float] = []
    router = Router().add(r"/flaky", flaky).add(r"/missing", httpx.Response(404))
    http = http_client(router, tmp_path, sleeps)
    assert http.get("https://api.example.org/flaky").json() == {"ok": True}
    assert 7.0 in sleeps
    assert http.get("https://api.example.org/missing").status == 404
    assert http.get("https://api.example.org/missing").from_cache  # negative result cached


def test_http_connection_error_returns_status_zero(tmp_path):
    def boom(request):
        raise httpx.ConnectError("down", request=request)

    router = Router().add(r".", boom)
    http = http_client(router, tmp_path)
    r = http.get("https://api.example.org/x")
    assert r.status == 0 and r.error == "ConnectError" and len(router.requests) == 3
    assert not list(tmp_path.rglob("*.json"))  # failures are never cached


def test_rate_limiter_waits_per_host():
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    rl = RateLimiter({"a.org": 1.0}, default=0.5, clock=lambda: now[0], sleep=sleep)
    rl.wait("a.org")
    rl.wait("b.org")
    rl.wait("a.org")
    assert sleeps == [pytest.approx(1.0)]
    rl.wait("b.org")
    assert len(sleeps) == 1  # b.org's interval has already passed


# --------------------------------------------------------------------------------------------
# Converters
# --------------------------------------------------------------------------------------------


def test_jats_real_fixture_keeps_sections_drops_keywords():
    title, text = jats_to_text(fixture("europepmc_PMC7118348.xml"))
    assert title == TITLE
    assert text.startswith(f"# {TITLE}")
    assert "## Abstract" in text and "## Corrected infection fatality ratio" in text
    assert "the cIFR was 6.4%" in text
    assert "Keywords" not in text
    assert "## Main text" in text  # unheaded introduction is not filed under the abstract
    assert body_chars(text) > 3000


def test_jats_refs_captions_formulas():
    xml = """<article><front><article-meta><title-group><article-title>T</article-title>
    </title-group><abstract><sec><title>Background</title><p>Why.</p></sec></abstract>
    </article-meta></front><body><sec><title>Results</title><p>Rate was
    <inline-formula><tex-math>\\sigma^2</tex-math></inline-formula> overall <xref ref-type="bibr">[3]</xref>.
    <fig><label>Figure 2</label><caption><p>Lung lesions.</p></caption></fig></p>
    <table-wrap><label>Table 1</label><caption><p>Rates.</p></caption><table><tr><td>99</td></tr>
    </table></table-wrap><sec><title>Subgroups</title><p>Older people.</p></sec></sec></body>
    <back><ack><p>Thanks.</p></ack><ref-list><ref><mixed-citation>Smith 2019</mixed-citation></ref>
    </ref-list></back></article>"""
    _, text = jats_to_text(xml)
    assert "Background: Why." in text
    assert "$\\sigma^2$" in text and "[3]" in text
    assert "Figure 2. Lung lesions." in text and "Table 1. Rates." in text
    assert "99" not in text and "Thanks" not in text and "Smith 2019" not in text
    assert "## Results: Subgroups" in text


def test_html_drops_navigation_and_bibliography_keeps_math_and_captions():
    title, text = html_to_text(article_html("Hamster model"))
    assert title == "Hamster model"
    assert "## Introduction" in text and "## Results" in text
    assert "$\\sigma^{2}$" in text and "σ" not in text
    assert "Figure 1. Lesions in hamster lungs." in text
    for junk in ("Menu text", "Smith J.", "Copyright footer", "var x"):
        assert junk not in text


def test_pdf_text_extraction_and_headings():
    pdf = make_pdf(
        [
            ["A hamster model", "Abstract", "We infected twelve hamsters."],
            ["Results", "Lungs showed lesions in 10 of 12 animals.", "References", "1. Smith."],
        ]
    )
    text = pdf_to_text(pdf)
    assert "## Results" in text and "10 of 12 animals" in text and "## References" in text
    assert pdf_to_text(b"not a pdf") is None
    # an unrecognised heading after the abstract: the long "abstract" still counts as body
    assert body_chars("## Abstract\n\n" + "x" * 4000) == 1500


def test_latex_source_and_eprint_tarball():
    main = r"""\documentclass{article}\title{Volatility and \emph{jumps}}
    \begin{document}\maketitle\begin{abstract}We study jumps.\end{abstract}
    \section{Model}Let $\sigma^2$ be the variance \cite{bs73}.\input{sec2}
    \begin{table}\caption{Estimates.}\begin{tabular}{c}9\end{tabular}\end{table}
    \bibliography{refs}\end{document}"""
    sec2 = r"\section{Results}The estimate is $0.3$ in all samples."
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in (("paper/main.tex", main), ("paper/sec2.tex", sec2)):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    tex = main_tex_from_eprint(buf.getvalue())
    assert "The estimate is $0.3$" in tex
    title, text = latex_to_text(tex)
    assert title == "Volatility and jumps"
    assert "## Abstract" in text and "## Model" in text and "## Results" in text
    assert "$\\sigma^2$" in text and "bs73" not in text
    assert "Table: Estimates." in text and "\n9\n" not in text
    assert main_tex_from_eprint(gzip.compress(main.encode())).startswith("\\documentclass")


def test_title_found_and_inverted_index():
    assert title_found(
        "Intro. Syrian hamsters as a model for infection", "Syrian hamsters as a small animal model"
    )
    assert not title_found("A paper about volatility", "Syrian hamsters as a small animal model")
    assert rebuild_inverted_index({"b": [1], "a": [0]}) == "a b"


# --------------------------------------------------------------------------------------------
# Fetch chain: ordering and coverage tags
# --------------------------------------------------------------------------------------------

UNPAYWALL_PMC = {
    "is_oa": True,
    "best_oa_location": {
        "url": "https://www.eurosurveillance.org/x.pdf",
        "url_for_pdf": "https://www.eurosurveillance.org/x.pdf",
        "url_for_landing_page": "https://doi.org/x",
        "version": "publishedVersion",
    },
    "oa_locations": [
        {
            "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7118348",
            "url_for_landing_page": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7118348",
            "url_for_pdf": None,
            "version": "publishedVersion",
        }
    ],
}


def test_unpaywall_first_prefers_pmc_xml(tmp_path):
    router = (
        Router()
        .add(r"api\.unpaywall\.org", UNPAYWALL_PMC)
        .add(
            r"europepmc/webservices/rest/PMC7118348/fullTextXML",
            fixture("europepmc_PMC7118348.xml"),
        )
    )
    got = fetcher(router, tmp_path, email=EMAIL).fetch(resolution())
    doc = got.doc
    assert (doc.origin, doc.coverage, doc.oa_version) == (
        "unpaywall",
        "full_text",
        "publishedVersion",
    )
    assert "PMC7118348" in doc.oa_url and doc.doc_id == DOI
    assert router.hosts() == {"api.unpaywall.org", "www.ebi.ac.uk"}  # PMC copy before the PDF
    assert any(p.section and p.section.startswith("Corrected") for p in doc.passages)
    assert not any("Thibaut Jombart" in p.text for p in retrievable_passages(doc))  # A1 cleaning


def test_without_email_unpaywall_is_skipped_and_pmc_is_used(tmp_path):
    router = Router().add(r"fullTextXML", fixture("europepmc_PMC7118348.xml"))
    got = fetcher(router, tmp_path).fetch(resolution(ids={"pmcid": "PMC7118348"}))
    assert (got.doc.origin, got.doc.coverage) == ("pmc", "full_text")
    assert "api.unpaywall.org" not in router.hosts()
    assert got.attempts[0]["outcome"].startswith("skipped")


def test_arxiv_html_when_no_oa_and_no_pmc(tmp_path):
    router = (
        Router()
        .add(r"api\.unpaywall\.org", {"is_oa": False, "best_oa_location": None, "oa_locations": []})
        .add(r"idconv", {"records": [{"doi": DOI}]})
        .add(
            r"arxiv\.org/html/2001\.01234",
            article_html(TITLE),
            headers={"content-type": "text/html"},
        )
    )
    res = resolution(ids={"arxiv": "2001.01234"})
    got = fetcher(router, tmp_path, email=EMAIL).fetch(res)
    assert (got.doc.origin, got.doc.coverage) == ("arxiv", "full_text")
    assert got.doc.oa_url == "https://arxiv.org/abs/2001.01234"
    assert router.count(r"api\.unpaywall\.org") == 1 and router.count(r"idconv") == 1


def test_oa_link_pdf_after_short_landing_page(tmp_path):
    lines = [TITLE[:90], TITLE[90:], "Abstract", "Short abstract.", "1. Introduction"]
    lines += body_sentences("cruise ship", 70)
    pdf = make_pdf([lines[:40], lines[40:]])
    work = {
        "id": "https://openalex.org/W3012883349",
        "best_oa_location": {
            "landing_page_url": "https://journal.example.org/article",
            "pdf_url": "https://journal.example.org/article.pdf",
            "version": "acceptedVersion",
        },
        "open_access": {"oa_url": "https://journal.example.org/article.pdf"},
    }
    landing = (
        f"<html><body><h1>{TITLE}</h1><h2>Abstract</h2><p>Only the abstract.</p></body></html>"
    )
    router = (
        Router()
        .add(r"idconv", {"records": [{"doi": DOI}]})
        .add(r"api\.openalex\.org/works/doi:", work)
        .add(r"api\.semanticscholar\.org", httpx.Response(404))
        .add(
            r"journal\.example\.org/article\.pdf", pdf, headers={"content-type": "application/pdf"}
        )
        .add(r"journal\.example\.org/article$", landing, headers={"content-type": "text/html"})
    )
    got = fetcher(router, tmp_path).fetch(resolution())
    assert (got.doc.origin, got.doc.coverage, got.doc.oa_version) == (
        "oa_link",
        "full_text",
        "acceptedVersion",
    )
    assert got.doc.oa_url.endswith(".pdf")
    assert any(
        "too short" in a.get("outcome", "") for a in got.attempts
    )  # landing page fell through


def test_generic_page_of_a_different_paper_is_rejected(tmp_path):
    router = (
        Router()
        .add(r"idconv", {"records": []})
        .add(r"api\.openalex\.org", {"best_oa_location": {"landing_page_url": "https://x.org/a"}})
        .add(r"api\.semanticscholar\.org", httpx.Response(404))
        .add(
            r"x\.org/a",
            article_html("Volatility of bond markets"),
            headers={"content-type": "text/html"},
        )
    )
    got = fetcher(router, tmp_path).fetch(resolution())
    assert got.doc.coverage == "unverifiable"
    assert any(a.get("outcome") == "title not found in text" for a in got.attempts)


def test_abstract_only_then_unverifiable(tmp_path):
    abstract = " ".join(body_sentences("cruise", 4))
    index: dict[str, list[int]] = {}
    for i, w in enumerate(abstract.split()):
        index.setdefault(w, []).append(i)
    router = (
        Router()
        .add(r"idconv", {"records": []})
        .add(r"api\.openalex\.org", {"abstract_inverted_index": index, "best_oa_location": None})
        .add(r"api\.semanticscholar\.org", httpx.Response(404))
    )
    got = fetcher(router, tmp_path).fetch(resolution())
    doc = got.doc
    assert (doc.coverage, doc.origin, doc.oa_url) == ("abstract_only", "abstract_only", None)
    assert all(p.section == "Abstract" for p in retrievable_passages(doc))
    assert len(retrievable_passages(doc)) == 4

    empty = Router().add(r".", httpx.Response(404))
    got = fetcher(empty, tmp_path / "b").fetch(resolution(doi="10.1/none"))
    assert (got.doc.coverage, got.doc.origin, got.doc.passages) == ("unverifiable", "none", [])


def test_unresolved_reference_is_unverifiable_without_any_request(tmp_path):
    router = Router()
    got = fetcher(router, tmp_path).fetch(Resolution(cite_key="k", status="unresolved"))
    assert got.doc.coverage == "unverifiable" and got.doc.doc_id == "unresolved:k"
    assert router.requests == []


def test_document_cache_by_doi_and_no_cache_after_transient_failure(tmp_path):
    router = Router().add(r"fullTextXML", fixture("europepmc_PMC7118348.xml"))
    f = fetcher(router, tmp_path)
    res = resolution(ids={"pmcid": "PMC7118348"})
    first = f.fetch(res)
    n = len(router.requests)
    again = SourceFetcher(http_client(router, None), cache_dir=tmp_path / "docs").fetch(res)
    assert again.from_cache and len(router.requests) == n
    assert again.doc == first.doc
    cache_file = next((tmp_path / "docs").glob("*.json"))
    assert json.loads(cache_file.read_text())["doc"]["doc_id"] == DOI

    def down(request):
        raise httpx.ConnectError("down", request=request)

    flaky = Router().add(r".", down)
    f2 = SourceFetcher(http_client(flaky, None), cache_dir=tmp_path / "docs2")
    assert f2.fetch(res).doc.coverage == "unverifiable"
    assert not (tmp_path / "docs2").exists()  # retried next time


def test_doc_ids_and_settings():
    assert doc_id_for(resolution(doi="10.1/ABC")) == "10.1/abc"
    assert doc_id_for(resolution(doi=None, ids={"arxiv": "2001.01234"})) == "arxiv:2001.01234"
    assert (
        FetchSettings.from_config({"fetch": {"min_full_text_chars": 10}}).min_full_text_chars == 10
    )
