"""data/scripts/get_abstracts.py with a mocked HTTP transport (no network)."""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from vericite.schemas import Passage, SourceDocument

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "scripts" / "get_abstracts.py"
spec = importlib.util.spec_from_file_location("get_abstracts", SCRIPT)
ga = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ga)

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet><PubmedArticle><MedlineCitation><Article><Abstract>
<AbstractText Label="BACKGROUND">Malaria kills. It is <i>bad</i>.</AbstractText>
<AbstractText Label="RESULTS">Drug X cut deaths by 33%.</AbstractText>
</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
EMPTY_XML = "<PubmedArticleSet><PubmedArticle></PubmedArticle></PubmedArticleSet>"
INVERTED = {"Cells": [0], "grow": [1, 4], "and": [3], "fast.": [2], "slowly.": [5]}


def make_transport(seen: list, *, pubmed_xml=PUBMED_XML, idconv_fails=False):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        url = str(request.url)
        if "idconv" in url:
            if idconv_fails:
                return httpx.Response(503)
            return httpx.Response(200, json={"records": [{"pmcid": "PMC1", "pmid": "111"}]})
        if "efetch" in url:
            return httpx.Response(200, text=pubmed_xml)
        if "openalex" in url:
            return httpx.Response(200, json={"abstract_inverted_index": INVERTED})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


class NoSleep(ga.RateLimiter):
    def __init__(self):
        super().__init__(3.0, clock=lambda: 0.0, sleep=lambda s: None)


def fetcher(seen, **kw):
    client = httpx.Client(transport=make_transport(seen, **kw))
    return ga.Fetcher(client, "someone@example.org", NoSleep())


def test_pubmed_path_joins_labelled_parts_and_sends_contact():
    seen = []
    got = fetcher(seen).fetch("PMC1")
    assert got == {
        "source": "pubmed",
        "pmid": "111",
        "text": "BACKGROUND: Malaria kills. It is bad. RESULTS: Drug X cut deaths by 33%.",
    }
    idconv, efetch = seen
    assert (
        idconv.url.params["ids"] == "PMC1" and idconv.url.params["email"] == "someone@example.org"
    )
    assert idconv.url.params["tool"] == ga.TOOL and "vericite" not in str(idconv.url).lower()
    assert efetch.url.params["id"] == "111" and efetch.url.params["db"] == "pubmed"


def test_openalex_fallback_and_inverted_index():
    assert ga.rebuild_inverted_index(INVERTED) == "Cells grow fast. and grow slowly."
    assert ga.rebuild_inverted_index(None) is None
    seen = []
    got = fetcher(seen, pubmed_xml=EMPTY_XML).fetch("PMC1")
    assert got["source"] == "openalex" and got["text"].startswith("Cells grow")
    assert seen[-1].url.params["mailto"] == "someone@example.org"
    seen = []
    got = fetcher(seen, idconv_fails=True).fetch("PMC1")
    assert got["source"] == "openalex" and got["pmid"] is None


def _docs():
    with_abs = SourceDocument(
        doc_id="001_PMC9",
        origin="dataset",
        coverage="full_text",
        passages=[
            Passage(pid="1000_0", text="# Title"),
            Passage(pid="1001_0", text="Abstract sentence one.", section="Abstract"),
            Passage(pid="1001_1", text="Abstract sentence two.", section="Abstract"),
            Passage(pid="1002_0", text="Body.", section="Results"),
        ],
    )
    without = SourceDocument(
        doc_id="002_PMC1",
        origin="dataset",
        coverage="full_text",
        passages=[Passage(pid="2001_0", text="Body only.", section="Results")],
    )
    return {"001_PMC9": with_abs, "002_PMC1": without}


def test_build_prefers_corpus_abstract_and_fetches_the_rest():
    seen = []
    data = ga.build_abstracts(_docs(), fetcher(seen))
    a = data["abstracts"]
    assert a["001_PMC9"]["source"] == "corpus"
    assert [s["pid"] for s in a["001_PMC9"]["sentences"]] == ["1001_0", "1001_1"]
    assert a["002_PMC1"]["source"] == "pubmed" and a["002_PMC1"]["pmcid"] == "PMC1"
    assert a["002_PMC1"]["sentences"][0]["pid"] == "abs_0"
    assert all("PMC9" not in str(r.url) for r in seen)  # no HTTP for the corpus abstract
    assert data["meta"]["sources"] == {"corpus": 1, "pubmed": 1}


def test_missing_email_stops_without_network(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ga, "contact_email", lambda: None)
    seen = []
    rc = ga.main(["--out", str(tmp_path / "a.json")], transport=make_transport(seen))
    assert rc == 2 and seen == [] and not (tmp_path / "a.json").exists()
    assert "UNPAYWALL_EMAIL" in capsys.readouterr().err


def test_main_writes_json_and_never_prints_the_email(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ga, "contact_email", lambda: "secret-person@example.org")
    import vericite.data.citation_integrity as ci

    monkeypatch.setattr(ci, "load_documents", lambda: _docs())
    out = tmp_path / "abstracts.json"
    seen = []
    assert ga.main(["--out", str(out)], transport=make_transport(seen)) == 0
    data = json.loads(out.read_text())
    assert set(data["abstracts"]) == {"001_PMC9", "002_PMC1"}
    printed = capsys.readouterr()
    assert "secret-person" not in printed.out + printed.err
    assert "secret-person" not in out.read_text()


def test_rate_limiter_spaces_calls():
    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    lim = ga.RateLimiter(3.0, clock=lambda: t[0], sleep=sleep)
    for _ in range(4):
        lim.wait()
    assert len(slept) == 3 and all(s == pytest.approx(1 / 3) for s in slept)
