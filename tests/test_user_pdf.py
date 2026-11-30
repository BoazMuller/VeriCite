"""Bring your own PDF (plan §14): a user's PDF replaces the fetch for its bib key (also for an
unmatched key, which then skips the agent), a scanned PDF falls back, the run_id follows the
PDFs, the match check, and the draft keeps the PDFs and "Missing" marks. All HTTP, models and
the Anthropic client are fakes (test_live_graph.make_env); no network, no API."""

import io

import pytest
from live_fakes import body_sentences, make_pdf
from pypdf import PdfReader, PdfWriter
from test_live_graph import BIB, RUN, TEX, make_env

from vericite import graph
from vericite.app_service import (
    AppService,
    UserPdf,
    draft_from_files,
    dry_run_view,
    missing_sources,
    new_draft,
)
from vericite.fetch.user_pdf import (
    check_match,
    pdf_doc_id,
    pdfs_signature,
    user_pdf_document,
)
from vericite.schemas import BibRef
from vericite.store.history import HistoryStore
from vericite.verify.budget import SpendNotApproved


def paper_pdf(title: str, author: str, topic: str = "volatility", n: int = 40) -> bytes:
    """A text PDF: title and author on page 1, body sentences on pages 1-2."""
    body = body_sentences(topic, n)
    return make_pdf([[title, author, "## Introduction", *body[: n // 2]], body[n // 2 :]])


def scanned_pdf() -> bytes:
    """A PDF without any text layer (like a scan)."""
    w = PdfWriter()
    w.add_blank_page(612, 792)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def with_metadata(data: bytes, **meta: str) -> bytes:
    w = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    w.add_metadata({f"/{k.capitalize()}": v for k, v in meta.items()})
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


GAMMA_PDF = paper_pdf("Jumps in volatility", "Robert C. Merton")
BETA_PDF = paper_pdf("A hamster model of reinfection", "Kim Lee", topic="hamster")


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def run(env, **kw):
    return graph.run_pipeline(
        env["tmp"] / "draft.tex",
        env["tmp"] / "refs.bib",
        kw.pop("run_id", RUN),
        cfg=env["cfg"],
        deps=env["deps"],
        **kw,
    )


# --------------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------------


def test_user_pdfs_replace_the_fetch_also_for_an_unmatched_key(env):
    live = run(env, user_pdfs={"gamma": GAMMA_PDF, "beta": BETA_PDF})
    by_key = {i.cite_key: i for i in live.instances}
    assert live.user_pdf_status == {"gamma": "used", "beta": "used"}
    # gamma needed the agent; the PDF stands in, so it is not pending and needs no agent
    assert live.routes["gamma"] == "unresolved"
    assert live.routes["beta"] == "search" and live.fetched_coverage["beta"] == "abstract_only"
    for key, data in (("gamma", GAMMA_PDF), ("beta", BETA_PDF)):
        doc_id = live.doc_for_key[key]
        assert doc_id == pdf_doc_id(data)
        doc = live.documents[doc_id]
        assert doc.origin == "user_pdf" and doc.coverage == "full_text"
        assert live.coverage_of(by_key[key]) == "full_text"
        assert isinstance(live.searchers[doc_id], graph.ScopedSearcher)
        assert live.fetch_log[doc_id][0]["step"] == "user_pdf"
        assert live.evidence[by_key[key].iid]  # retrieval ran on the PDF text
    s = live.summary()
    assert s["coverage"] == {"full_text": 3, "abstract_only": 0, "unverifiable": 1, "pending": 0}
    assert s["routes"]["needs_agent"] == 0 and s["user_pdfs"] == {"used": 2}
    assert s["origins"] == {"pmc": 1, "user_pdf": 2}
    assert live.estimate["stages"]["resolution agent"]["calls_worst"] == 0
    assert "your PDFs: used 2" in graph.dry_run_text(live)
    assert env["fake"].calls == []
    view = dry_run_view(live)
    assert view["user_pdf_citations"] == 2
    assert {w["cite key"]: w["coverage"] for w in view["works"]}["gamma"] == (
        "Full text (your PDF)"
    )


def test_scanned_pdf_falls_back_to_the_normal_fetch(env):
    live = run(env, user_pdfs={"beta": scanned_pdf(), "gamma": scanned_pdf(), "nobib": GAMMA_PDF})
    assert live.user_pdf_status == {"beta": "no_text", "gamma": "no_text", "nobib": "not_cited"}
    assert live.user_docs == {}
    assert live.routes["gamma"] == "needs_agent"  # still waits for the agent
    by_key = {i.cite_key: i for i in live.instances}
    assert live.coverage_of(by_key["beta"]) == "abstract_only"
    assert live.coverage_of(by_key["gamma"]) == "pending"


def test_execute_verifies_the_unmatched_key_from_the_pdf_without_the_agent(env):
    run_id = RUN + graph.pdf_suffix({"gamma": GAMMA_PDF})
    with pytest.raises(SpendNotApproved):  # the old approval does not cover the PDF run
        env["guard"].grant(RUN, 1.0)
        run(env, run_id=run_id, execute=True, user_pdfs={"gamma": GAMMA_PDF})
    env["guard"].grant(run_id, 1.0)
    live = run(env, run_id=run_id, execute=True, user_pdfs={"gamma": GAMMA_PDF})
    by_key = {i.cite_key: i.iid for i in live.instances}
    v = live.verdicts[by_key["gamma"]]
    assert v.coverage == "full_text" and len(v.samples) == 10 and v.evidence
    assert live.agent == {}  # no resolution agent call
    assert len(env["fake"].calls) == 30  # 10 verifier samples x 3 citations with evidence
    rows = {r["cite_key"]: r for r in graph.result_rows(live)}
    assert rows["gamma"]["document"]["origin"] == "user_pdf"


def test_user_pdf_document_and_doc_id():
    doc = user_pdf_document(GAMMA_PDF, title="Jumps in volatility")
    assert doc is not None and doc.doc_id == pdf_doc_id(GAMMA_PDF)
    assert doc.doc_id == pdf_doc_id(bytes(GAMMA_PDF))  # content hash: stable
    assert doc.title == "Jumps in volatility" and len(doc.passages) > 20
    assert user_pdf_document(scanned_pdf()) is None
    assert user_pdf_document(b"not a pdf") is None


def test_cli_pdf_flag_adds_the_pdf_suffix(env, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(graph.LiveDeps, "from_config", classmethod(lambda cls, cfg: env["deps"]))
    monkeypatch.setattr(graph, "load_config", lambda: env["cfg"])
    pdf = tmp_path / "gamma.pdf"
    pdf.write_bytes(GAMMA_PDF)
    args = [str(env["tmp"] / "draft.tex"), str(env["tmp"] / "refs.bib"), "--quiet"]
    assert graph.main([*args, "--pdf", f"gamma={pdf}"]) == 0
    out = capsys.readouterr().out
    suffix = graph.pdf_suffix({"gamma": GAMMA_PDF})
    assert f"== live-draft-haiku{suffix} (dry run" in out and "your PDFs: used 1" in out
    with pytest.raises(SystemExit):
        graph.main([*args, "--pdf", "gamma"])  # no path


# --------------------------------------------------------------------------------------------
# run_id and signatures
# --------------------------------------------------------------------------------------------


def test_run_id_changes_with_pdfs_and_is_stable_for_identical_bytes(env, tmp_path):
    svc = AppService(
        env["cfg"],
        store=HistoryStore(tmp_path / "h.db"),
        guard=env["guard"],
        deps_factory=lambda: env["deps"],
    )
    draft = draft_from_files("Draft.tex", TEX.encode(), "refs.bib", BIB.encode(), root=tmp_path)
    plain = svc.run_id(draft, "haiku")
    with_pdf = svc.run_id(draft, "haiku", pdfs={"gamma": GAMMA_PDF})
    assert with_pdf.startswith(plain + "-pdf") and len(with_pdf) == len(plain) + 10
    assert svc.run_id(draft, "haiku", pdfs={"gamma": bytes(GAMMA_PDF)}) == with_pdf
    assert svc.run_id(draft, "haiku", pdfs={}) == plain
    assert svc.run_id(draft, "haiku", pdfs={"beta": GAMMA_PDF}) != with_pdf  # other key
    assert svc.run_id(draft, "haiku", pdfs={"gamma": BETA_PDF}) != with_pdf  # other bytes
    both = {"gamma": GAMMA_PDF, "beta": BETA_PDF}
    assert pdfs_signature(both) == pdfs_signature(dict(reversed(both.items())))
    svc.cfg["research"] = {**svc.cfg["research"], "enabled": True}
    assert svc.run_id(draft, "haiku", False, {"gamma": GAMMA_PDF}).endswith("-noloop")
    live = svc.dry_run(draft, "haiku", pdfs={"gamma": GAMMA_PDF})
    assert live.run_id == svc.run_id(draft, "haiku", pdfs={"gamma": GAMMA_PDF})


# --------------------------------------------------------------------------------------------
# Match check
# --------------------------------------------------------------------------------------------

BIB_GAMMA = BibRef(key="g", title="Jumps in volatility", authors=["Merton, Robert C."], year=1976)


def test_match_check_title_and_author():
    m = check_match(GAMMA_PDF, BIB_GAMMA)
    assert m.has_text and m.title_match and m.author_match and m.ok and m.problem is None

    other = BibRef(
        key="o", title="Option pricing with stochastic interest rates", authors=["Merton"]
    )
    m = check_match(GAMMA_PDF, other)
    assert m.title_match is False and m.author_match is True and m.problem == "Title differs"

    wrong_author = BIB_GAMMA.model_copy(update={"authors": ["Black, Fischer", "Scholes, Myron"]})
    m = check_match(GAMMA_PDF, wrong_author)
    assert m.title_match and m.author_match is False and m.problem == "Author differs"

    m = check_match(scanned_pdf(), BIB_GAMMA)
    assert not m.has_text and m.problem == "No text in PDF" and not m.ok

    assert check_match(GAMMA_PDF, BibRef(key="x")).title_match is None


def test_match_check_reads_pdf_metadata():
    data = with_metadata(
        make_pdf([body_sentences("x", 10)]), title="Jumps in volatility", author="R. C. Merton"
    )
    m = check_match(data, BIB_GAMMA)
    assert m.title_match and m.author_match


# --------------------------------------------------------------------------------------------
# Drafts and the missing-sources list
# --------------------------------------------------------------------------------------------


def test_draft_keeps_pdfs_and_missing_marks_and_requote_logic(env):
    from vericite.app_service import DraftBook, Upload

    live = run(env)
    up = Upload("files", "draft.tex", "refs.bib", (TEX.encode(), BIB.encode()))
    book = DraftBook()
    entry = book.save(new_draft("d", upload=up))
    entry.run, entry.quote_signature = live, entry.signature()
    assert entry.has_quote and entry.quote_inputs_current and not entry.pdfs_changed

    rows = missing_sources(live)
    assert [(r["key"], r["tag"]) for r in rows] == [("beta", "abstract"), ("gamma", "unmatched")]
    assert rows[1]["title"] == "Jumps in volatilty" and rows[1]["sub"] == "Merton 2001"

    entry.pdfs["gamma"] = UserPdf.make("merton.pdf", GAMMA_PDF, rows[1]["bib"])
    entry.missing.add("beta")
    entry = book.get("d")  # kept in memory with the draft
    assert entry.pdfs["gamma"].name == "merton.pdf" and entry.missing == {"beta"}
    assert entry.pdfs["gamma"].match.problem == "Title differs"  # the .bib has a typo
    assert entry.pdf_bytes() == {"gamma": GAMMA_PDF}
    assert not entry.has_quote and entry.quote_inputs_current and entry.pdfs_changed

    requote = run(env, user_pdfs=entry.pdf_bytes())
    entry.run, entry.quote_signature = requote, entry.signature()
    assert entry.has_quote and not entry.pdfs_changed
    rows = missing_sources(requote, entry.pdfs)
    assert [(r["key"], r["pdf_status"]) for r in rows] == [("beta", None), ("gamma", "used")]

    entry.model_key = "sonnet"  # settings changed: the whole quote is stale
    assert not entry.quote_inputs_current and not entry.pdfs_changed


def test_no_missing_sources_when_everything_has_full_text(env):
    (env["tmp"] / "draft.tex").write_text(
        "\\documentclass{article}\\begin{document}\nDrug A cut mortality by a third "
        "\\citep{alpha}.\n\\end{document}\n"
    )
    live = run(env)
    assert missing_sources(live) == []
