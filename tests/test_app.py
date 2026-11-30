"""Smoke tests of the Streamlit app (app/Home.py) with streamlit.testing: the empty state,
opening a stored check from a temporary history DB, settling it and deleting it. Nothing is
uploaded, no models load and no API or network call is made."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_history import ROWS, SETTINGS

from vericite import graph
from vericite.app_service import Upload, new_draft, shared_drafts
from vericite.store.history import HistoryStore
from vericite.verify.budget import load_config

APP = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")


def html_text(at) -> str:
    return "\n".join(e.proto.body for e in at.get("html"))


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "history.db"
    monkeypatch.setenv("VERICITE_HISTORY_DB", str(path))

    def no_models(cls, cfg):
        raise AssertionError("opening the app must not build the live dependencies")

    monkeypatch.setattr(graph.LiveDeps, "from_config", classmethod(no_models))
    for d in shared_drafts().list():
        shared_drafts().discard(d.id)
    return HistoryStore(path)


def test_empty_state(db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "No verifications yet." in html_text(at)
    assert "vc-logo" in html_text(at)
    assert at.title[0].value == "New verification"
    assert at.button(key="dry-run").label == "Quote (Free)"
    assert at.button(key="dry-run").disabled  # nothing uploaded yet
    assert [s.label for s in at.selectbox] == ["Model"]
    assert at.selectbox[0].value == "haiku"
    assert at.toggle[0].label == "Re-search loop"


def test_open_settle_and_delete_a_stored_check(db):
    cid = db.save_check(
        title="Planted errors",
        rows=ROWS,
        settings=SETTINGS,
        filename="planted_errors.tex",
        created_at="2026-11-29T10:00:00",
    )
    at = AppTest.from_file(APP, default_timeout=30).run()
    button = at.button(key=f"open-{cid}")
    assert button.label == "Planted errors\n\n1 flagged, 2 to review"
    at = button.click().run()
    assert not at.exception
    assert at.title[0].value == "Planted errors"
    page = html_text(at)
    assert "29 November 2026" in page
    assert "Flagged" in page and "Needs review" in page and "$0.53" in page
    assert page.count('vc-pill" style') >= 3  # 1 not accurate + 2 needs review cards
    assert "Show all" in at.expander[-1].label or any("Show all" in e.label for e in at.expander)

    # Settle from the sidebar: the check moves to the collapsed "Settled" list.
    at = at.button(key=f"settle-{cid}").click().run()
    assert db.get_check(cid)["settled"] is True
    assert any(e.label.startswith("Settled") for e in at.expander)
    at = at.button(key=f"settle-main-{cid}").click().run()  # unsettle from the header
    assert db.get_check(cid)["settled"] is False

    at = at.button(key=f"delete-{cid}").click().run()
    assert not at.exception
    assert db.list_checks() == []
    assert at.title[0].value == "New verification"


def test_search_filters_the_sidebar(db):
    for title in ("Thesis v3", "Planted errors"):
        db.save_check(title=title, rows=ROWS, settings=SETTINGS, filename="x.tex")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="search-toggle").click().run()
    at = at.text_input(key="search").input("thesis").run()
    labels = [b.label for b in at.button if b.key and b.key.startswith("open-")]
    assert len(labels) == 1 and labels[0].startswith("Thesis v3")


def test_drafts_show_in_the_sidebar_reopen_and_discard(db):
    book = shared_drafts()
    upload = Upload(
        "files", "paper.tex", "refs.bib", (b"Text \\cite{a}.", b"@article{a, title={A}}")
    )
    files = {"tex": ("paper.tex", upload.data[0]), "bib": ("refs.bib", upload.data[1])}
    book.save(new_draft("d1", upload=upload, files=files, title="My draft"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    row = at.button(key="opendraft-d1")
    assert row.label == "My draft\n\nDraft"
    assert at.button(key="discard-d1").label.endswith("Discard")

    at = row.click().run()  # reopen: stored files as chips, settings restored
    assert at.title[0].value == "New verification"
    assert "paper.tex" in html_text(at) and "refs.bib" in html_text(at)
    assert at.text_input(key="title-d1").value == "My draft"
    assert not at.button(key="dry-run").disabled

    at = at.button(key="discard-current").click().run()
    assert book.list() == []
    assert "opendraft-d1" not in [b.key for b in at.button]


def test_a_title_alone_starts_a_draft_and_one_file_shows_as_a_chip(db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    did = at.session_state["draft_id"]
    at = at.text_input(key=f"title-{did}").input("Half-done thesis").run()
    assert at.button(key=f"opendraft-{did}").label == "Half-done thesis\n\nDraft"
    assert at.button(key="dry-run").disabled  # no files yet

    book = shared_drafts()
    book.save(new_draft("d2", files={"tex": ("only.tex", b"x")}))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="opendraft-d2").click().run()
    assert "only.tex" in html_text(at)
    assert [u for u in at.get("file_uploader")]  # the .bib uploader is still there
    assert at.button(key="dry-run").disabled


def _quoted_draft(tmp_path, monkeypatch, tex: str | None = None):
    """A draft whose quote is a real dry run on the fake pipeline (no network, no API)."""
    from test_live_graph import BIB, TEX, make_env

    monkeypatch.setenv("VERICITE_LEDGER_DIR", str(tmp_path / "ledger"))
    (tmp_path / "env").mkdir()
    env = make_env(tmp_path / "env")
    tex = tex or TEX
    (tmp_path / "env" / "draft.tex").write_text(tex)
    live = graph.run_pipeline(
        tmp_path / "env" / "draft.tex",
        tmp_path / "env" / "refs.bib",
        "live-draft-haiku-test",
        cfg=env["cfg"],
        deps=env["deps"],
    )
    upload = Upload("files", "draft.tex", "refs.bib", (tex.encode(), BIB.encode()))
    entry = new_draft(
        "q1",
        upload=upload,
        files={"tex": ("draft.tex", upload.data[0]), "bib": ("refs.bib", upload.data[1])},
    )
    entry.research = bool(load_config()["research"]["enabled"])  # what the toggle shows
    entry.run, entry.quote_signature = live, entry.signature()
    return shared_drafts().save(entry)


def test_missing_sources_step_comes_before_the_quote(db, tmp_path, monkeypatch):
    from vericite.app_service import UserPdf

    entry = _quoted_draft(tmp_path, monkeypatch)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="opendraft-q1").click().run()
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert "Add missing sources :gray[2]" in labels  # beta (abstract), gamma (unmatched)
    assert "Quote ready" not in html_text(at)  # the quote waits for this step
    assert at.button(key="sources-update").disabled
    assert len(at.get("file_uploader")) == 2

    # "Missing" dims a row and swaps its uploader for an undo button
    gamma = [k for k in (b.key for b in at.button) if k and k.startswith("src-missing-")][1]
    at = at.button(key=gamma).click().run()
    assert entry.missing == {"gamma"} and len(at.get("file_uploader")) == 1

    # a stored PDF shows as a chip with its match check; the quote now needs an update
    entry.pdfs["beta"] = UserPdf.make(
        "hamster.pdf", b"not a pdf", entry.run.bibliography.entries["beta"]
    )
    at = at.run()
    page = html_text(at)
    assert "hamster.pdf" in page and "No text in PDF" in page
    assert not at.button(key="sources-update").disabled
    assert "sources-skip" not in [b.key for b in at.button]
    remove = [k for k in (b.key for b in at.button) if k and k.startswith("src-remove-")]
    at = at.button(key=remove[0]).click().run()
    assert entry.pdfs == {} and at.button(key="sources-update").disabled

    at = at.button(key="sources-skip").click().run()  # continue with the current quote
    assert not at.exception
    assert "Quote ready" in html_text(at) and entry.sources_done
    assert "Add missing sources :gray[2]" in [e.label for e in at.expander]  # still reachable


def test_no_missing_sources_step_when_every_work_has_full_text(db, tmp_path, monkeypatch):
    tex = (
        "\\documentclass{article}\\begin{document}\nDrug A cut mortality by a third in adults "
        "\\citep{alpha}.\n\\end{document}\n"
    )
    _quoted_draft(tmp_path, monkeypatch, tex)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="opendraft-q1").click().run()
    assert not at.exception
    assert not any(e.label.startswith("Add missing sources") for e in at.expander)
    assert "Quote ready" in html_text(at)
