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


def test_unreachable_sources_choice_comes_before_the_quote(db, tmp_path, monkeypatch):
    from vericite.app_service import UserPdf

    entry = _quoted_draft(tmp_path, monkeypatch)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="opendraft-q1").click().run()
    assert not at.exception
    page = html_text(at)
    assert "Unreachable sources" in page and "Quote ready" not in page  # the choice comes first
    assert entry.status_text == "Waiting for input"  # sidebar label of the draft
    assert not at.get("file_uploader")
    # beta has only an abstract, gamma is unmatched: one in each box, both options enabled
    assert not at.button(key="src-add-missing").disabled
    assert not at.button(key="src-add-all").disabled

    # "Add missing": only the no-source work (gamma), with an upload and "Missing"
    at = at.button(key="src-add-missing").click().run()
    assert entry.sources_step == "missing" and len(at.get("file_uploader")) == 1
    gamma = [k for k in (b.key for b in at.button) if k and k.startswith("src-missing-")][0]
    at = at.button(key=gamma).click().run()
    assert entry.missing == {"gamma"} and not at.get("file_uploader")

    # back to the choice keeps the marks; "abstract only" too lists both works
    at = at.button(key="src-back").click().run()
    assert entry.sources_step == "choose" and entry.missing == {"gamma"}
    at = at.button(key="src-add-all").click().run()
    assert len(at.get("file_uploader")) == 1  # gamma is marked missing, beta can be uploaded

    # a stored PDF shows as a chip with its match check; the button becomes "Update quote"
    entry.pdfs["beta"] = UserPdf.make(
        "hamster.pdf", b"not a pdf", entry.run.bibliography.entries["beta"]
    )
    at = at.run()
    page = html_text(at)
    assert "hamster.pdf" in page and "No text in PDF" in page
    assert at.button(key="sources-update").label == "Update quote"
    remove = [k for k in (b.key for b in at.button) if k and k.startswith("src-remove-")]
    at = at.button(key=remove[0]).click().run()
    assert entry.pdfs == {} and at.button(key="sources-update").label == "Continue"

    at = at.button(key="sources-update").click().run()  # continue with the current quote
    assert not at.exception
    page = html_text(at)
    assert "Quote ready" in page and entry.sources_step == "done"
    assert "1 no source" in page and "1 abstract only" in page  # the strip above the quote
    assert entry.status_text.startswith("Quote ready")
    at = at.button(key="src-change").click().run()  # back to the choice from the quote
    assert "Unreachable sources" in html_text(at) and entry.sources_step == "choose"
    at = at.button(key="src-continue").click().run()
    assert "Quote ready" in html_text(at)


def test_no_missing_sources_step_when_every_work_has_full_text(db, tmp_path, monkeypatch):
    tex = (
        "\\documentclass{article}\\begin{document}\nDrug A cut mortality by a third in adults "
        "\\citep{alpha}.\n\\end{document}\n"
    )
    _quoted_draft(tmp_path, monkeypatch, tex)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="opendraft-q1").click().run()
    assert not at.exception
    assert "Unreachable sources" not in html_text(at)
    assert "Quote ready" in html_text(at)
