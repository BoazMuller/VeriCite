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
    assert at.button(key="discard-d1").label.endswith("Discard draft")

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
