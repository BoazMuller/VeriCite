"""Smoke tests of the Streamlit app (app/Home.py) with streamlit.testing: the empty state,
opening a stored check from a temporary history DB, settling it and deleting it. Nothing is
uploaded, no models load and no API or network call is made."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_history import ROWS, SETTINGS

from vericite import graph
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
    return HistoryStore(path)


def test_empty_state(db):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "No checks yet." in html_text(at)
    assert at.title[0].value == "New check"
    assert at.button(key="dry-run").label == "Quote (Free)"
    assert at.button(key="dry-run").disabled  # nothing uploaded yet
    assert [s.label for s in at.selectbox] == ["Model"]
    assert at.selectbox[0].value == "haiku"
    assert at.toggle(key="research").label == "Re-search loop"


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
    assert at.title[0].value == "New check"


def test_search_filters_the_sidebar(db):
    for title in ("Thesis v3", "Planted errors"):
        db.save_check(title=title, rows=ROWS, settings=SETTINGS, filename="x.tex")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = at.button(key="search-toggle").click().run()
    at = at.text_input(key="search").input("thesis").run()
    labels = [b.label for b in at.button if b.key and b.key.startswith("open-")]
    assert len(labels) == 1 and labels[0].startswith("Thesis v3")
