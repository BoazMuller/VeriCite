"""Smoke tests of the Streamlit app (app/Home.py) with streamlit.testing: the empty state and
opening a stored check from a temporary history DB. Nothing is uploaded, no models load and
no API or network call is made."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_history import ROWS, SETTINGS

from vericite import graph
from vericite.store.history import HistoryStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")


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
    assert "No checks yet." in [c.value for c in at.sidebar.caption]
    assert at.header[0].value == "New check"
    assert at.button(key="dry-run").disabled  # nothing uploaded yet
    assert [s.label for s in at.selectbox] == ["Model"]
    assert at.selectbox[0].value == "haiku"


def test_open_stored_check_and_delete_it(db):
    cid = db.save_check(
        title="Planted errors",
        rows=ROWS,
        settings=SETTINGS,
        filename="planted_errors.tex",
        created_at="2026-11-29T10:00:00",
    )
    at = AppTest.from_file(APP, default_timeout=30).run()
    button = at.button(key=f"open-{cid}")
    assert button.label == "Planted errors · 29 Nov 2026, 10:00 · 1 flagged"
    at = button.click().run()
    assert not at.exception
    assert at.header[0].value == "Planted errors"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Flagged (not accurate)"] == "1"
    assert metrics["Needs review"] == "2"
    assert metrics["Accurate"] == "1"
    assert metrics["Coverage"] == "3 / 0 / 1"
    assert metrics["Cost"] == "$0.5300"
    labels = [e.label for e in at.expander]
    flagged = [lab for lab in labels if lab.startswith(("Not accurate", "Needs review"))]
    assert len(flagged) == 3 and flagged[0].startswith("Not accurate")
    assert not any(lab.startswith("Accurate") for lab in labels)  # until "Show all citations"
    at = at.toggle(key=f"show-all-{cid}").set_value(True).run()
    assert any(e.label.startswith("Accurate") for e in at.expander)

    at = at.button(key=f"delete-{cid}").click().run()
    assert not at.exception
    assert db.list_checks() == []
    assert at.header[0].value == "New check"
