"""SQLite history store (store/history.py): save, list newest first, reload with evidence and
trace, delete per check / all, import of graph.py --out JSONL. Temporary DB only."""

import json

import pytest

from vericite.store import history
from vericite.store.history import HistoryStore, import_jsonl, summarize
from vericite.verify.budget import load_config


def sample(label="ACCURATE", pids=("p1",), rationale="Fine.", conf=90):
    return {
        "label": label,
        "evidence_pids": list(pids),
        "error_type": "none" if label == "ACCURATE" else "numeric",
        "rationale": rationale,
        "verbal_confidence": conf,
    }


def row(iid, key, status, label, *, conf=1.0, coverage="full_text", cost=0.01, agent=None):
    samples = [sample(label)] * 10 if label else []
    return {
        "iid": iid,
        "cite_key": key,
        "statement": f"Statement {iid} [CITATION].",
        "context": "SECRET surrounding paragraph text.",
        "bib": {"key": key, "title": f"Paper {key}", "authors": ["Smith, J."], "year": 2020},
        "route": "doi" if label else "missing_bib",
        "resolution": {"cite_key": key, "status": "doi", "title": f"Paper {key}", "year": 2020},
        "agent": agent,
        "document": {
            "doc_id": f"d-{key}",
            "title": f"Paper {key}",
            "origin": "pmc",
            "coverage": coverage,
            "oa_url": "https://example.org/x",
            "oa_version": None,
        },
        "status": status,
        "verdict": {
            "iid": iid,
            "label": label,
            "confidence": conf,
            "distribution": {label: conf} if label else {},
            "verbal_confidence": 90.0,
            "samples": samples,
            "evidence": [{"pid": "p1", "text": "Evidence text.", "section": "Results"}],
            "trace": {"rounds": [["query one", ["p1", "p2"]]], "final_pids": ["p1"]},
            "coverage": coverage,
            "model": "claude-haiku-5-5",
            "effort": "medium",
            "cost_usd": cost,
            "latency_s": 1.0,
        },
        "research": {"extra_rounds": 0, "n_checks": 1, "stop_reason": "sufficient"},
    }


ROWS = [
    row("a-0", "a", "ACCURATE", "ACCURATE"),
    row("b-0", "b", "NOT_ACCURATE", "NOT_ACCURATE", agent={"cost_usd": 0.5}),
    row("b-1", "b", "NEEDS_REVIEW", "ACCURATE", conf=0.6, agent={"cost_usd": 0.5}),
    row("c-0", "c", "NEEDS_REVIEW", None, coverage="unverifiable", cost=0.0),
]
SETTINGS = {"run_id": "live-x-haiku-abc123", "model": "claude-haiku-5-5", "tau": 0.9}


@pytest.fixture
def store(tmp_path):
    return HistoryStore(tmp_path / "sub" / "history.db")


def test_summarize_counts_statuses_coverage_and_cost_once_per_work():
    s = summarize(ROWS)
    assert s["statuses"] == {"NOT_ACCURATE": 1, "NEEDS_REVIEW": 2, "IRRELEVANT": 0, "ACCURATE": 1}
    assert s["coverage"] == {"full_text": 3, "abstract_only": 0, "unverifiable": 1}
    assert s["cited_works"] == 3
    assert s["cost_usd"] == pytest.approx(0.03 + 0.5)  # the agent cost of "b" counted once


def test_save_list_and_reload_round_trip(store):
    first = store.save_check(
        title="Old", rows=ROWS[:1], settings=SETTINGS, created_at="2026-11-01T10:00:00"
    )
    cid = store.save_check(
        title="Thesis v3",
        rows=ROWS,
        settings=SETTINGS,
        filename="thesis.tex",
        created_at="2026-11-29T10:00:00",
    )
    checks = store.list_checks()
    assert [c["id"] for c in checks] == [cid, first]  # newest first
    c = store.get_check(cid)
    assert c["title"] == "Thesis v3" and c["filename"] == "thesis.tex"
    assert c["n_citations"] == 4 and c["n_flagged"] == 1 and c["n_needs_review"] == 2
    assert c["run_id"] == SETTINGS["run_id"] and c["model"] == "claude-haiku-5-5"
    assert c["settings"]["tau"] == 0.9 and c["cost_usd"] == pytest.approx(0.53)
    got = store.get_verdicts(cid)
    assert [r["iid"] for r in got] == ["a-0", "b-0", "b-1", "c-0"]  # draft order
    b0 = got[1]
    assert b0["status"] == "NOT_ACCURATE" and b0["cite_key"] == "b"
    assert b0["verdict"]["evidence"][0]["text"] == "Evidence text."
    assert b0["verdict"]["trace"]["rounds"] == [["query one", ["p1", "p2"]]]
    assert len(b0["verdict"]["samples"]) == 10
    assert b0["resolution"]["title"] == "Paper b" and b0["document"]["origin"] == "pmc"
    assert b0["bib"]["authors"] == ["Smith, J."] and b0["research"]["n_checks"] == 1
    assert got[3]["coverage"] == "unverifiable"
    # the citing sentence is kept, its surrounding context is not (privacy, plan §8)
    assert all("context" not in r for r in got)
    assert b"SECRET" not in store.path.read_bytes()


def test_delete_check_and_delete_all_remove_text_from_disk(store):
    a = store.save_check(title="A", rows=ROWS, settings=SETTINGS)
    b = store.save_check(title="B", rows=ROWS[:1], settings=SETTINGS)
    assert store.delete_check(a) is True
    assert store.delete_check(a) is False
    assert store.get_check(a) is None and store.get_verdicts(a) == []
    assert [c["id"] for c in store.list_checks()] == [b]
    assert store.delete_all() == 1
    assert store.list_checks() == []
    assert b"Statement" not in store.path.read_bytes()  # VACUUM after deleting


def test_from_config_and_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv("VERICITE_HISTORY_DB", raising=False)
    s = HistoryStore.from_config({"history": {"db": str(tmp_path / "cfg.db")}})
    assert s.path == tmp_path / "cfg.db"
    monkeypatch.setenv("VERICITE_HISTORY_DB", str(tmp_path / "env.db"))
    assert HistoryStore.from_config({"history": {"db": "x"}}).path == tmp_path / "env.db"


def test_import_jsonl_and_cli(tmp_path, store, capsys):
    path = tmp_path / "out.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    cid = import_jsonl(store, path, title="Demo", run_id="live-planted_errors-haiku")
    c = store.get_check(cid)
    assert c["title"] == "Demo" and c["run_id"] == "live-planted_errors-haiku"
    assert (
        c["model"] == "claude-haiku-5-5"
        and c["settings"]["tau"] == load_config()["abstention"]["tau"]
    )
    assert c["n_flagged"] == 1 and len(store.get_verdicts(cid)) == 4

    db = str(store.path)
    assert history.main(["--db", db, "import", str(path), "--title", "Again"]) == 0
    assert history.main(["--db", db, "list"]) == 0
    out = capsys.readouterr().out
    assert "Again" in out and "Demo" in out and "1 flagged" in out
    assert history.main(["--db", db, "delete-all"]) == 2  # needs --yes
    assert history.main(["--db", db, "delete", str(cid)]) == 0
    assert len(store.list_checks()) == 1
    assert history.main(["--db", db, "delete-all", "--yes"]) == 0
    assert store.list_checks() == []


def test_settled_flag_and_migration_of_old_databases(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)  # a round-1 database without the settled column
    con.executescript(
        "CREATE TABLE checks (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, "
        "created_at TEXT NOT NULL, filename TEXT, run_id TEXT, model TEXT, settings TEXT NOT "
        "NULL, summary TEXT NOT NULL, n_citations INTEGER NOT NULL, n_flagged INTEGER NOT NULL, "
        "n_needs_review INTEGER NOT NULL, cost_usd REAL NOT NULL);"
    )
    con.close()
    store = HistoryStore(path)
    cid = store.save_check(title="T", rows=ROWS, settings=SETTINGS)
    assert store.get_check(cid)["settled"] is False
    assert store.set_settled(cid) and store.get_check(cid)["settled"] is True
    assert store.set_settled(cid, False) and store.list_checks()[0]["settled"] is False
    assert not store.set_settled(999)
