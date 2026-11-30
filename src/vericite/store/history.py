"""SQLite history of checks and verdicts (plan §9.2, D20).

    uv run python -m vericite.store.history list
    uv run python -m vericite.store.history import results.jsonl --title "Demo" [--run-id ID]
    uv run python -m vericite.store.history delete 3
    uv run python -m vericite.store.history delete-all --yes

The database lives at ``history.db`` in ``configs/base.yaml`` (default
``~/.vericite/history.db``; the environment variable ``VERICITE_HISTORY_DB`` overrides it).
Two tables:

* ``checks``: id, title, created_at, filename, run_id, model, settings (JSON), summary (JSON
  counts), n_citations, n_flagged, n_needs_review, cost_usd, settled (0/1; settled checks move
  to the sidebar's collapsed "Settled" list).
* ``verdicts``: check_id, pos, iid, statement, cite_key, status, coverage, verdict (JSON, incl.
  the evidence passages and samples), trace (JSON), resolution (JSON), details (JSON: bib
  entry, route, fetched document, agent summary, re-search summary).

Privacy (plan §8): uploaded source files are never stored. Only the citing sentence of each
citation is kept, not its surrounding context. Deleting removes rows and then VACUUMs, so the
text is gone from the file too. Opening a stored check makes no API call.

A check run from the command line is saved with ``python -m vericite.graph ... --execute
--save-history``, or imported afterwards from ``--out`` JSONL with ``import``.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vericite.verify import aggregate
from vericite.verify.budget import load_config

if TYPE_CHECKING:
    from vericite.graph import LiveRun

DEFAULT_DB = "~/.vericite/history.db"
COVERAGES = ("full_text", "abstract_only", "unverifiable")

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    filename TEXT,
    run_id TEXT,
    model TEXT,
    settings TEXT NOT NULL,
    summary TEXT NOT NULL,
    n_citations INTEGER NOT NULL,
    n_flagged INTEGER NOT NULL,
    n_needs_review INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    settled INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS verdicts (
    check_id INTEGER NOT NULL REFERENCES checks(id) ON DELETE CASCADE,
    pos INTEGER NOT NULL,
    iid TEXT NOT NULL,
    statement TEXT NOT NULL,
    cite_key TEXT,
    status TEXT,
    coverage TEXT,
    verdict TEXT,
    trace TEXT,
    resolution TEXT,
    details TEXT,
    PRIMARY KEY (check_id, pos)
);
"""

DETAIL_FIELDS = ("bib", "route", "document", "agent", "research")


def _dumps(obj: Any) -> str | None:
    return None if obj is None else json.dumps(obj, ensure_ascii=False)


def _loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def coverage_of(row: Mapping[str, Any]) -> str:
    v = row.get("verdict") or {}
    if v.get("coverage"):
        return v["coverage"]
    doc = row.get("document") or {}
    return doc.get("coverage") or "unverifiable"


def summarize(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts for the summary cards: statuses, coverage, routes (per cited work) and cost
    (verifier + evidence checks per citation, resolution agent once per cited work)."""
    rows = list(rows)
    statuses = Counter(r.get("status") or aggregate.NEEDS_REVIEW for r in rows)
    coverage = Counter(coverage_of(r) for r in rows)
    per_key: dict[str, Mapping[str, Any]] = {}
    for r in rows:
        per_key.setdefault(r.get("cite_key") or f"missing:{r['iid']}", r)
    routes = Counter(r.get("route") or "missing_bib" for r in per_key.values())
    cost = sum((r.get("verdict") or {}).get("cost_usd") or 0.0 for r in rows)
    cost += sum((r.get("agent") or {}).get("cost_usd") or 0.0 for r in per_key.values())
    return {
        "n_citations": len(rows),
        "statuses": {s: statuses.get(s, 0) for s in aggregate.STATUSES},
        "coverage": {c: coverage.get(c, 0) for c in COVERAGES},
        "routes": dict(routes),
        "cited_works": len(per_key),
        "cost_usd": cost,
    }


class HistoryStore:
    """Local SQLite store; every method opens its own connection (safe across Streamlit
    reruns and threads)."""

    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(os.path.expanduser(str(path)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)
            cols = {r["name"] for r in con.execute("PRAGMA table_info(checks)")}
            if "settled" not in cols:  # databases from before UI round 2
                con.execute("ALTER TABLE checks ADD COLUMN settled INTEGER NOT NULL DEFAULT 0")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None = None) -> HistoryStore:
        cfg = cfg if cfg is not None else load_config()
        path = os.environ.get("VERICITE_HISTORY_DB") or (cfg.get("history", {}) or {}).get(
            "db", DEFAULT_DB
        )
        return cls(path)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    # ---------- writing ----------
    def save_check(
        self,
        *,
        title: str,
        rows: list[Mapping[str, Any]],
        settings: Mapping[str, Any],
        filename: str | None = None,
        summary: Mapping[str, Any] | None = None,
        created_at: str | None = None,
    ) -> int:
        """Store one check and its per-citation rows (``graph.result_rows`` shape); returns the
        new check id. The rows' ``context`` (text around the citing sentence) is dropped."""
        summ = {**summarize(rows), **(summary or {})}
        st = summ["statuses"]
        created = created_at or datetime.now().isoformat(timespec="seconds")
        con = self._connect()
        try:
            with con:
                cur = con.execute(
                    "INSERT INTO checks (title, created_at, filename, run_id, model, settings, "
                    "summary, n_citations, n_flagged, n_needs_review, cost_usd) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        title,
                        created,
                        filename,
                        settings.get("run_id"),
                        settings.get("model"),
                        _dumps(dict(settings)),
                        _dumps(summ),
                        summ["n_citations"],
                        st.get("NOT_ACCURATE", 0),
                        st.get(aggregate.NEEDS_REVIEW, 0),
                        float(summ["cost_usd"]),
                    ),
                )
                check_id = int(cur.lastrowid)
                con.executemany(
                    "INSERT INTO verdicts (check_id, pos, iid, statement, cite_key, status, "
                    "coverage, verdict, trace, resolution, details) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [_verdict_row(check_id, pos, r) for pos, r in enumerate(rows)],
                )
        finally:
            con.close()
        return check_id

    def set_settled(self, check_id: int, settled: bool = True) -> bool:
        """Mark a check as settled (moves it to the sidebar's "Settled" list) or unsettle it."""
        con = self._connect()
        try:
            with con:
                n = con.execute(
                    "UPDATE checks SET settled = ? WHERE id = ?", (int(settled), check_id)
                ).rowcount
        finally:
            con.close()
        return n > 0

    def delete_check(self, check_id: int) -> bool:
        con = self._connect()
        try:
            with con:
                n = con.execute("DELETE FROM checks WHERE id = ?", (check_id,)).rowcount
            con.execute("VACUUM")
        finally:
            con.close()
        return n > 0

    def delete_all(self) -> int:
        con = self._connect()
        try:
            with con:
                con.execute("DELETE FROM verdicts")
                n = con.execute("DELETE FROM checks").rowcount
            con.execute("VACUUM")
        finally:
            con.close()
        return n

    # ---------- reading ----------
    def list_checks(self) -> list[dict[str, Any]]:
        """All checks, newest first (no per-citation rows)."""
        con = self._connect()
        try:
            rows = con.execute("SELECT * FROM checks ORDER BY created_at DESC, id DESC").fetchall()
        finally:
            con.close()
        return [_check_dict(r) for r in rows]

    def get_check(self, check_id: int) -> dict[str, Any] | None:
        con = self._connect()
        try:
            row = con.execute("SELECT * FROM checks WHERE id = ?", (check_id,)).fetchone()
        finally:
            con.close()
        return _check_dict(row) if row is not None else None

    def get_verdicts(self, check_id: int) -> list[dict[str, Any]]:
        """Per-citation rows in draft order, in ``graph.result_rows`` shape (no context)."""
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT * FROM verdicts WHERE check_id = ? ORDER BY pos", (check_id,)
            ).fetchall()
        finally:
            con.close()
        out = []
        for r in rows:
            verdict = _loads(r["verdict"])
            if verdict is not None:
                verdict["trace"] = _loads(r["trace"]) or {"rounds": [], "final_pids": []}
            out.append(
                {
                    "iid": r["iid"],
                    "statement": r["statement"],
                    "cite_key": r["cite_key"],
                    "status": r["status"],
                    "coverage": r["coverage"],
                    "verdict": verdict,
                    "resolution": _loads(r["resolution"]),
                    **(_loads(r["details"]) or {}),
                }
            )
        return out


def _verdict_row(check_id: int, pos: int, r: Mapping[str, Any]) -> tuple:
    verdict = dict(r["verdict"]) if r.get("verdict") else None
    trace = verdict.pop("trace", None) if verdict is not None else None
    details = {k: r.get(k) for k in DETAIL_FIELDS}
    return (
        check_id,
        pos,
        r["iid"],
        r["statement"],
        r.get("cite_key"),
        r.get("status"),
        coverage_of(r),
        _dumps(verdict),
        _dumps(trace),
        _dumps(r.get("resolution")),
        _dumps(details),
    )


def _check_dict(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["settings"] = _loads(d["settings"]) or {}
    d["summary"] = _loads(d["summary"]) or {}
    d["settled"] = bool(d.get("settled", 0))
    return d


# --------------------------------------------------------------------------------------------
# From a live run or its --out JSONL
# --------------------------------------------------------------------------------------------


def run_settings(run: LiveRun) -> dict[str, Any]:
    cfg = run.cfg
    llm = cfg.get("llm", {}) or {}
    research = cfg.get("research", {}) or {}
    return {
        "run_id": run.run_id,
        "model": run.model,
        "effort": llm.get("effort", "medium"),
        "n_samples": int(llm.get("n_samples", 10)),
        "tau": run.tau,
        "confidence_source": run.confidence_source,
        "research_enabled": bool(research.get("enabled", False)),
        "max_extra_rounds": int(research.get("max_extra_rounds", 0)),
        "retrieval_method": str(
            (cfg.get("live", {}) or {}).get("retrieval_method", "hybrid_rerank")
        ),
    }


def save_run(
    store: HistoryStore,
    run: LiveRun,
    *,
    title: str | None = None,
    filename: str | None = None,
) -> int:
    """Save an executed live run (``graph.run_pipeline(..., execute=True)``)."""
    from vericite.graph import result_rows

    if not run.verdicts:
        raise ValueError("only an executed run (with verdicts) can be saved")
    s = run.summary()
    extra = {
        "cost_usd": float(s.get("cost_usd", 0.0)),
        "routes": s["routes"],
        "origins": s["origins"],
        "wall_clock_s": round(sum(run.timings.values()), 1),
    }
    return store.save_check(
        title=title or Path(run.tex).stem,
        rows=result_rows(run),
        settings=run_settings(run),
        filename=filename or Path(run.tex).name,
        summary=extra,
    )


def import_jsonl(
    store: HistoryStore,
    path: str | Path,
    *,
    title: str | None = None,
    filename: str | None = None,
    run_id: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> int:
    """Import the ``--out`` JSONL of ``python -m vericite.graph --execute``."""
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"{path} has no rows")
    cfg = cfg if cfg is not None else load_config()
    models = [r["verdict"]["model"] for r in rows if r.get("verdict")]
    tau = (cfg.get("abstention", {}) or {}).get("tau")
    settings = {
        "run_id": run_id,
        "model": models[0] if models else None,
        "effort": (cfg.get("llm", {}) or {}).get("effort", "medium"),
        "n_samples": int((cfg.get("llm", {}) or {}).get("n_samples", 10)),
        "tau": float(tau) if tau is not None else None,
        "research_enabled": bool((cfg.get("research", {}) or {}).get("enabled", False)),
        "imported_from": path.name,
    }
    return store.save_check(
        title=title or path.stem, rows=rows, settings=settings, filename=filename
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vericite.store.history", description=__doc__)
    ap.add_argument("--db", help="history database (default from configs/base.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list stored checks, newest first")
    imp = sub.add_parser("import", help="import graph.py --out JSONL")
    imp.add_argument("path")
    imp.add_argument("--title")
    imp.add_argument("--filename", help="the draft's .tex name, shown in the app")
    imp.add_argument("--run-id")
    de = sub.add_parser("delete", help="delete one check")
    de.add_argument("check_id", type=int)
    da = sub.add_parser("delete-all", help="delete the whole history")
    da.add_argument("--yes", action="store_true", help="confirm")
    args = ap.parse_args(argv)
    store = HistoryStore(args.db) if args.db else HistoryStore.from_config()
    if args.cmd == "list":
        checks = store.list_checks()
        if not checks:
            print(f"no checks in {store.path}")
        for c in checks:
            print(
                f"{c['id']:>4}  {c['created_at']}  {c['title']}  ({c['n_citations']} citations, "
                f"{c['n_flagged']} flagged, {c['n_needs_review']} need review, "
                f"${c['cost_usd']:.4f})"
            )
    elif args.cmd == "import":
        check_id = import_jsonl(
            store, args.path, title=args.title, filename=args.filename, run_id=args.run_id
        )
        print(f"imported {args.path} as check {check_id} ({store.path})")
    elif args.cmd == "delete":
        print("deleted" if store.delete_check(args.check_id) else "no such check")
    elif args.cmd == "delete-all":
        if not args.yes:
            print("Refusing without --yes: this deletes every stored check.", file=sys.stderr)
            return 2
        print(f"deleted {store.delete_all()} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
