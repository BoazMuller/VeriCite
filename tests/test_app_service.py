"""The app-facing service (app_service.py), without Streamlit: uploads and zipped projects,
the dry run, the read-only approval check, execute + save to history, and the view helpers.
All HTTP, models and the Anthropic client are fakes (test_live_graph.make_env)."""

import io
import zipfile
from datetime import timedelta

import pytest
from test_live_graph import BIB, TEX, make_env

from vericite import app_service, graph
from vericite.app_service import (
    AppService,
    approval_status,
    citation_view,
    draft_from_files,
    draft_from_zip,
    guess_main_tex,
    split_rows,
    summary_view,
    zip_members,
)
from vericite.store.history import HistoryStore
from vericite.verify.budget import SpendGuard, SpendNotApproved


def make_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return buf.getvalue()


PROJECT = {
    "paper/main.tex": "\\documentclass{article}\\begin{document}\\input{sections/results}"
    "\\end{document}",
    "paper/sections/results.tex": TEX.split("\\begin{document}")[1].split("\\end{document}")[0],
    "paper/refs.bib": BIB,
    "paper/old/other.tex": "\\documentclass{article}",
    "paper/figure.png": "binary",
    "__MACOSX/paper/._main.tex": "junk",
    "../evil.tex": "\\documentclass{article}",
}


def test_zip_members_skips_unsafe_and_non_latex_files():
    data = make_zip(PROJECT)
    tex, bib = zip_members(data)
    assert tex == ["paper/main.tex", "paper/old/other.tex", "paper/sections/results.tex"]
    assert bib == ["paper/refs.bib"]
    assert guess_main_tex(data, tex) == "paper/main.tex"
    no_main = make_zip({"a/x.tex": "\\documentclass{a}", "y.tex": "\\documentclass{b}"})
    assert guess_main_tex(no_main, ["a/x.tex", "y.tex"]) == "y.tex"  # shallowest


def test_draft_from_zip_keeps_inputs_and_cleans_up(tmp_path):
    data = make_zip(PROJECT)
    d = draft_from_zip(data, "paper/main.tex", "paper/refs.bib", root=tmp_path)
    assert d.filename == "main.tex" and d.tex.read_text().startswith("\\documentclass")
    assert (d.workdir / "paper" / "sections" / "results.tex").is_file()
    assert not (d.workdir / "paper" / "figure.png").exists()
    assert not (tmp_path / "evil.tex").exists()
    d.cleanup()
    assert not d.workdir.exists()
    with pytest.raises(ValueError):
        draft_from_zip(data, "../evil.tex", "paper/refs.bib", root=tmp_path)


def test_draft_from_files_sanitises_names(tmp_path):
    d = draft_from_files("../../x/My Draft.tex", b"tex", "refs.bib", b"bib", root=tmp_path)
    assert d.tex.parent == d.workdir and d.tex.name == "My Draft.tex"
    assert d.bib.read_bytes() == b"bib" and len(d.digest) == 64
    same = draft_from_files("My Draft.tex", b"tex", "refs.bib", b"bib", root=tmp_path)
    other = draft_from_files("My Draft.tex", b"tex2", "refs.bib", b"bib", root=tmp_path)
    assert same.digest == d.digest != other.digest


def test_approval_states(tmp_path):
    guard = SpendGuard(tmp_path, 50.0, {})
    est = {"worst": 0.123, "n_to_call_worst": 5}
    a = approval_status(guard, "live-x-haiku-abc", est)
    assert a.state == "missing" and not a.ok
    assert a.command == "uv run vericite approve live-x-haiku-abc --max-usd 0.13"
    assert approval_status(guard, "r", {"worst": 0.0, "n_to_call_worst": 0}).ok
    guard.grant("live-x-haiku-abc", 0.10)
    assert approval_status(guard, "live-x-haiku-abc", est).state == "too_small"
    guard.grant("live-x-haiku-abc", 0.20)
    assert approval_status(guard, "live-x-haiku-abc", est).state == "approved"
    guard.grant("live-x-haiku-abc", 0.20, hours=-1)
    assert approval_status(guard, "live-x-haiku-abc", est).state == "expired"
    assert approval_status(guard, "live-x-haiku-abc", est).message


@pytest.fixture
def svc(tmp_path):
    env = make_env(tmp_path)
    store = HistoryStore(tmp_path / "history.db")
    service = AppService(
        env["cfg"], store=store, guard=env["guard"], deps_factory=lambda: env["deps"]
    )
    draft = draft_from_files("Draft.tex", TEX.encode(), "refs.bib", BIB.encode(), root=tmp_path)
    return service, draft, env


def test_dry_run_estimates_without_paying_and_needs_approval(svc):
    service, draft, env = svc
    events = []
    run = service.dry_run(draft, "haiku", progress=events.append)
    assert run.run_id == f"live-draft-haiku-{draft.digest[:6]}" == service.run_id(draft, "haiku")
    assert run.estimate["worst"] > 0 and env["fake"].calls == []
    view = app_service.dry_run_view(run)
    assert view["citations"] == 4 and view["cited_works"] == 4
    assert {w["cite key"]: w["coverage"] for w in view["works"]} == {
        "alpha": "Full text",
        "beta": "Abstract only",
        "gamma": "Pending (needs the resolution agent)",
        "nobib": "Unverifiable",
    }
    assert [s["paid step"] for s in view["stages"]][0] == "resolution agent"
    assert {app_service.progress_text(e).split(" ")[0] for e in events} >= {"Parsing", "Fetching"}
    approval = service.approval(run)
    assert approval.state == "missing"
    assert approval.command == (
        f"uv run vericite approve {run.run_id} --max-usd {run.estimate['approve_usd']:.2f}"
    )
    with pytest.raises(SpendNotApproved):
        service.execute(draft, "haiku")
    assert env["fake"].calls == [] and service.store.list_checks() == []
    assert service.run_id(draft, "sonnet").startswith("live-draft-sonnet-")


def test_execute_saves_to_history_and_views_read_it_back(svc):
    service, draft, env = svc
    run = service.dry_run(draft, "haiku")
    env["guard"].grant(run.run_id, run.estimate["approve_usd"])
    assert service.approval(run).ok
    live, check_id = service.execute(draft, "haiku", title="My draft")
    n_calls = len(env["fake"].calls)
    assert n_calls > 0
    check = service.store.get_check(check_id)
    assert check["title"] == "My draft" and check["filename"] == "Draft.tex"
    assert check["run_id"] == run.run_id and check["n_citations"] == 4
    s = summary_view(check)
    assert s["cost_usd"] == pytest.approx(live.summary()["cost_usd"])
    assert s["coverage"] == {"full_text": 1, "abstract_only": 2, "unverifiable": 1}
    assert s["tau"] == service.cfg["abstention"]["tau"]

    rows = service.store.get_verdicts(check_id)  # no API call from here on
    flagged, rest = split_rows(rows)
    assert len(flagged) + len(rest) == 4
    statuses = [r["status"] for r in flagged]
    assert statuses == sorted(statuses, key=["NOT_ACCURATE", "NEEDS_REVIEW"].index)
    nobib = citation_view(next(r for r in rows if r["cite_key"] == "nobib"))
    assert nobib["status_label"] == "Needs review" and nobib["votes"] == "–"
    assert "not in the .bib" in nobib["rationale"] and nobib["coverage_label"] == "Unverifiable"
    alpha = citation_view(next(r for r in rows if r["cite_key"] == "alpha"))
    assert alpha["coverage_label"] == "Full text" and alpha["evidence"]
    assert alpha["votes"].endswith("/10") and alpha["trace"][0]["round"] == 1
    assert alpha["bib"]["title"] == "Drug A and mortality in severe malaria"
    assert alpha["resolved"]["doi"] == "10.1/alpha" and alpha["route_label"] == "DOI"
    assert alpha["source_origin"] == "pmc"
    assert len(env["fake"].calls) == n_calls


def test_citation_view_marks_used_evidence_and_majority_rationale():
    def s(label, pids, why):
        return {
            "label": label,
            "evidence_pids": pids,
            "error_type": "numeric" if label == "NOT_ACCURATE" else "none",
            "rationale": why,
            "verbal_confidence": 80,
        }

    row = {
        "iid": "i",
        "statement": "X cut deaths by 30%.",
        "cite_key": "k",
        "status": "NEEDS_REVIEW",
        "route": "doi",
        "verdict": {
            "label": "NOT_ACCURATE",
            "confidence": 0.7,
            "verbal_confidence": 0.8,  # aggregate.verbal_mean is on a 0-1 scale
            "samples": [s("NOT_ACCURATE", ["p2"], "Source  says\n13%.")] * 7
            + [s("ACCURATE", ["p1"], "ok")] * 3,
            "evidence": [{"pid": "p1", "text": "a", "section": None}, {"pid": "p2", "text": "b"}],
            "trace": {"rounds": [["q1", ["p1"]], ["q2", ["p2"]]]},
            "coverage": "abstract_only",
        },
    }
    v = citation_view(row)
    assert v["votes"] == "7/10" and v["label_text"] == "Not accurate"
    assert v["rationale"] == "Source says 13%." and v["error_type"] == "numeric"
    assert [(p["pid"], p["used"], p["section"]) for p in v["evidence"]] == [
        ("p1", False, "main text"),
        ("p2", True, "main text"),
    ]
    assert [t["query"] for t in v["trace"]] == ["q1", "q2"]
    assert v["coverage_label"] == "Abstract only"
    assert v["verbal_confidence"] == pytest.approx(80.0)  # shown on the prompt's 0-100 scale


def test_history_label_and_dates():
    c = {"title": "Thesis", "created_at": "2026-11-16T09:05:00", "n_flagged": 6}
    assert app_service.history_label(c) == "Thesis\n\n6 flagged"
    assert app_service.flags_text({"n_flagged": 0, "n_needs_review": 2}) == "2 to review"
    assert app_service.flags_text({"n_flagged": 1, "n_needs_review": 2}) == (
        "1 flagged, 2 to review"
    )
    assert app_service.flags_text({"n_flagged": 0, "n_needs_review": 0}) == "No flags"
    assert app_service.format_day("2026-11-16T09:05:00") == "16 November 2026"
    assert app_service.model_label("claude-sonnet-5-5") == "Sonnet"


def test_time_ago_uses_whole_units():
    from datetime import datetime

    now = datetime(2026, 11, 30, 12, 0, 0)
    ago = app_service.time_ago
    assert ago("2026-11-30T11:59:30", now) == "now"
    assert ago("2026-11-30T11:55:00", now) == "5m"
    assert ago("2026-11-30T09:01:00", now) == "2h"
    assert ago("2026-11-27T13:00:00", now) == "2d"
    assert ago("not a date", now) == ""


def test_filter_checks_and_statement_parts():
    checks = [
        {"title": "Thesis v3", "filename": "main.tex"},
        {"title": "Planted errors", "filename": "planted_errors.tex"},
    ]
    assert app_service.filter_checks(checks, "") == checks
    assert app_service.filter_checks(checks, "THESIS") == checks[:1]
    assert app_service.filter_checks(checks, "planted tex") == checks[1:]
    assert app_service.filter_checks(checks, "nothing") == []
    assert app_service.statement_parts("A (<|cit|>; <|other_cit|>).") == [
        ("text", "A ("),
        ("cit", ""),
        ("text", "; "),
        ("other_cit", ""),
        ("text", ")."),
    ]
    assert app_service.error_type_label("not_addressed") == "Not addressed"
    assert app_service.error_type_label("none") is None


def test_research_toggle_changes_run_id_and_config(svc):
    service, draft, _ = svc
    service.cfg["research"] = {**service.cfg.get("research", {}), "enabled": True}
    on = service.run_id(draft, "haiku", True)
    assert service.run_id(draft, "haiku", None) == on
    assert service.run_id(draft, "haiku", False) == f"{on}-noloop"
    assert service._cfg_for(None) is service.cfg
    assert service._cfg_for(not service.research_default)["research"]["enabled"] is (
        not service.research_default
    )


def test_graph_cli_save_history(tmp_path, monkeypatch, capsys):
    env = make_env(tmp_path)
    monkeypatch.setattr(graph.LiveDeps, "from_config", classmethod(lambda cls, cfg: env["deps"]))
    monkeypatch.setattr(graph, "load_config", lambda: env["cfg"])
    monkeypatch.setenv("VERICITE_HISTORY_DB", str(tmp_path / "h.db"))
    args = [str(tmp_path / "draft.tex"), str(tmp_path / "refs.bib"), "--run-id", "live-d-haiku"]
    with pytest.raises(SystemExit):
        graph.main([*args, "--save-history"])  # a dry run has nothing to save
    env["guard"].grant("live-d-haiku", 1.0)
    assert graph.main([*args, "--quiet", "--execute", "--save-history", "--title", "Demo"]) == 0
    assert "saved to history as check" in capsys.readouterr().out
    checks = HistoryStore(tmp_path / "h.db").list_checks()
    assert [(c["title"], c["run_id"], c["n_citations"]) for c in checks] == [
        ("Demo", "live-d-haiku", 4)
    ]


def test_expired_check_uses_timezone_aware_now(tmp_path):
    guard = SpendGuard(tmp_path, 50.0, {})
    guard.grant("r", 1.0, hours=timedelta(minutes=30).total_seconds() / 3600)
    assert approval_status(guard, "r", {"worst": 0.1, "n_to_call_worst": 1}).state == "approved"


def test_upload_and_drafts(tmp_path):
    from vericite.app_service import DraftBook, Upload, new_draft

    up = Upload("files", "paper.tex", "refs.bib", (b"tex", b"bib"))
    assert up.filename == "paper.tex" and up.files_label == [("paper.tex", 3), ("refs.bib", 3)]
    draft = up.make(root=tmp_path)
    assert draft.tex.read_bytes() == b"tex" and draft.bib.read_bytes() == b"bib"
    draft.cleanup()
    assert not draft.workdir.exists()

    book = DraftBook()
    d = book.save(new_draft("a", upload=up, model_key="haiku", research=True))
    assert d.display_title == "paper" and d.status_text == "Draft" and not d.has_quote

    class FakeRun:  # a quote in which every cited work has a full text
        estimate = {"worst": 0.297}
        bibliography, instances = None, []

    d.run, d.quote_signature = FakeRun(), d.signature()
    assert d.has_quote and d.status_text == "Quote ready, max $0.30"
    d.model_key = "sonnet"  # settings changed after the quote
    assert not d.has_quote and d.status_text == "Draft"
    book.save(new_draft("b", title="Newer"))
    assert [x.id for x in book.list()][0] in {"a", "b"} and len(book.list()) == 2
    assert book.discard("a") and not book.discard("a") and book.get("a") is None
    assert new_draft("c").display_title == "Untitled verification"
