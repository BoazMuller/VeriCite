"""Evidence-check agent, re-search loop (plain functions and LangGraph) and the E5 runner.

The API is never called: a FakeAnthropic answers both the evidence check and the verifier.
"""

import argparse
import json
import re

import anthropic
import pytest
from fakes import FakeAnthropic, FakeEmbedder, FakeReranker, make_message, prompt_pids
from test_llm_runs import DOCS, _load

from vericite import graph
from vericite.eval import llm_runs, research_runs
from vericite.eval.evidence import make_retriever_factory
from vericite.fetch.index import IndexCache
from vericite.research import evidence_check as ec
from vericite.research.evidence_check import (
    ResearchSettings,
    apply_check,
    check_request,
    merge_evidence,
    run_loop,
    start,
)
from vericite.schemas import EvidenceCheck, Instance, Passage
from vericite.verify.budget import SpendGuard, load_config
from vericite.verify.llm import LLMCache, LLMClient, LLMResult

INST = Instance(
    iid="d/1",
    statement="Drug X cut mortality by a third [<|cit|>].",
    context="Malaria kills. Prior work used mice. Drug X cut mortality by a third [<|cit|>]. "
    "Children were not studied. More trials follow.",
    doc_id="d",
    gold_label="ACCURATE",
    gold_evidence=["p7"],
)
PASSAGES = [
    Passage(pid=f"p{i}", text=f"Sentence number {i}.", section="Results") for i in range(20)
]
ORDER = {p.pid: i for i, p in enumerate(PASSAGES)}
BY_PID = {p.pid: p for p in PASSAGES}


def ps(*ids: int) -> list[Passage]:
    return [BY_PID[f"p{i}"] for i in ids]


class FakeSearcher:
    """Scripted retrieval: query -> ranked pids."""

    def __init__(self, results: dict[str, list[int]], default: list[int] | None = None):
        self.order = ORDER
        self.results = results
        self.default = default or []
        self.calls: list[str] = []

    def search(self, query: str, k: int | None = None) -> list[Passage]:
        self.calls.append(query)
        return ps(*self.results.get(query, self.default))[:k]


def scripted_check(answers: list[EvidenceCheck | None]):
    """A CheckFn returning the given answers in order (and counting calls)."""
    seen: list[int] = []

    def check(state):
        seen.append(len(state.checks) + 1)
        return answers[len(seen) - 1], {"prompt_hash": f"h{len(seen)}"}

    check.seen = seen
    return check


NEED = EvidenceCheck(sufficient=False, missing="the number", query="hazard ratio")
NEED2 = EvidenceCheck(sufficient=False, missing="subgroup", query="age subgroup")
ENOUGH = EvidenceCheck(sufficient=True)


# ------------------------------------------------------------------ merge


def test_merge_dedups_caps_at_10_and_keeps_document_order():
    existing = ps(3, 7, 1, 12, 9)  # five first-round passages
    new = ps(15, 3, 0, 18, 7, 5, 11, 2)  # ranked; 3 and 7 are duplicates
    merged, added = merge_evidence(existing, new, ORDER, cap=10)
    assert [p.pid for p in merged] == sorted(
        {p.pid for p in existing} | {"p15", "p0", "p18", "p5", "p11"}, key=ORDER.get
    )
    assert len(merged) <= 10 and len({p.pid for p in merged}) == len(merged)
    assert added == ["p15", "p0", "p18", "p5", "p11"]  # rank order; p2 is past the cap
    # A second merge into a full set adds nothing and never drops what is there.
    merged2, added2 = merge_evidence(merged, ps(4, 6), ORDER, cap=10)
    assert added2 == [] and merged2 == merged
    # Existing passages come first even when the cap is small.
    small, added3 = merge_evidence(ps(9, 2, 5), ps(1), ORDER, cap=2)
    assert [p.pid for p in small] == ["p2", "p9"] and added3 == []
    # Unknown pids keep their relative order at the end.
    odd = [Passage(pid="zz", text="x"), *ps(4)]
    assert [p.pid for p in merge_evidence(odd, [], ORDER)[0]] == ["p4", "zz"]
    with pytest.raises(ValueError):
        merge_evidence([], [], ORDER, cap=0)


# ------------------------------------------------------------------ loop


def test_loop_cap_never_more_than_two_extra_rounds_and_trace():
    searcher = FakeSearcher(
        {"q0": [0, 1, 2, 3, 4], "hazard ratio": [5, 6, 0], "age subgroup": [7, 8, 9, 10, 11]}
    )
    check = scripted_check([NEED, NEED2, NEED, NEED])  # always asks for more
    s = run_loop(INST, "q0", searcher, check)
    assert s.done and s.stop_reason == "max_rounds"
    assert s.extra_rounds == 2 and len(s.checks) == 2 and check.seen == [1, 2]
    assert searcher.calls == ["q0", "hazard ratio", "age subgroup"]  # 3 retrievals
    assert s.trace.rounds == [
        ("q0", ["p0", "p1", "p2", "p3", "p4"]),
        ("hazard ratio", ["p5", "p6", "p0"]),
        ("age subgroup", ["p7", "p8", "p9", "p10", "p11"]),
    ]
    assert s.trace.final_pids == s.evidence_pids == [f"p{i}" for i in range(10)]  # cap 10
    assert s.added == (("p5", "p6"), ("p7", "p8", "p9"))  # p10, p11 dropped by the cap
    assert [c["round"] for c in s.checks] == [1, 2]
    assert s.checks[0]["evidence_pids"] == ["p0", "p1", "p2", "p3", "p4"]
    assert s.checks[1]["evidence_pids"] == [f"p{i}" for i in range(7)]
    assert s.checks[1]["query"] == "age subgroup" and s.checks[1]["prompt_hash"] == "h2"

    one = run_loop(
        INST, "q0", FakeSearcher({}, [0]), scripted_check([NEED]), ResearchSettings(1, 10)
    )
    assert one.extra_rounds == 1 and len(one.checks) == 1 and one.stop_reason == "max_rounds"
    off = run_loop(INST, "q0", FakeSearcher({}, [0]), scripted_check([]), ResearchSettings(0, 10))
    assert off.done and off.checks == () and off.extra_rounds == 0


@pytest.mark.parametrize(
    ("answers", "reason", "rounds"),
    [
        ([ENOUGH], "sufficient", 0),
        ([NEED, ENOUGH], "sufficient", 1),
        ([None], "check_failed", 0),
        ([EvidenceCheck(sufficient=False, missing="x", query="  ")], "no_query", 0),
    ],
)
def test_loop_stop_reasons(answers, reason, rounds):
    searcher = FakeSearcher({}, [0, 1])
    s = run_loop(INST, "q0", searcher, scripted_check(answers))
    assert s.stop_reason == reason and s.extra_rounds == rounds
    assert len(searcher.calls) == 1 + rounds and len(s.checks) == len(answers)


def test_state_transitions_are_guarded_and_pure():
    s0 = start(INST, "q0", ps(4, 1), ORDER)
    assert s0.evidence_pids == ["p1", "p4"]  # document order
    s1 = apply_check(s0, NEED)
    assert s0.checks == () and s0.pending_query is None  # the input state is unchanged
    assert s1.pending_query == "hazard ratio"
    with pytest.raises(ValueError):
        apply_check(s1, NEED)  # a search is pending, not a check
    with pytest.raises(ValueError):
        ec.apply_retrieval(s0, ps(2))  # no pending search


# ------------------------------------------------------------------ prompt


def test_check_request_prompt_version_and_content(monkeypatch):
    s = start(INST, "drug x mortality", ps(9, 2), ORDER)
    s = apply_check(s, NEED)
    s = ec.apply_retrieval(s, ps(5))
    req = check_request(s, "claude-haiku-5-5")
    assert req.task == "evidence_check" and req.output_model == "EvidenceCheck"
    assert req.sample_idx == 0 and req.prompt_version == ec.EVIDENCE_CHECK_VERSION
    system = req.system[0]["text"]
    assert "untrusted" in system and "ONE short search query" in system and "<|cit|>" in system
    assert "Check 2 of 2" in req.user
    assert "1. <<<drug x mortality>>>\n2. <<<hazard ratio>>>" in req.user
    assert req.user.index("p2 [Results]") < req.user.index("p5 [Results]") < req.user.index("p9")
    assert "Malaria kills" not in req.user and "Prior work used mice" in req.user  # +-1 trim
    h = req.prompt_hash
    monkeypatch.setattr(ec, "EVIDENCE_CHECK_VERSION", "evidence-check-test")
    assert check_request(s, "claude-haiku-5-5").prompt_hash != h


def test_parse_check_handles_invalid_results():
    assert ec.parse_check(None) is None
    bad = LLMResult(key=None, valid=False, error="truncated")
    assert ec.parse_check(bad) is None
    good = LLMResult(key=None, valid=True, parsed=ENOUGH)
    assert ec.parse_check(good) == ENOUGH


# ------------------------------------------------------------------ fake API


def is_check(params: dict) -> bool:
    return params["output_config"]["format"]["schema"].get("title") == "EvidenceCheck"


def responder(params: dict, n: int):
    """Check: answers depend on the statement and round; verifier: a valid sample."""
    if not is_check(params):
        pids = prompt_pids(params)
        return make_message(
            {
                "label": "ACCURATE",
                "evidence_pids": pids[:1],
                "error_type": "none",
                "rationale": "fake",
                "verbal_confidence": 70,
            }
        )
    user = params["messages"][0]["content"]
    rnd = int(re.search(r"Check (\d) of", user).group(1))
    if "hazard ratio" in user.split("Searches run so far")[0]:
        payload = {"sufficient": False, "missing": "the number", "query": f"hazard q{rnd}"}
    elif "Drug X cut mortality" in user and rnd == 1:
        payload = {"sufficient": False, "missing": "effect size", "query": "mortality third"}
    elif "Cats prefer fish" in user:
        payload = {"sufficient": False, "missing": "anything", "query": None}
    else:
        payload = {"sufficient": True, "missing": None, "query": None}
    return make_message(payload, output_tokens=120, thinking_tokens=40)


@pytest.fixture
def guard(tmp_path):
    return SpendGuard(tmp_path / "ledger", 50.0, load_config()["pricing"])


def make_client(guard, tmp_path, fake):
    return LLMClient(
        load_config(),
        guard=guard,
        cache=LLMCache(tmp_path / "llm.sqlite"),
        client=fake,
        sleep=lambda s: None,
        progress=lambda m: None,
    )


# ------------------------------------------------------------------ LangGraph


def test_graph_runs_the_same_loop_as_the_plain_functions():
    results = {"q0": [0, 1, 2], "hazard ratio": [3, 4], "age subgroup": [5]}
    plain = run_loop(INST, "q0", FakeSearcher(results), scripted_check([NEED, NEED2]))
    searcher = FakeSearcher(results)
    g = graph.build_research_graph(lambda inst: searcher, scripted_check([NEED, NEED2]))
    out = g.invoke({"instance": INST, "query": "q0"})
    rs = out["research"]
    assert rs.trace == plain.trace and rs.evidence == plain.evidence
    assert rs.extra_rounds == 2 and len(rs.checks) == 2 and rs.stop_reason == "max_rounds"
    assert searcher.calls == ["q0", "hazard ratio", "age subgroup"]
    assert "verdict" not in out


def test_live_graph_through_client_records_trace_and_costs(guard, tmp_path):
    cfg = load_config()
    cfg["research"]["enabled"] = True
    fake = FakeAnthropic(responder=responder)
    client = make_client(guard, tmp_path, fake)
    guard.grant("live-test", max_usd=1.0)
    inst = INST.model_copy(update={"statement": "The hazard ratio was 0.5 [<|cit|>]."})
    searcher = FakeSearcher({}, [0, 1, 2, 3, 4])
    searcher.results = {"hazard q1": [5, 6], "hazard q2": [7]}
    g = graph.build_live_graph(cfg, client, "live-test", lambda i: searcher)
    out = g.invoke({"instance": inst, "query": "q0"})
    rs, verdict = out["research"], out["verdict"]
    assert rs.extra_rounds == 2 and len(rs.checks) == 2
    assert verdict.trace == rs.trace and [p.pid for p in verdict.evidence] == rs.evidence_pids
    n_checks = sum(is_check(c) for c in fake.calls)
    assert n_checks == 2 and len(fake.calls) == 2 + 10
    ledger = guard.entries()
    assert len(ledger) == 12 and {e["task"] for e in ledger} == {"evidence_check", "verifier"}
    assert verdict.cost_usd == pytest.approx(sum(e["cost_usd"] for e in ledger), rel=1e-6)

    # research.enabled false -> no check at all
    cfg["research"]["enabled"] = False
    fake.calls.clear()
    g_off = graph.build_live_graph(cfg, client, "live-test", lambda i: FakeSearcher({}, [0, 1]))
    out = g_off.invoke({"instance": inst, "query": "q-off"})
    assert out["research"].checks == () and not any(is_check(c) for c in fake.calls)


# ------------------------------------------------------------------ offline E5 runner


def parse(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="experiment", required=True)
    research_runs.add_subcommand(sub)
    return parser.parse_args(argv)


@pytest.fixture
def env(tmp_path, guard):
    lines: list[str] = []

    class Env:
        pass

    e = Env()
    e.tmp, e.guard, e.lines = tmp_path, guard, lines
    e.fake = FakeAnthropic(responder=responder, polls_before_end=0)
    e.results = tmp_path / "results"
    e.deps = llm_runs.Deps(
        load_instances=_load,
        load_documents=lambda: DOCS,
        retriever_factory=lambda cfg, args: make_retriever_factory(
            cfg, FakeEmbedder("fake/bge-base"), FakeReranker(), IndexCache(None)
        ),
        llm_client=lambda cfg, args: make_client(guard, tmp_path, e.fake),
        out=lines.append,
    )

    def run(*argv):
        args = parse([*argv, "--results", str(e.results)])
        return args.fn(args, e.deps)

    e.run = run
    e.text = lambda: "\n".join(lines)
    return e


def test_e5_dry_run_builds_no_client_and_prints_the_estimate(env, monkeypatch):
    env.fake = None

    def boom(*a, **kw):
        raise AssertionError("SDK client built in a dry run")

    monkeypatch.setattr(anthropic, "Anthropic", boom)
    assert env.run("e5") == 0
    out = env.text()
    assert "== e5-dev-haiku-loopoff (dry run) ==" in out
    assert "== e5-dev-haiku-loopon (dry run) ==" in out
    for stage in ("| check round 1 | 12 | 12 |", "| check round 2 | 6 | 12 |", "| verifier |"):
        assert stage in out
    assert "approve: uv run vericite approve e5-dev-haiku-loopon --max-usd " in out
    assert "tokens/call to call, check round 1: input" in out  # empty cache -> "assumed"
    assert not env.results.exists() and not (env.tmp / "llm.sqlite").exists()
    assert not (env.tmp / "ledger").exists()


def test_e5_dry_run_worst_case_covers_every_round(env):
    env.fake = None
    args = parse(["e5", "--arm", "loop_on", "--results", str(env.results)])
    cfg = llm_runs._cfg(args, "e5")
    insts = _load("dev", False)
    builder = research_runs.EvidenceBuilder(DOCS, env.deps.retriever_factory(cfg, args))
    spec = llm_runs.RunSpec(
        "e5", "e5-dev-haiku-loopon", "dev", False, "haiku", cfg["models"]["haiku"], "retrieved",
        insts, cfg,
    )  # fmt: skip
    client = env.deps.llm_client(cfg, args)
    run = research_runs.E5Run(spec, "loop_on", builder, client, ResearchSettings(), True)
    le = research_runs.estimate_loop_on(run, research_runs.Searchers(builder))
    st = le.stages
    assert set(st) == {"check round 1", "check round 2", "verifier"}
    assert st["check round 2"]["calls_worst"] == 12 and st["verifier"]["calls_worst"] == 120
    for s in st.values():
        assert s["worst"] >= s["expected"] > 0
    assert le.total("worst") == pytest.approx(sum(s["worst"] for s in st.values()))


def test_e5_unapproved_execute_sends_nothing(env):
    assert env.run("e5", "--arm", "loop_on", "--execute") == 1
    assert "NOT RUN e5-dev-haiku-loopon" in env.text()
    assert "uv run vericite approve e5-dev-haiku-loopon --max-usd" in env.text()
    assert env.fake.batch_requests == [] and env.fake.calls == []


def test_e5_rounds_run_as_batches_guard_per_batch_and_cache(env, monkeypatch):
    env.guard.grant("e5-dev-haiku-loopoff", max_usd=1.0)
    env.guard.grant("e5-dev-haiku-loopon", max_usd=1.0)
    calls = []
    orig = env.guard.authorize

    def spy(run_id, worst):
        calls.append(run_id)
        return orig(run_id, worst)

    monkeypatch.setattr(env.guard, "authorize", spy)
    assert env.run("e5", "--execute") == 0, env.text()
    batches = env.fake.batch_requests
    kinds = [("check" if is_check(b[0]["params"]) else "verifier", len(b)) for b in batches]
    # loop_off verifier (12 x 10), then loop_on: round 1 (12), round 2 (3), verifier.
    assert kinds[0] == ("verifier", 120)
    assert kinds[1] == ("check", 12) and kinds[2][0] == "check" and kinds[3][0] == "verifier"
    assert len(batches) == 4
    assert calls.count("e5-dev-haiku-loopon") == 3  # one authorize per batch
    assert calls.count("e5-dev-haiku-loopoff") == 1

    rows = research_runs.read_run(env.results / "e5-dev-haiku-loopon")[1]
    by_stmt = {r["statement"]: r for r in rows}
    hz = by_stmt["The hazard ratio was 0.5 [<|cit|>]."]["research"]
    assert hz["extra_rounds"] == 2 and hz["n_checks"] == 2 and hz["stop_reason"] == "max_rounds"
    trace = by_stmt["The hazard ratio was 0.5 [<|cit|>]."]["verdict"]["trace"]
    assert [q for q, _ in trace["rounds"]][1:] == ["hazard q1", "hazard q2"]
    dx = by_stmt["Drug X cut mortality by a third [<|cit|>]."]["research"]
    assert dx["extra_rounds"] == 1 and dx["stop_reason"] == "sufficient"
    assert by_stmt["Cats prefer fish (<|cit|>)."]["research"]["stop_reason"] == "no_query"
    assert all(r["research"]["extra_rounds"] <= 2 for r in rows)
    assert all(len(r["research"]["final_pids"]) <= 10 for r in rows)
    # Round 2 asks only the citations that searched in round 1.
    assert kinds[2][1] == sum(r["research"]["extra_rounds"] >= 1 for r in rows)
    # Unchanged evidence reuses the loop_off verifier samples: only changed citations are sent.
    changed = sum(r["research"]["final_pids"] != r["research"]["first_round_pids"] for r in rows)
    assert kinds[3] == ("verifier", 10 * changed) and 0 < changed < 12

    m = json.loads((env.results / "e5-dev-haiku-loopon" / "metrics.json").read_text())
    rm = m["research"]
    assert rm["trigger"]["trigger_rate"] == pytest.approx(
        sum(r["research"]["extra_rounds"] > 0 for r in rows) / 12
    )
    assert {"retrieval", "first_round_missed_gold", "agent_failures", "check_cost"} <= set(rm)
    assert set(m["vs_loop_off"]) == {"overall", "first_round_missed_gold", "triggered"}
    assert m["vs_loop_off"]["overall"]["n"] == 12
    assert m["cost_total"]["nominal_batch_usd"] > m["llm"]["cost"]["nominal_batch_usd"]
    cfg = (env.results / "e5-dev-haiku-loopon" / "config.yaml").read_text()
    assert "evidence_check_version: evidence-check-v1" in cfg
    off = research_runs.read_run(env.results / "e5-dev-haiku-loopoff")[1]
    assert all(r["research"]["stop_reason"] == "loop_off" for r in off)

    # Re-running the loop arm: every check and verifier sample is cached -> nothing billed.
    n_ledger = len(env.guard.entries())
    n_batches = len(batches)
    assert env.run("e5", "--arm", "loop_on", "--execute") == 0
    assert len(env.fake.batch_requests) == n_batches
    assert len(env.guard.entries()) == n_ledger
    rows2 = research_runs.read_run(env.results / "e5-dev-haiku-loopon")[1]
    assert [r["research"]["final_pids"] for r in rows2] == [
        r["research"]["final_pids"] for r in rows
    ]


def test_agent_failure_counts():
    def row(gold, first, rounds, added, checks):
        return {
            "gold_evidence": gold,
            "research": {
                "first_round_pids": first,
                "added": added,
                "checks": checks,
                "stop_reason": "x",
            },
            "verdict": {"trace": {"rounds": rounds}},
        }

    rows = [
        # premature stop: sufficient while gold (g) is missing
        row(["g"], ["a", "b"], [["q", ["a", "b"]]], [], [{"sufficient": True, "evidence_pids": ["a", "b"]}]),
        # bad query: the search added nothing new
        row(["g"], ["a"], [["q", ["a"]], ["q1", ["a"]]], [[]], [{"sufficient": False, "evidence_pids": ["a"]}]),
        # bad query: new passages but no gold; gold was retrieved but capped
        row(["g"], ["a"], [["q", ["a"]], ["q1", ["c", "g"]]], [["c"]], [{"sufficient": False, "evidence_pids": ["a"]}]),
        # good search: found the gold; then a stop with gold present
        row(["g"], ["a"], [["q", ["a"]], ["q1", ["g"]]], [["g"]], [
            {"sufficient": False, "evidence_pids": ["a"]},
            {"sufficient": True, "evidence_pids": ["a", "g"]},
        ]),
        # searched although the gold was already there
        row(["g"], ["g"], [["q", ["g"]], ["q1", ["h"]]], [["h"]], [{"sufficient": False, "evidence_pids": ["g"]}]),
    ]  # fmt: skip
    f = research_runs.agent_failures(rows)
    a1, a2 = f["a1_bad_query"], f["a2_premature_stop"]
    assert a1["extra_rounds"] == 4 and a1["rounds_nothing_new"] == 1
    assert a1["rounds_gold_missing_before"] == 3 and a1["rounds_no_new_gold"] == 2
    assert a1["rounds_gold_retrieved_but_capped"] == 1 and a1["citations"] == 2
    assert a2["citations"] == 1 and a2["sufficient_checks_with_gold"] == 2
    assert f["searched_with_gold_present"] == 1
