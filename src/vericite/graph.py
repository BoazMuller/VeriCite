"""LangGraph live pipeline and re-search loop (D1; plan §2.1, §2.2 steps 4-6). Build steps 5, 7.

Steps 4-6 for one citation, with the evidence check as a conditional edge::

    START -> retrieve --[needs a check]--> check --[insufficient, query]--> retrieve ...
                 \\                            \\
                  `--[done]--> verify <--------'--[sufficient / rounds used up / failed]
    verify -> END

The nodes only call the plain functions of ``research/evidence_check.py`` (start, apply_check,
search), so the offline E5 runner (``eval/research_runs.py``) runs exactly the same logic
round by round across all citations without LangGraph. Steps 1-3 (extract, resolve, fetch)
are added in build step 7.

``build_live_graph`` wires the graph to :class:`~vericite.verify.llm.LLMClient` for the live
tool: every check and verifier call goes through the cache and the spend guard. With
``research.enabled: false`` in the config the loop is off (no checks; retrieve -> verify).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from vericite.research.evidence_check import (
    CheckFn,
    ResearchSettings,
    ResearchState,
    Searcher,
    apply_check,
    check_request,
    check_usage,
    needs_check,
    parse_check,
    search,
    start,
)
from vericite.retrieval.query import build_query
from vericite.schemas import Instance, Verdict
from vericite.verify.llm import LLMClient
from vericite.verify.verifier import build_requests, make_verdict

VerifyFn = Callable[[ResearchState], Verdict]


class CitationState(TypedDict, total=False):
    instance: Instance
    query: str  # first search query; default build_query(statement, context)
    research: ResearchState
    verdict: Verdict


def build_research_graph(
    searcher_for: Callable[[Instance], Searcher],
    check: CheckFn,
    verify: VerifyFn | None = None,
    settings: ResearchSettings | None = None,
):
    """Compiled graph for one citation. Invoke with ``{"instance": inst}`` (and optionally
    ``"query"``); the result has ``"research"`` (the final :class:`ResearchState`) and, when
    ``verify`` is given, ``"verdict"``."""
    settings = settings or ResearchSettings()

    def retrieve(state: CitationState) -> dict[str, Any]:
        inst = state["instance"]
        searcher = searcher_for(inst)
        rs = state.get("research")
        if rs is None:
            query = state.get("query") or build_query(inst.statement, inst.context)
            t0 = time.perf_counter()
            passages = searcher.search(query)
            rs = start(
                inst,
                query,
                passages,
                searcher.order,
                settings,
                retrieval_s=time.perf_counter() - t0,
            )
            return {"research": rs}
        return {"research": search(rs, searcher, settings)}

    def check_node(state: CitationState) -> dict[str, Any]:
        rs = state["research"]
        result, extra = check(rs)
        return {"research": apply_check(rs, result, settings, **extra)}

    def verify_node(state: CitationState) -> dict[str, Any]:
        assert verify is not None
        return {"verdict": verify(state["research"])}

    def route(state: CitationState) -> str:
        rs = state["research"]
        if rs.done:
            return "verify" if verify is not None else END
        return "check" if needs_check(rs) else "retrieve"

    g = StateGraph(CitationState)
    g.add_node("retrieve", retrieve)
    g.add_node("check", check_node)
    targets: dict[str, str] = {"check": "check", "retrieve": "retrieve"}
    if verify is not None:
        g.add_node("verify", verify_node)
        g.add_edge("verify", END)
        targets["verify"] = "verify"
    else:
        targets[END] = END
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", route, targets)
    g.add_conditional_edges("check", route, targets)
    return g.compile()


# --------------------------------------------------------------------------------------------
# Live adapters (LLMClient: cache + spend guard)
# --------------------------------------------------------------------------------------------


def llm_check_fn(
    client: LLMClient,
    run_id: str,
    model: str,
    settings: ResearchSettings | None = None,
    *,
    effort: str = "medium",
    max_tokens: int = 2048,
    window: int = 1,
    batch: bool = False,
) -> CheckFn:
    """One evidence-check call per round (sample_idx 0), through the client."""

    def check(rs: ResearchState):
        req = check_request(
            rs, model, settings, effort=effort, max_tokens=max_tokens, window=window
        )
        res = client.run([req], run_id, batch=batch)[0]
        extra = {"prompt_hash": req.prompt_hash, "usage": check_usage(res), "error": res.error}
        return parse_check(res), extra

    return check


def llm_verify_fn(
    client: LLMClient,
    run_id: str,
    model: str,
    *,
    n_samples: int = 10,
    effort: str = "medium",
    max_tokens: int = 2048,
    window: int = 1,
    coverage: Callable[[Instance], str] | str = "full_text",
    batch: bool = False,
) -> VerifyFn:
    """The verifier's n samples on the final evidence -> Verdict with the search trace.

    ``Verdict.cost_usd`` includes the evidence checks; ``latency_s`` = retrieval + checks +
    the slowest verifier sample (the samples run in parallel).
    """

    def verify(rs: ResearchState) -> Verdict:
        inst = rs.instance
        reqs = build_requests(
            inst,
            rs.evidence,
            model,
            n_samples,
            max_tokens=max_tokens,
            effort=effort,
            window=window,
        )
        results = client.run(reqs, run_id, batch=batch)
        cov = coverage(inst) if callable(coverage) else coverage
        verdict, _ = make_verdict(
            inst, rs.evidence, results, model=model, effort=effort, coverage=cov
        )
        usages = [c["usage"] or {} for c in rs.checks]
        return verdict.model_copy(
            update={
                "trace": rs.trace,
                "cost_usd": verdict.cost_usd + sum(u.get("cost_usd") or 0.0 for u in usages),
                "latency_s": verdict.latency_s
                + rs.retrieval_s
                + sum(u.get("latency_s") or 0.0 for u in usages),
            }
        )

    return verify


def build_live_graph(
    cfg: Mapping[str, Any],
    client: LLMClient,
    run_id: str,
    searcher_for: Callable[[Instance], Searcher],
    *,
    model: str | None = None,
    coverage: Callable[[Instance], str] | str = "full_text",
):
    """Retrieve -> (check -> retrieve)* -> verify for the live tool, from ``configs/base.yaml``.

    The evidence-check agent uses the verifier's model and effort (plan §2.3). The standard
    API is used (one citation at a time); the loop is off unless ``research.enabled``.
    """
    llm = cfg.get("llm", {})
    model = model or llm.get("model", "claude-haiku-5-5")
    effort = llm.get("effort", "medium")
    max_tokens = int(llm.get("max_tokens", 2048))
    window = int(cfg.get("retrieval", {}).get("neighbour_window", 1))
    settings = ResearchSettings.from_config(cfg)
    if not cfg.get("research", {}).get("enabled", False):
        settings = ResearchSettings(max_extra_rounds=0, max_passages=settings.max_passages)
    check = llm_check_fn(
        client, run_id, model, settings, effort=effort, max_tokens=max_tokens, window=window
    )
    verify = llm_verify_fn(
        client,
        run_id,
        model,
        n_samples=int(llm.get("n_samples", 10)),
        effort=effort,
        max_tokens=max_tokens,
        window=window,
        coverage=coverage,
    )
    return build_research_graph(searcher_for, check, verify, settings)
