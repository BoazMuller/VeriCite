"""LangGraph live pipeline and re-search loop (D1; plan §2.1, §2.2 steps 1-7). Build steps 5, 7.

    uv run python -m vericite.graph draft.tex refs.bib --run-id live-draft-haiku           # dry
    uv run python -m vericite.graph draft.tex refs.bib --run-id live-draft-haiku --execute # paid
    uv run python -m vericite.graph draft.tex refs.bib --pdf fama1970=fama.pdf        # own PDF

**Document graph** (:func:`build_pipeline_graph`, steps 1-7 for one draft)::

    START -> extract -> resolve --[execute and entries need the agent]--> resolve_agent -> fetch
                           `-------------------------------------------------------------^
    fetch -> retrieve --[dry run]--> estimate -> END
                     `--[execute]--> verify -> END

* ``extract``: ``latex/extract.py`` -> one Instance per (citing sentence, cite key).
* ``resolve``: ``resolve/deterministic.py`` per cited bib entry (free): DOI, title search, or
  "needs agent".
* ``resolve_agent``: the Haiku agent (``resolve/agent.py``, paid) for the entries code could not
  resolve. Dry runs skip it and count those entries as "needs agent".
* ``fetch``: ``fetch/sources.py`` fetch chain + segmentation per resolved work, then the
  per-document index (``fetch/index.py``; BM25 + bge-base embeddings, disk cache). A PDF the
  user uploaded for a key (``LiveRun.user_pdfs``, ``fetch/user_pdf.py``) replaces the fetched
  document as full text, also for a key the resolution could not match (which then skips the
  agent); a PDF without extractable text falls back to the fetch.
* ``retrieve``: first-round scoped retrieval per citation (hybrid + rerank, top 5, +-1
  neighbour). An abstract-only paper gives its whole abstract instead (as in E2's abstract arm:
  no retrieval, no re-search). Unverifiable / unresolved citations get no evidence.
* ``estimate`` (dry run): expected and worst-case cost of the paid steps (agent fallback,
  evidence checks, verifier), then stop.
* ``verify`` (execute): the per-citation graph below for every citation with evidence, several
  citations at a time (``live.citation_concurrency``); every call goes through ``LLMClient``
  (cache + spend guard, whose in-flight reservation is shared across threads). Citations without
  evidence get an unlabelled, unverifiable Verdict (status "needs review"), at no cost.

**Per-citation graph** (:func:`build_research_graph`, steps 4-6), with the evidence check as a
conditional edge::

    START -> retrieve --[needs a check]--> check --[insufficient, query]--> retrieve ...
                 \\                            \\
                  `--[done]--> verify <--------'--[sufficient / rounds used up / failed]
    verify -> END

The nodes only call the plain functions of ``research/evidence_check.py`` (start, apply_check,
search), so the offline E5 runner (``eval/research_runs.py``) runs exactly the same logic
round by round across all citations without LangGraph. ``build_live_graph`` wires it to
:class:`~vericite.verify.llm.LLMClient`. With ``research.enabled: false`` in the config the loop
is off (no checks; retrieve -> verify).

Paid commands are dry runs by default (CLAUDE.md): without ``--execute`` the CLI runs every free
step and prints the citation count, resolution routes, coverage split and the cost estimate with
the approval command for the user. Nothing about the draft is written to disk unless ``--out``
is given; the CLI prints counts only (``--details`` adds per-key rows, still without draft
text). Progress callbacks (:class:`ProgressEvent`) feed the UI.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from vericite.fetch.http import HttpClient
from vericite.fetch.index import DEFAULT_CACHE_ROOT, IndexCache, retrievable_passages
from vericite.fetch.segment import window_text
from vericite.fetch.sources import SourceFetcher
from vericite.fetch.user_pdf import pdfs_signature, user_pdf_document
from vericite.latex.bib import Bibliography, parse_bib
from vericite.latex.extract import extract_from_string, read_tex
from vericite.research.evidence_check import (
    CheckFn,
    ResearchSettings,
    ResearchState,
    ScopedSearcher,
    Searcher,
    apply_check,
    check_request,
    check_usage,
    merge_evidence,
    needs_check,
    parse_check,
    search,
    start,
)
from vericite.resolve.agent import AgentSettings, estimate_requests, resolve_with_agent
from vericite.resolve.deterministic import ResolveSettings, resolve_deterministic
from vericite.resolve.tools import Scholar
from vericite.retrieval.pipeline import RetrievalSettings, ScopedRetriever
from vericite.retrieval.query import build_query
from vericite.schemas import Instance, Passage, Resolution, SearchTrace, SourceDocument, Verdict
from vericite.verify import aggregate
from vericite.verify.budget import BudgetExceeded, SpendNotApproved, load_config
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


# --------------------------------------------------------------------------------------------
# Document graph: the live pipeline, steps 1-7 (build step 7)
# --------------------------------------------------------------------------------------------

STAGES = (
    "parsing",
    "resolving",
    "resolving_agent",
    "fetching",
    "retrieving",
    "estimating",
    "verifying",
)
ROUTES = ("doi", "search", "agent", "needs_agent", "unresolved", "missing_bib")
COVERAGES = ("full_text", "abstract_only", "unverifiable")
# "used": its text replaced the fetch; "no_text": nothing extractable (scanned), normal fetch
# kept; "not_cited": the key is not cited in the draft (or missing from the .bib)
USER_PDF_STATUSES = ("used", "no_text", "not_cited")


@dataclass
class ProgressEvent:
    stage: str  # one of STAGES
    done: int
    total: int
    detail: str = ""


Progress = Callable[[ProgressEvent], None]


def _no_progress(_: ProgressEvent) -> None:
    return None


@dataclass
class LiveDeps:
    """Everything the pipeline touches; tests pass fakes (no network, no models, no API)."""

    http: HttpClient
    scholar: Scholar
    fetcher: SourceFetcher
    index_cache: IndexCache
    embedder: Any
    reranker: Any
    client: LLMClient

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> LiveDeps:
        from vericite.retrieval.dense import BGE_QUERY_INSTRUCTION, SentenceTransformerEmbedder
        from vericite.retrieval.rerank import CrossEncoderReranker

        rcfg = cfg.get("retrieval", {}) or {}
        http = HttpClient.from_config(cfg)
        scholar = Scholar(http, int((cfg.get("resolution", {}) or {}).get("n_candidates", 5)))
        return cls(
            http=http,
            scholar=scholar,
            fetcher=SourceFetcher.from_config(cfg, http, scholar=scholar),
            index_cache=IndexCache(
                (cfg.get("fetch", {}) or {}).get("index_cache", DEFAULT_CACHE_ROOT)
            ),
            embedder=SentenceTransformerEmbedder(
                rcfg.get("embedder", "BAAI/bge-base-en-v1.5"),
                query_instruction=rcfg.get("bge_query_instruction", BGE_QUERY_INSTRUCTION),
            ),
            reranker=(
                CrossEncoderReranker(rcfg.get("reranker", "BAAI/bge-reranker-base"))
                if live_retrieval_method(cfg) == "hybrid_rerank"
                else None  # not loaded when the live tool does not rerank
            ),
            client=LLMClient(dict(cfg)),
        )


def live_retrieval_method(cfg: Mapping[str, Any]) -> str:
    """Retrieval method of the live tool (``live.retrieval_method``). The experiments always use
    the frozen ``hybrid_rerank``; the final tool uses dense bge-base, chosen by E1 on the train
    split (docs/findings.md F17)."""
    return str((cfg.get("live", {}) or {}).get("retrieval_method", "hybrid_rerank"))


@dataclass
class LiveRun:
    """State of one live check (mutated by the document graph's nodes)."""

    run_id: str
    tex: str
    bib: str
    cfg: Mapping[str, Any]
    model: str
    execute: bool = False
    instances: list[Instance] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)  # extraction counts
    bibliography: Bibliography | None = None
    resolutions: dict[str, Resolution] = field(default_factory=dict)  # bib key -> Resolution
    routes: dict[str, str] = field(default_factory=dict)  # bib key -> ROUTES
    agent: dict[str, dict[str, Any]] = field(default_factory=dict)  # bib key -> agent summary
    documents: dict[str, SourceDocument] = field(default_factory=dict)  # doc_id -> document
    fetch_log: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    doc_for_key: dict[str, str] = field(default_factory=dict)  # bib key -> doc_id
    searchers: dict[str, Searcher] = field(default_factory=dict)  # doc_id -> searcher
    queries: dict[str, str] = field(default_factory=dict)  # iid -> first query
    evidence: dict[str, list[Passage]] = field(default_factory=dict)  # iid -> first evidence
    verdicts: dict[str, Verdict] = field(default_factory=dict)  # iid -> Verdict
    research: dict[str, dict[str, Any]] = field(default_factory=dict)  # iid -> loop summary
    estimate: dict[str, Any] | None = None
    timings: dict[str, float] = field(default_factory=dict)
    # Bring your own PDF (plan §14): bib key -> PDF bytes (memory only). A usable PDF replaces
    # the fetched document of its key (and the resolution agent for an unmatched key).
    user_pdfs: dict[str, bytes] = field(default_factory=dict)
    user_docs: dict[str, SourceDocument] = field(default_factory=dict)  # key -> PDF document
    user_pdf_status: dict[str, str] = field(default_factory=dict)  # key -> USER_PDF_STATUSES
    fetched_coverage: dict[str, str] = field(default_factory=dict)  # key -> normal fetch result

    def key_of(self, inst: Instance) -> str | None:
        return inst.bib.key if inst.bib is not None else None

    def coverage_of(self, inst: Instance) -> str:
        """Coverage of a citation; "pending" while its entry still needs the agent."""
        key = self.key_of(inst)
        if key is None:
            return "unverifiable"
        if self.routes.get(key) == "needs_agent":
            return "pending"
        doc_id = self.doc_for_key.get(key)
        doc = self.documents.get(doc_id) if doc_id else None
        return doc.coverage if doc is not None else "unverifiable"

    @property
    def tau(self) -> float | None:
        a = self.cfg.get("abstention", {}) or {}
        return float(a["tau"]) if a.get("tau") is not None else None

    @property
    def confidence_source(self) -> str:
        a = self.cfg.get("abstention", {}) or {}
        return str(a.get("confidence", "vote_share"))

    def statuses(self) -> dict[str, str]:
        return {
            iid: aggregate.status(v, self.tau, self.confidence_source)
            for iid, v in self.verdicts.items()
        }

    def summary(self) -> dict[str, Any]:
        """Counts only (no draft text): safe to print for the thesis."""
        keys = {self.key_of(i) or f"missing:{i.cite_key}" for i in self.instances}
        route_counts = Counter(self.routes.get(k, "missing_bib") for k in keys)
        cov = Counter(self.coverage_of(i) for i in self.instances)
        origins = Counter(
            self.documents[d].origin for d in set(self.doc_for_key.values()) if d in self.documents
        )
        out: dict[str, Any] = {
            "run_id": self.run_id,
            "model": self.model,
            "instances": len(self.instances),
            "citing_sentences": self.stats.get("citing_sentences", 0),
            "cited_works": len(keys),
            "bib_entries": len(self.bibliography) if self.bibliography is not None else 0,
            "routes": {r: route_counts.get(r, 0) for r in ROUTES},
            "coverage": {c: cov.get(c, 0) for c in (*COVERAGES, "pending")},
            "origins": dict(origins),
            "user_pdfs": dict(Counter(self.user_pdf_status.values())),
            "research_enabled": bool((self.cfg.get("research", {}) or {}).get("enabled", False)),
            "timings_s": {k: round(v, 2) for k, v in self.timings.items()},
        }
        if self.verdicts:
            st = Counter(self.statuses().values())
            out["statuses"] = {s: st.get(s, 0) for s in aggregate.STATUSES}
            out["cost_usd"] = sum(v.cost_usd for v in self.verdicts.values()) + sum(
                a.get("cost_usd", 0.0) for a in self.agent.values()
            )
        if self.estimate is not None:
            out["estimate"] = self.estimate
        return out


class AbstractSearcher:
    """Searcher for an abstract-only paper: every abstract sentence, whatever the query."""

    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.order = {p.pid: i for i, p in enumerate(passages)}

    def search(self, query: str, k: int | None = None) -> list[Passage]:
        return list(self.passages)


class LockedSearcher:
    """Serialises retrieval across verifier threads (the local models are not thread-safe)."""

    def __init__(self, inner: Searcher, lock: threading.Lock):
        self.inner = inner
        self.order = inner.order
        self._lock = lock

    def search(self, query: str, k: int | None = None) -> list[Passage]:
        with self._lock:
            return self.inner.search(query, k) if k is not None else self.inner.search(query)


def unverifiable_verdict(inst: Instance, model: str, effort: str, coverage: str) -> Verdict:
    """No evidence (unresolved, unverifiable or missing from the bib): no label, needs review."""
    return Verdict(
        iid=inst.iid,
        label=None,
        confidence=0.0,
        distribution={},
        verbal_confidence=0.0,
        samples=[],
        evidence=[],
        trace=SearchTrace(),
        coverage=coverage,
        model=model,
        effort=effort,
        cost_usd=0.0,
        latency_s=0.0,
    )


class _PipelineState(TypedDict):
    run: LiveRun


def _timed(run: LiveRun, stage: str, t0: float) -> None:
    run.timings[stage] = run.timings.get(stage, 0.0) + time.perf_counter() - t0


def prepare_user_pdfs(run: LiveRun) -> None:
    """Turn ``run.user_pdfs`` into full-text documents (``run.user_docs``) for the cited keys
    in the .bib; record each PDF's status. A PDF without extractable text is left out, so its
    key is fetched as usual."""
    if not run.user_pdfs:
        return
    cited = {k for k in map(run.key_of, run.instances) if k}
    entries = run.bibliography.entries if run.bibliography is not None else {}
    for key, data in run.user_pdfs.items():
        if key not in cited or key not in entries:
            run.user_pdf_status[key] = "not_cited"
            continue
        doc = user_pdf_document(data, title=entries[key].title)
        if doc is None:
            run.user_pdf_status[key] = "no_text"
            continue
        run.user_docs[key] = doc
        run.user_pdf_status[key] = "used"


def build_pipeline_graph(deps: LiveDeps, progress: Progress = _no_progress):
    """Compiled document graph; invoke with ``{"run": LiveRun(...)}``."""

    def extract_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        progress(ProgressEvent("parsing", 0, 1))
        run.bibliography = parse_bib(run.bib)
        ex = extract_from_string(read_tex(run.tex), run.bibliography, doc_name=Path(run.tex).stem)
        run.instances = ex.instances
        run.stats = ex.stats()
        prepare_user_pdfs(run)
        progress(ProgressEvent("parsing", 1, 1, f"{len(ex.instances)} citations"))
        _timed(run, "parsing", t0)
        return {"run": run}

    def resolve_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        settings = ResolveSettings.from_config(run.cfg)
        keys = list(dict.fromkeys(k for k in map(run.key_of, run.instances) if k))
        for n, key in enumerate(keys, 1):
            bib = run.bibliography.entries[key] if run.bibliography else None
            if bib is None:
                continue
            fields = run.bibliography.fields.get(key, {}) if run.bibliography else {}
            res = resolve_deterministic(bib, deps.scholar, fields, settings)
            run.resolutions[key] = res
            run.routes[key] = {"doi": "doi", "search_match": "search"}.get(
                res.status, "needs_agent"
            )
            if run.routes[key] == "needs_agent" and key in run.user_docs:
                run.routes[key] = "unresolved"  # the user's PDF stands in: no agent needed
            progress(ProgressEvent("resolving", n, len(keys), key))
        _timed(run, "resolving", t0)
        return {"run": run}

    def agent_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        settings = AgentSettings.from_config(run.cfg)
        todo = [k for k, r in run.routes.items() if r == "needs_agent"]
        for n, key in enumerate(todo, 1):
            assert run.bibliography is not None
            bib = run.bibliography.entries[key]
            outcome = resolve_with_agent(
                bib,
                deps.client,
                run.run_id,
                deps.scholar,
                extra=run.bibliography.fields.get(key, {}),
                failure=run.resolutions[key].reason,
                entry_type=run.bibliography.entry_types.get(key),
                settings=settings,
            )
            run.resolutions[key] = outcome.resolution
            run.agent[key] = outcome.summary()
            run.routes[key] = (
                "agent" if outcome.resolution.status == "agent_match" else "unresolved"
            )
            progress(ProgressEvent("resolving_agent", n, len(todo), key))
        _timed(run, "resolving_agent", t0)
        return {"run": run}

    def fetch_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        rcfg = run.cfg.get("retrieval", {}) or {}
        bm25 = rcfg.get("bm25", {}) or {}
        rsettings = RetrievalSettings.from_config(rcfg)
        fetchable = ("doi", "search", "agent")
        todo = [
            (k, r)
            for k, r in run.resolutions.items()
            if run.routes.get(k) in fetchable or k in run.user_docs
        ]
        for n, (key, res) in enumerate(todo, 1):
            if run.routes.get(key) in fetchable:
                got = deps.fetcher.fetch(res)
                run.fetched_coverage[key] = got.doc.coverage
                doc, attempts = got.doc, got.attempts
            if key in run.user_docs:
                doc = run.user_docs[key]
                attempts = [{"step": "user_pdf", "url": None, "outcome": "full text (your PDF)"}]
            run.doc_for_key[key] = doc.doc_id
            run.documents[doc.doc_id] = doc
            run.fetch_log[doc.doc_id] = attempts
            if doc.doc_id not in run.searchers:
                if doc.coverage == "full_text":
                    index = deps.index_cache.build(
                        doc,
                        [deps.embedder],
                        k1=bm25.get("k1", 1.5),
                        b=bm25.get("b", 0.75),
                        drop_backmatter=True,
                    )
                    if index.passages:
                        retriever = ScopedRetriever(index, deps.embedder, deps.reranker, rsettings)
                        run.searchers[doc.doc_id] = ScopedSearcher(
                            retriever, live_retrieval_method(run.cfg)
                        )
                elif doc.coverage == "abstract_only":
                    passages = retrievable_passages(doc)
                    if passages:
                        run.searchers[doc.doc_id] = AbstractSearcher(passages)
            progress(ProgressEvent("fetching", n, len(todo), f"{key}: {doc.coverage}"))
        _timed(run, "fetching", t0)
        return {"run": run}

    def retrieve_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        for n, inst in enumerate(run.instances, 1):
            key = run.key_of(inst)
            doc_id = run.doc_for_key.get(key) if key else None
            searcher = run.searchers.get(doc_id) if doc_id else None
            if searcher is None:
                continue
            query = build_query(inst.statement, inst.context)
            run.queries[inst.iid] = query
            run.evidence[inst.iid] = searcher.search(query)
            progress(ProgressEvent("retrieving", n, len(run.instances)))
        _timed(run, "retrieving", t0)
        return {"run": run}

    def estimate_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        progress(ProgressEvent("estimating", 0, 1))
        run.estimate = estimate_paid(run, deps)
        progress(ProgressEvent("estimating", 1, 1))
        _timed(run, "estimating", t0)
        return {"run": run}

    def verify_node(state: _PipelineState) -> dict[str, Any]:
        run = state["run"]
        t0 = time.perf_counter()
        verify_all(run, deps, progress)
        _timed(run, "verifying", t0)
        return {"run": run}

    def after_resolve(state: _PipelineState) -> str:
        run = state["run"]
        needs = any(r == "needs_agent" for r in run.routes.values())
        return "resolve_agent" if run.execute and needs else "fetch"

    def after_retrieve(state: _PipelineState) -> str:
        return "verify" if state["run"].execute else "estimate"

    g = StateGraph(_PipelineState)
    g.add_node("extract", extract_node)
    g.add_node("resolve", resolve_node)
    g.add_node("resolve_agent", agent_node)
    g.add_node("fetch", fetch_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("estimate", estimate_node)
    g.add_node("verify", verify_node)
    g.add_edge(START, "extract")
    g.add_edge("extract", "resolve")
    g.add_conditional_edges(
        "resolve", after_resolve, {"resolve_agent": "resolve_agent", "fetch": "fetch"}
    )
    g.add_edge("resolve_agent", "fetch")
    g.add_edge("fetch", "retrieve")
    g.add_conditional_edges(
        "retrieve", after_retrieve, {"verify": "verify", "estimate": "estimate"}
    )
    g.add_edge("estimate", END)
    g.add_edge("verify", END)
    return g.compile()


def verify_all(run: LiveRun, deps: LiveDeps, progress: Progress = _no_progress) -> None:
    """Steps 5-7 for every citation (paid). Raises SpendNotApproved / BudgetExceeded."""
    cfg = dict(run.cfg)
    effort = (cfg.get("llm", {}) or {}).get("effort", "medium")
    lock = threading.Lock()
    searcher_cache: dict[str, Searcher] = {}

    def searcher_for(inst: Instance) -> Searcher:
        doc_id = run.doc_for_key[run.key_of(inst) or ""]
        if doc_id not in searcher_cache:
            searcher_cache[doc_id] = LockedSearcher(run.searchers[doc_id], lock)
        return searcher_cache[doc_id]

    def coverage(inst: Instance) -> str:
        return run.coverage_of(inst)

    no_loop = {**cfg, "research": {**(cfg.get("research", {}) or {}), "enabled": False}}
    full_graph = build_live_graph(
        cfg, deps.client, run.run_id, searcher_for, model=run.model, coverage=coverage
    )
    abstract_graph = build_live_graph(
        no_loop, deps.client, run.run_id, searcher_for, model=run.model, coverage=coverage
    )
    todo: list[Instance] = []
    for inst in run.instances:
        if inst.iid in run.evidence:
            todo.append(inst)
        else:
            run.verdicts[inst.iid] = unverifiable_verdict(inst, run.model, effort, "unverifiable")
    total = len(todo)
    done = [0]

    def one(inst: Instance) -> tuple[str, Verdict, dict[str, Any]]:
        g = abstract_graph if coverage(inst) == "abstract_only" else full_graph
        out = g.invoke({"instance": inst, "query": run.queries.get(inst.iid)})
        return inst.iid, out["verdict"], research_summary(out["research"])

    workers = max(1, int((cfg.get("live", {}) or {}).get("citation_concurrency", 4)))
    errors: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(one, inst) for inst in todo]
        for f in as_completed(futures):
            try:
                iid, verdict, summary = f.result()
            except BaseException as e:  # noqa: BLE001 - re-raised after the pool stops
                errors.append(e)
                for other in futures:
                    other.cancel()
                continue
            run.verdicts[iid] = verdict
            run.research[iid] = summary
            done[0] += 1
            progress(ProgressEvent("verifying", done[0], total))
    if errors:
        guard = [e for e in errors if isinstance(e, SpendNotApproved | BudgetExceeded)]
        raise (guard or errors)[0]


# --------------------------------------------------------------------------------------------
# Dry-run estimate of the paid steps
# --------------------------------------------------------------------------------------------


def _longest(searcher: Searcher, n: int) -> list[Passage]:
    """The ``n`` longest windowed passages of a paper (a bound on any n-passage evidence set)."""
    if isinstance(searcher, ScopedSearcher):
        r = searcher.retriever
        ps, w = r.index.passages, r.s.neighbour_window
        lengths = sorted(((len(window_text(ps, i, w)), i) for i in range(len(ps))), reverse=True)
        top = sorted(i for _, i in lengths[:n])
        return [
            Passage(pid=ps[i].pid, text=window_text(ps, i, w), section=ps[i].section) for i in top
        ]
    return list(getattr(searcher, "passages", []))[:n]


def _synthetic(n: int, chars: int) -> list[Passage]:
    return [Passage(pid=f"x{i}", text="x" * chars, section="Results") for i in range(n)]


def estimate_paid(run: LiveRun, deps: LiveDeps) -> dict[str, Any]:
    """Expected and worst-case cost (standard API) of the agent fallback, the evidence checks
    and the verifier; cached calls are excluded (``LLMClient.estimate``).

    * agent: per entry that needs it, ``resolution_agent.estimate.expected_turns`` turns
      expected; worst = ``max_tool_calls + 2`` turns of maximal size (``resolve/agent.py``).
    * checks (only with ``research.enabled``): expected = round 1 for every full-text citation
      plus ``research.estimate.assumed_trigger_rate`` of them getting round 2 on a full
      evidence set; worst = two checks on the paper's longest passages.
    * verifier: n samples on the first-round evidence (expected; with the loop on, the trigger
      share on a full evidence set instead); worst = n samples on the cap of the longest
      passages (loop on) or on the first-round evidence (loop off).
    * citations whose entry still needs the agent get synthetic evidence (top_k passages of
      the mean observed length expected; the cap of the longest observed length worst).
    """
    cfg = run.cfg
    client = deps.client
    llm = cfg.get("llm", {}) or {}
    n = int(llm.get("n_samples", 10))
    max_tokens = int(llm.get("max_tokens", 2048))
    effort = llm.get("effort", "medium")
    window = int((cfg.get("retrieval", {}) or {}).get("neighbour_window", 1))
    top_k = int((cfg.get("retrieval", {}) or {}).get("top_k", 5))
    research_on = bool((cfg.get("research", {}) or {}).get("enabled", False))
    rs = ResearchSettings.from_config(cfg)
    p = float(
        ((cfg.get("research", {}) or {}).get("estimate", {}) or {}).get("assumed_trigger_rate", 0.5)
    )
    cap = rs.max_passages if research_on else top_k

    def vreqs(inst: Instance, evidence: list[Passage]):
        return build_requests(
            inst, evidence, run.model, n, max_tokens=max_tokens, effort=effort, window=window
        )

    def creq(state: ResearchState):
        return check_request(
            state, run.model, rs, effort=effort, max_tokens=max_tokens, window=window
        )

    stages: dict[str, dict[str, Any]] = {}

    # Resolution agent
    asettings = AgentSettings.from_config(cfg)
    agent_exp = agent_worst = 0.0
    calls_exp = calls_worst = 0
    for key, route in run.routes.items():
        if route != "needs_agent" or run.bibliography is None:
            continue
        first, expected, worst = estimate_requests(
            run.bibliography.entries[key],
            run.bibliography.fields.get(key, {}),
            run.resolutions[key].reason,
            asettings,
            entry_type=run.bibliography.entry_types.get(key),
            worst_chars_per_token=client.worst_cpt,
        )
        if client.cache.get_sample(first.key) is None:
            agent_exp += client.estimate(expected).usd["standard"]["expected"]
            calls_exp += len(expected)
        agent_worst += client.estimate(worst).usd["standard"]["worst"]
        calls_worst += len(worst)
    stages["resolution agent"] = {
        "calls_expected": calls_exp,
        "calls_worst": calls_worst,
        "expected": agent_exp,
        "worst": agent_worst,
    }

    # Evidence checks and verifier
    lengths = [len(p.text) for ev in run.evidence.values() for p in ev]
    mean_len = int(sum(lengths) / len(lengths)) if lengths else 600
    max_len = max(lengths) if lengths else 2000
    c_exp = c_worst = 0.0
    nc_exp = nc_worst = 0
    v_exp = v_worst = 0.0
    nv_exp = nv_worst = 0
    for inst in run.instances:
        cov = run.coverage_of(inst)
        if cov == "pending":
            ev_exp, ev_worst = _synthetic(top_k, mean_len), _synthetic(cap, max_len)
            e1, e2 = client.estimate(vreqs(inst, ev_exp)), client.estimate(vreqs(inst, ev_worst))
            v_exp += e1.usd["standard"]["expected"]
            v_worst += e2.usd["standard"]["worst"]
            nv_exp += e1.n_to_call
            nv_worst += e2.n_to_call
            if research_on:
                s0 = start(inst, "q", ev_exp, {}, rs)
                ce = client.estimate([creq(s0)])
                cw = client.estimate([creq(_round2(s0, ev_worst))])
                c_exp += ce.usd["standard"]["expected"] * (1 + p)
                c_worst += cw.usd["standard"]["worst"] * rs.max_extra_rounds
                nc_exp += 1
                nc_worst += rs.max_extra_rounds
            continue
        if inst.iid not in run.evidence:
            continue
        first = run.evidence[inst.iid]
        key = run.key_of(inst) or ""
        searcher = run.searchers[run.doc_for_key[key]]
        loop = research_on and cov == "full_text" and rs.max_extra_rounds >= 1
        e_first = client.estimate(vreqs(inst, first))
        if not loop:
            v_exp += e_first.usd["standard"]["expected"]
            v_worst += e_first.usd["standard"]["worst"]
            nv_exp += e_first.n_to_call
            nv_worst += e_first.n_to_call
            continue
        query = run.queries[inst.iid]
        s0 = start(inst, query, first, searcher.order, rs)
        full, _ = merge_evidence(first, searcher.search(query, k=cap), searcher.order, cap)
        worst_ev = _longest(searcher, cap)
        r1 = client.estimate([creq(s0)])
        c_exp += r1.usd["standard"]["expected"]
        c_worst += r1.usd["standard"]["worst"]
        nc_exp += r1.n_to_call
        nc_worst += r1.n_to_call
        if rs.max_extra_rounds >= 2:
            r2e = client.estimate([creq(_round2(s0, full))])
            r2w = client.estimate([creq(_round2(s0, worst_ev))])
            c_exp += p * r2e.usd["standard"]["expected"]
            c_worst += r2w.usd["standard"]["worst"]
            nc_exp += round(p * r2e.n_to_call)
            nc_worst += r2w.n_to_call
        e_full, e_worst = client.estimate(vreqs(inst, full)), client.estimate(vreqs(inst, worst_ev))
        v_exp += (
            p * e_full.usd["standard"]["expected"] + (1 - p) * e_first.usd["standard"]["expected"]
        )
        v_worst += e_worst.usd["standard"]["worst"]
        nv_exp += round(p * e_full.n_to_call + (1 - p) * e_first.n_to_call)
        nv_worst += e_worst.n_to_call
    stages["evidence checks"] = {
        "calls_expected": nc_exp,
        "calls_worst": nc_worst,
        "expected": c_exp,
        "worst": c_worst,
    }
    stages[f"verifier ({n} samples)"] = {
        "calls_expected": nv_exp,
        "calls_worst": nv_worst,
        "expected": v_exp,
        "worst": v_worst,
    }
    total_exp = sum(s["expected"] for s in stages.values())
    total_worst = sum(s["worst"] for s in stages.values())
    return {
        "mode": "standard",
        "model": run.model,
        "research_enabled": research_on,
        "assumed_trigger_rate": p if research_on else None,
        "stages": stages,
        "expected": total_exp,
        "worst": total_worst,
        "approve_usd": approve_amount(total_worst),
        "n_to_call_worst": sum(s["calls_worst"] for s in stages.values()),
    }


def _round2(state: ResearchState, evidence: list[Passage]) -> ResearchState:
    """Stand-in state for a round-2 check (one earlier check and one agent query)."""
    return dataclasses.replace(
        state,
        evidence=tuple(evidence),
        trace=SearchTrace(rounds=[*state.trace.rounds, ("x" * 80, [])]),
        checks=({"round": 1},),
        extra_rounds=1,
    )


def approve_amount(usd: float) -> float:
    """Worst case rounded up to the next cent (what the user is asked to approve)."""
    return math.ceil(usd * 100 - 1e-9) / 100


def research_summary(state: ResearchState | None) -> dict[str, Any]:
    if state is None:
        return {}
    return {
        "extra_rounds": state.extra_rounds,
        "n_checks": len(state.checks),
        "stop_reason": state.stop_reason,
    }


# --------------------------------------------------------------------------------------------
# Running and the CLI
# --------------------------------------------------------------------------------------------


def model_key(cfg: Mapping[str, Any], model: str) -> str:
    for key, name in (cfg.get("models", {}) or {}).items():
        if name == model:
            return key
    return model


def default_run_id(tex: str | Path, cfg: Mapping[str, Any], model: str) -> str:
    stem = re.sub(r"[^a-z0-9]+", "_", Path(tex).stem.lower()).strip("_") or "draft"
    return f"live-{stem}-{model_key(cfg, model)}"


def pdf_suffix(pdfs: Mapping[str, bytes] | None) -> str:
    """``-pdf<6 hex>`` of the user PDFs (key -> bytes), "" without any: added to the run_id so
    an approval covers exactly the PDFs that run."""
    sig = pdfs_signature(pdfs)
    return f"-pdf{sig[:6]}" if sig else ""


def run_pipeline(
    tex: str | Path,
    bib: str | Path,
    run_id: str,
    *,
    cfg: Mapping[str, Any] | None = None,
    deps: LiveDeps | None = None,
    execute: bool = False,
    model: str | None = None,
    progress: Progress = _no_progress,
    user_pdfs: Mapping[str, bytes] | None = None,
) -> LiveRun:
    """Run the document graph. ``execute=False`` (default) does only the free steps and fills
    ``LiveRun.estimate``; ``execute=True`` runs the paid steps (needs an approval).
    ``user_pdfs`` (bib key -> PDF bytes) replace the fetched source of those keys."""
    cfg = cfg or load_config()
    model = model or (cfg.get("llm", {}) or {}).get("model", "claude-haiku-5-5")
    deps = deps or LiveDeps.from_config(cfg)
    run = LiveRun(
        run_id=run_id,
        tex=str(tex),
        bib=str(bib),
        cfg=cfg,
        model=model,
        execute=execute,
        user_pdfs=dict(user_pdfs or {}),
    )
    build_pipeline_graph(deps, progress).invoke({"run": run})
    return run


def dry_run_text(run: LiveRun) -> str:
    s = run.summary()
    r, c = s["routes"], s["coverage"]
    lines = [
        f"== {run.run_id} (dry run: free steps only, no paid call) ==",
        f"model {run.model}  effort medium  standard API  research loop "
        f"{'on' if s['research_enabled'] else 'off'} (configs/base.yaml)",
        f"citations: {s['instances']} in {s['citing_sentences']} sentences; cited works "
        f"{s['cited_works']}; bib entries {s['bib_entries']}",
        f"resolution routes (cited works): doi {r['doi']} · search {r['search']} · needs-agent "
        f"{r['needs_agent']} · unresolved {r['unresolved']} · missing from bib {r['missing_bib']}",
        f"coverage (citations): full_text {c['full_text']} · abstract_only {c['abstract_only']} · "
        f"unverifiable {c['unverifiable']} · pending agent {c['pending']}",
        "sources: " + (", ".join(f"{k} {v}" for k, v in sorted(s["origins"].items())) or "none"),
    ]
    if s["user_pdfs"]:
        lines.append(
            "your PDFs: " + ", ".join(f"{k} {v}" for k, v in sorted(s["user_pdfs"].items()))
        )
    est = run.estimate or {}
    if est:
        lines += [
            "",
            "| paid step | calls expected / worst | expected | worst |",
            "|---|---|---|---|",
        ]
        for name, st in est["stages"].items():
            lines.append(
                f"| {name} | {st['calls_expected']} / {st['calls_worst']} | "
                f"${st['expected']:.4f} | ${st['worst']:.4f} |"
            )
        lines.append(f"| total | | ${est['expected']:.4f} | ${est['worst']:.4f} |")
        lines.append("")
        if est["n_to_call_worst"] == 0:
            lines.append("nothing to call: every paid step is cached; --execute spends nothing.")
        else:
            lines.append(
                f"approve: uv run vericite approve {run.run_id} --max-usd {est['approve_usd']:.2f}"
            )
            lines.append(
                f"then:    uv run python -m vericite.graph {run.tex} {run.bib} "
                f"--run-id {run.run_id} --execute"
            )
    return "\n".join(lines)


def result_text(run: LiveRun) -> str:
    s = run.summary()
    st = s.get("statuses", {})
    c = s["coverage"]
    r = s["routes"]
    return "\n".join(
        [
            f"== {run.run_id} (executed) ==",
            f"citations {s['instances']}: not accurate {st.get('NOT_ACCURATE', 0)} · needs review "
            f"{st.get(aggregate.NEEDS_REVIEW, 0)} · irrelevant {st.get('IRRELEVANT', 0)} · "
            f"accurate {st.get('ACCURATE', 0)} (tau {run.tau})",
            f"routes: doi {r['doi']} · search {r['search']} · agent {r['agent']} · unresolved "
            f"{r['unresolved']} · missing from bib {r['missing_bib']}",
            f"coverage: full_text {c['full_text']} · abstract_only {c['abstract_only']} · "
            f"unverifiable {c['unverifiable']}",
            f"cost ${s.get('cost_usd', 0.0):.4f}  wall-clock {sum(run.timings.values()):.1f} s",
        ]
    )


def details_text(run: LiveRun) -> str:
    """Per cited work (keys, routes, coverage, sources): no draft text."""
    lines = [
        "| key | route | coverage | source | resolved year | citations |",
        "|---|---|---|---|---|---|",
    ]
    per_key = Counter(run.key_of(i) for i in run.instances if run.key_of(i))
    for key, count in per_key.items():
        res = run.resolutions.get(key)
        doc = run.documents.get(run.doc_for_key.get(key, ""))
        pending = run.routes.get(key) == "needs_agent"
        cov = doc.coverage if doc else ("pending" if pending else "unverifiable")
        lines.append(
            f"| {key} | {run.routes.get(key, 'missing_bib')} | {cov} | "
            f"{doc.origin if doc else '-'} | {res.year if res and res.year else '-'} | {count} |"
        )
    if run.verdicts:
        statuses = run.statuses()
        lines += ["", "| citation | status | vote share | coverage |", "|---|---|---|---|"]
        for inst in run.instances:
            v = run.verdicts.get(inst.iid)
            if v is not None:
                lines.append(
                    f"| {inst.iid} | {statuses[inst.iid]} | {v.confidence:.1f} | {v.coverage} |"
                )
    return "\n".join(lines)


def result_rows(run: LiveRun) -> list[dict[str, Any]]:
    """One dict per citation (instance, resolution, verdict, status): the ``--out`` JSONL rows
    and what the history store saves."""
    statuses = run.statuses()
    rows = []
    for inst in run.instances:
        key = run.key_of(inst)
        res = run.resolutions.get(key) if key else None
        doc = run.documents.get(run.doc_for_key.get(key or "", ""))
        v = run.verdicts.get(inst.iid)
        rows.append(
            {
                "iid": inst.iid,
                "cite_key": inst.cite_key,
                "statement": inst.statement,
                "context": inst.context,
                "bib": inst.bib.model_dump() if inst.bib else None,
                "route": run.routes.get(key or "", "missing_bib"),
                "resolution": res.model_dump() if res else None,
                "agent": run.agent.get(key or ""),
                "document": {
                    k: getattr(doc, k)
                    for k in ("doc_id", "title", "origin", "coverage", "oa_url", "oa_version")
                }
                if doc
                else None,
                "status": statuses.get(inst.iid),
                "verdict": v.model_dump() if v else None,
                "research": run.research.get(inst.iid),
            }
        )
    return rows


def write_results(run: LiveRun, out: str | Path) -> None:
    """One JSON line per citation (:func:`result_rows`). Opt-in only."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in result_rows(run):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _print_progress() -> Progress:
    last: dict[str, int] = {}

    def show(e: ProgressEvent) -> None:
        if e.done == e.total or e.stage not in last:
            print(f"  {e.stage}: {e.done}/{e.total}", file=sys.stderr, flush=True)
        last[e.stage] = e.done

    return show


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m vericite.graph", description=__doc__.split("\n")[0]
    )
    ap.add_argument("tex")
    ap.add_argument("bib")
    ap.add_argument("--run-id", help="default live-<tex name>-<model>")
    ap.add_argument("--model", choices=("haiku", "sonnet"), default="haiku")
    ap.add_argument("--execute", action="store_true", help="run the paid steps (needs approval)")
    ap.add_argument("--details", action="store_true", help="per-key table (no draft text)")
    ap.add_argument("--out", help="write per-citation results (JSONL; contains draft sentences)")
    ap.add_argument("--quiet", action="store_true", help="no progress lines")
    ap.add_argument(
        "--save-history",
        action="store_true",
        help="with --execute: save the check to the local history DB (opens in the app)",
    )
    ap.add_argument("--title", help="history title (default: the .tex file name)")
    ap.add_argument(
        "--pdf",
        action="append",
        default=[],
        metavar="KEY=PATH",
        help="your own PDF for a bib key (repeatable); the default run_id gets -pdf<hash>",
    )
    args = ap.parse_args(argv)
    if args.save_history and not args.execute:
        ap.error("--save-history needs --execute (a dry run has no verdicts)")
    user_pdfs: dict[str, bytes] = {}
    for item in args.pdf:
        key, sep, path = item.partition("=")
        if not sep or not key or not Path(path).is_file():
            ap.error(f"--pdf expects KEY=PATH to an existing file, got {item!r}")
        user_pdfs[key] = Path(path).read_bytes()
    cfg = load_config()
    model = cfg["models"][args.model]
    run_id = args.run_id or default_run_id(args.tex, cfg, model) + pdf_suffix(user_pdfs)
    progress = _no_progress if args.quiet else _print_progress()
    try:
        run = run_pipeline(
            args.tex,
            args.bib,
            run_id,
            cfg=cfg,
            execute=args.execute,
            model=model,
            progress=progress,
            user_pdfs=user_pdfs,
        )
    except SpendNotApproved as e:
        print(f"Not approved: {e}\nRun without --execute to see the estimate.", file=sys.stderr)
        return 2
    except BudgetExceeded as e:
        print(f"Budget: {e}", file=sys.stderr)
        return 2
    print(result_text(run) if args.execute else dry_run_text(run))
    if args.details:
        print()
        print(details_text(run))
    if args.out:
        write_results(run, args.out)
        print(f"wrote {len(run.instances)} rows to {args.out}")
    if args.save_history:
        from vericite.store.history import HistoryStore, save_run

        store = HistoryStore.from_config(cfg)
        check_id = save_run(store, run, title=args.title, filename=Path(args.tex).name)
        print(f"saved to history as check {check_id} ({store.path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
