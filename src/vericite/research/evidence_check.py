"""Evidence-check agent and re-search loop (pipeline step 5; plan §2.2, §2.5, §5 item 6; D8).

After the first retrieval, Claude (same model and effort as the verifier, one call per round,
sample_idx 0) is shown the statement, the trimmed context, the searches run so far and the
evidence gathered so far, and returns ``EvidenceCheck{sufficient, missing, query}``. If the
evidence is insufficient, the paper is searched again with the agent's query, the new passages
are merged in and the next check follows. A bounded policy over states (evidence, round) with
actions {stop, search(q)}:

    retrieve(citing sentence) -> check 1 -> [insufficient] retrieve(q1) -> check 2
        -> [insufficient] retrieve(q2) -> verify

* At most ``max_extra_rounds`` (2) extra searches, so at most 3 retrievals and 2 checks per
  citation. Each check can trigger one search; after the last allowed search the loop goes to
  the verifier without a further check, because that check could not change anything (plan
  §5 item 6 bounds the loop at <= 3 retrievals + 3 checks; this stays inside the bound).
* Evidence is merged deduplicated by pid and capped at ``max_passages`` (10): passages already
  in the evidence are kept first, then the new round's passages in retrieval-rank order until
  the cap; the result is shown in document order.
* A check that fails (no valid response after the client's retries), or an insufficient check
  without a query, stops the loop and the verifier runs on the evidence so far.

Everything here is plain functions on :class:`ResearchState`; ``graph.py`` wires them into the
LangGraph conditional edge (D1) for the live tool, and ``eval/research_runs.py`` runs the same
functions round by round across all citations as successive Batch API batches (plan §2.7).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from vericite.retrieval.pipeline import ScopedRetriever, evidence_passages
from vericite.schemas import EvidenceCheck, Instance, Passage, SearchTrace
from vericite.verify.llm import LLMRequest, LLMResult
from vericite.verify.prompts import EVIDENCE_CHECK_VERSION, evidence_check_prompt
from vericite.verify.verifier import usage_row

TASK = "evidence_check"
OUTPUT_MODEL = "EvidenceCheck"
STOP_REASONS = ("sufficient", "max_rounds", "no_query", "check_failed")


@dataclass(frozen=True)
class ResearchSettings:
    max_extra_rounds: int = 2
    max_passages: int = 10

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> ResearchSettings:
        r = cfg.get("research", {}) or {}
        return cls(
            max_extra_rounds=int(r.get("max_extra_rounds", 2)),
            max_passages=int(r.get("max_evidence_passages", 10)),
        )


@dataclass(frozen=True)
class ResearchState:
    """One citation's evidence and search history. Functions below return new states."""

    instance: Instance
    order: Mapping[str, int]  # pid -> position in the paper (document order)
    evidence: tuple[Passage, ...] = ()
    trace: SearchTrace = field(default_factory=SearchTrace)
    checks: tuple[dict[str, Any], ...] = ()  # one record per check (see apply_check)
    added: tuple[tuple[str, ...], ...] = ()  # pids each extra search added to the evidence
    extra_rounds: int = 0
    pending_query: str | None = None
    done: bool = False
    stop_reason: str | None = None
    retrieval_s: float = 0.0

    @property
    def queries(self) -> list[str]:
        return [q for q, _ in self.trace.rounds]

    @property
    def evidence_pids(self) -> list[str]:
        return [p.pid for p in self.evidence]


class Searcher(Protocol):
    """Scoped retrieval in one paper: ranked top-k passages (sentence +-1 neighbour)."""

    order: Mapping[str, int]

    def search(self, query: str) -> list[Passage]: ...


class ScopedSearcher:
    """:class:`Searcher` over a :class:`ScopedRetriever` (hybrid + rerank, top-k, +-window).

    ``search`` returns the same passages as ``ScopedRetriever.evidence`` but in rank order (the
    merge needs the rank); ``order`` maps each indexed pid to its position in the paper.
    """

    def __init__(self, retriever: ScopedRetriever, method: str = "hybrid_rerank"):
        self.retriever = retriever
        self.method = method
        self.order = {p.pid: i for i, p in enumerate(retriever.index.passages)}

    def ranked_pids(self, query: str, k: int | None = None) -> list[str]:
        ranked = self.retriever.ranked(query, self.method)
        return [self.retriever.index.passages[i].pid for i in ranked[:k]]

    def search(self, query: str, k: int | None = None) -> list[Passage]:
        """Top ``k`` (default: the retriever's top_k) windowed passages, best first."""
        r = self.retriever
        top = r.ranked(query, self.method)[: k or r.s.top_k]
        return [evidence_passages(r.index.passages, [i], r.s.neighbour_window)[0] for i in top]


# --------------------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------------------


def doc_sorted(passages: Sequence[Passage], order: Mapping[str, int]) -> list[Passage]:
    """Passages in document order; pids missing from ``order`` keep their relative order and go
    last."""
    big = len(order) + 1
    keyed = sorted(enumerate(passages), key=lambda t: (order.get(t[1].pid, big), t[0]))
    return [p for _, p in keyed]


def merge_evidence(
    existing: Sequence[Passage],
    new: Sequence[Passage],
    order: Mapping[str, int],
    cap: int = 10,
) -> tuple[list[Passage], list[str]]:
    """(merged evidence in document order, pids added from ``new``).

    Deduplicated by pid. Existing passages are kept first (they are never dropped while the
    cap allows them), then ``new`` passages in the given (rank) order until ``cap`` is reached.
    """
    if cap < 1:
        raise ValueError("cap must be >= 1")
    kept: dict[str, Passage] = {}
    for p in existing:
        if p.pid not in kept and len(kept) < cap:
            kept[p.pid] = p
    added: list[str] = []
    for p in new:
        if len(kept) >= cap:
            break
        if p.pid not in kept:
            kept[p.pid] = p
            added.append(p.pid)
    return doc_sorted(list(kept.values()), order), added


# --------------------------------------------------------------------------------------------
# State transitions
# --------------------------------------------------------------------------------------------


def start(
    instance: Instance,
    query: str,
    passages: Sequence[Passage],
    order: Mapping[str, int],
    settings: ResearchSettings | None = None,
    *,
    retrieval_s: float = 0.0,
) -> ResearchState:
    """State after the first retrieval (``passages`` = the initial top-k evidence)."""
    settings = settings or ResearchSettings()
    evidence, _ = merge_evidence([], passages, order, settings.max_passages)
    pids = [p.pid for p in passages]
    return ResearchState(
        instance=instance,
        order=dict(order),
        evidence=tuple(evidence),
        trace=SearchTrace(rounds=[(query, pids)], final_pids=[p.pid for p in evidence]),
        done=settings.max_extra_rounds < 1,
        stop_reason="max_rounds" if settings.max_extra_rounds < 1 else None,
        retrieval_s=retrieval_s,
    )


def needs_check(state: ResearchState) -> bool:
    return not state.done and state.pending_query is None


def wants_search(state: ResearchState) -> bool:
    return not state.done and state.pending_query is not None


def check_request(
    state: ResearchState,
    model: str,
    settings: ResearchSettings | None = None,
    *,
    effort: str = "medium",
    max_tokens: int = 2048,
    window: int = 1,
) -> LLMRequest:
    """The evidence-check request for the state's next round (one call, sample_idx 0)."""
    settings = settings or ResearchSettings()
    inst = state.instance
    system, user = evidence_check_prompt(
        inst.statement,
        inst.context,
        state.evidence,
        state.queries,
        round_no=len(state.checks) + 1,
        max_rounds=settings.max_extra_rounds,
        window=window,
    )
    return LLMRequest(
        task=TASK,
        model=model,
        effort=effort,
        system=tuple(system),
        user=user,
        output_model=OUTPUT_MODEL,
        max_tokens=max_tokens,
        sample_idx=0,
        prompt_version=EVIDENCE_CHECK_VERSION,
    )


def parse_check(result: LLMResult | None) -> EvidenceCheck | None:
    if result is None or not result.valid or not isinstance(result.parsed, EvidenceCheck):
        return None
    return result.parsed


def check_usage(result: LLMResult | None) -> dict[str, Any] | None:
    """Usage and bookkeeping of one check call (the verifier's per-sample usage row format)."""
    return None if result is None else usage_row(result)


def apply_check(
    state: ResearchState,
    check: EvidenceCheck | None,
    settings: ResearchSettings | None = None,
    *,
    prompt_hash: str | None = None,
    usage: dict[str, Any] | None = None,
    error: str | None = None,
) -> ResearchState:
    """Record a check and decide: stop, or search with the agent's query."""
    settings = settings or ResearchSettings()
    if not needs_check(state):
        raise ValueError("this state does not need a check")
    query = (check.query or "").strip() if check is not None else ""
    record = {
        "round": len(state.checks) + 1,
        "sufficient": check.sufficient if check is not None else None,
        "missing": check.missing if check is not None else None,
        "query": check.query if check is not None else None,
        "evidence_pids": state.evidence_pids,
        "valid": check is not None,
        "error": error,
        "prompt_hash": prompt_hash,
        "usage": usage,
    }
    checks = (*state.checks, record)
    if check is None:
        return dataclasses.replace(state, checks=checks, done=True, stop_reason="check_failed")
    if check.sufficient:
        return dataclasses.replace(state, checks=checks, done=True, stop_reason="sufficient")
    if not query:
        return dataclasses.replace(state, checks=checks, done=True, stop_reason="no_query")
    if state.extra_rounds >= settings.max_extra_rounds:  # not reached with the default routing
        return dataclasses.replace(state, checks=checks, done=True, stop_reason="max_rounds")
    return dataclasses.replace(state, checks=checks, pending_query=query)


def apply_retrieval(
    state: ResearchState,
    passages: Sequence[Passage],
    settings: ResearchSettings | None = None,
    *,
    retrieval_s: float = 0.0,
) -> ResearchState:
    """Merge the passages retrieved with the pending query; stop once the rounds are used up."""
    settings = settings or ResearchSettings()
    if not wants_search(state):
        raise ValueError("this state has no pending search")
    query = state.pending_query or ""
    evidence, added = merge_evidence(state.evidence, passages, state.order, settings.max_passages)
    extra = state.extra_rounds + 1
    trace = SearchTrace(
        rounds=[*state.trace.rounds, (query, [p.pid for p in passages])],
        final_pids=[p.pid for p in evidence],
    )
    done = extra >= settings.max_extra_rounds
    return dataclasses.replace(
        state,
        evidence=tuple(evidence),
        trace=trace,
        added=(*state.added, tuple(added)),
        extra_rounds=extra,
        pending_query=None,
        done=done,
        stop_reason="max_rounds" if done else None,
        retrieval_s=state.retrieval_s + retrieval_s,
    )


def search(state: ResearchState, searcher: Searcher, settings: ResearchSettings | None = None):
    """Run the pending search with ``searcher`` and merge the result (timed)."""
    t0 = time.perf_counter()
    passages = searcher.search(state.pending_query or "")
    return apply_retrieval(state, passages, settings, retrieval_s=time.perf_counter() - t0)


CheckFn = Callable[[ResearchState], tuple[EvidenceCheck | None, dict[str, Any]]]


def run_loop(
    instance: Instance,
    query: str,
    searcher: Searcher,
    check: CheckFn,
    settings: ResearchSettings | None = None,
    *,
    initial: Sequence[Passage] | None = None,
) -> ResearchState:
    """The whole loop for one citation, sequentially (the graph-free equivalent of graph.py).

    ``check(state)`` returns (EvidenceCheck or None, extra fields for :func:`apply_check`).
    ``initial`` = first-round evidence if already retrieved (otherwise ``searcher.search``).
    """
    settings = settings or ResearchSettings()
    t0 = time.perf_counter()
    first = list(initial) if initial is not None else searcher.search(query)
    state = start(
        instance, query, first, searcher.order, settings, retrieval_s=time.perf_counter() - t0
    )
    while not state.done:
        if needs_check(state):
            result, extra = check(state)
            state = apply_check(state, result, settings, **extra)
        elif wants_search(state):
            state = search(state, searcher, settings)
    return state


def summary(state: ResearchState) -> dict[str, Any]:
    """JSON-ready record of a finished loop (stored per citation in E5 predictions)."""
    first = state.trace.rounds[0][1] if state.trace.rounds else []
    return {
        "extra_rounds": state.extra_rounds,
        "n_checks": len(state.checks),
        "stop_reason": state.stop_reason,
        "first_round_pids": list(first),
        "final_pids": state.evidence_pids,
        "added": [list(a) for a in state.added],
        "checks": list(state.checks),
        "retrieval_s": state.retrieval_s,
    }
