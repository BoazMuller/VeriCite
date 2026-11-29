"""Haiku resolution fallback agent (pipeline step 2b; plan §2.2, §2.5; D11).

Runs only for bib entries that deterministic resolution (``resolve/deterministic.py``) could not
resolve. Claude Haiku (effort ``medium``) gets the entry, the reason the exact lookup failed and
three client-side search tools (``crossref_search``, ``openalex_search``,
``semantic_scholar_search``; top 5 candidates each). It writes its own queries, compares the
candidates and returns ``ResolutionAnswer{status, candidate_id, reason, mismatch_explanation}``
as structured output. The loop is :meth:`LLMClient.run_tool_loop`: every turn is a cached
request that the spend guard authorizes before it is sent, and at most ``max_tool_calls`` (6)
searches are executed.

Acceptance rules, applied in code (plan §2.5; §8 "wrong resolution"):

1. the chosen ``candidate_id`` must be one the tools actually returned in this run (an invented
   id is rejected);
2. accept if the fuzzy title score >= 80 (same scorer as step 2a) and the year is within +-1 of
   the entry's (an entry without a year passes the year check; an entry without a title never
   passes the title check);
3. otherwise accept only if the agent gave a ``mismatch_explanation``; the explanation is kept
   in ``Resolution.reason`` so the UI shows it next to the bib entry.

Anything else -> ``unresolved``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vericite.resolve.deterministic import title_score
from vericite.resolve.tools import Candidate, Scholar, ToolBox
from vericite.schemas import BibRef, Resolution, ResolutionAnswer
from vericite.verify.llm import LLMClient, LLMRequest, ToolLoopResult
from vericite.verify.prompts import (
    RESOLUTION_TOOL_CAP,
    RESOLUTION_TOOLS,
    RESOLUTION_VERSION,
    resolution_prompt,
)
from vericite.verify.verifier import usage_row

TASK = "resolution"
OUTPUT_MODEL = "ResolutionAnswer"


@dataclass(frozen=True)
class AgentSettings:
    model: str = "claude-haiku-5-5"
    effort: str = "medium"
    max_tool_calls: int = 6
    max_tokens: int = 2048
    n_candidates: int = 5
    title_threshold: float = 80.0
    year_tolerance: int = 1
    # dry-run estimate: expected turns and characters added per turn (assistant + tool result)
    expected_turns: int = 3
    expected_turn_chars: int = 2200

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> AgentSettings:
        a = cfg.get("resolution_agent", {}) or {}
        e = a.get("estimate", {}) or {}
        llm = cfg.get("llm", {}) or {}
        return cls(
            model=a.get("model", "claude-haiku-5-5"),
            effort=llm.get("effort", "medium"),
            max_tool_calls=int(a.get("max_tool_calls", 6)),
            max_tokens=int(a.get("max_tokens", llm.get("max_tokens", 2048))),
            n_candidates=int(a.get("n_candidates", 5)),
            title_threshold=float(a.get("title_threshold", 80)),
            year_tolerance=int(a.get("year_tolerance", 1)),
            expected_turns=int(e.get("expected_turns", 3)),
            expected_turn_chars=int(e.get("turn_chars", 2200)),
        )

    @property
    def max_turns(self) -> int:
        return self.max_tool_calls + 2


@dataclass
class AgentOutcome:
    resolution: Resolution
    answer: ResolutionAnswer | None
    stop: str
    turns: int
    cost_usd: float
    latency_s: float
    calls: list[dict[str, Any]] = field(default_factory=list)  # tool, query, candidate ids
    usage: list[dict[str, Any]] = field(default_factory=list)  # per turn
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.resolution.status,
            "stop": self.stop,
            "turns": self.turns,
            "tool_calls": self.resolution.tool_calls,
            "cost_usd": self.cost_usd,
            "latency_s": self.latency_s,
            "calls": self.calls,
            "answer": self.answer.model_dump() if self.answer else None,
            "error": self.error,
        }


def entry_fields(bib: BibRef, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Plain-text fields of a bib entry for the prompt."""
    out: dict[str, str] = {}
    if bib.title:
        out["title"] = bib.title
    if bib.authors:
        out["author"] = " and ".join(bib.authors)
    if bib.year:
        out["year"] = str(bib.year)
    if bib.doi:
        out["doi"] = bib.doi
    for k, v in (extra or {}).items():
        out.setdefault(k, v)
    return out


def agent_request(
    bib: BibRef,
    extra: Mapping[str, str] | None,
    failure: str | None,
    settings: AgentSettings,
    *,
    entry_type: str | None = None,
) -> LLMRequest:
    system, user = resolution_prompt(
        bib.key,
        entry_fields(bib, extra),
        failure,
        entry_type=entry_type,
        max_calls=settings.max_tool_calls,
    )
    return LLMRequest(
        task=TASK,
        model=settings.model,
        effort=settings.effort,
        system=tuple(system),
        user=user,
        output_model=OUTPUT_MODEL,
        max_tokens=settings.max_tokens,
        sample_idx=0,
        prompt_version=RESOLUTION_VERSION,
        tools=RESOLUTION_TOOLS,
    )


def check_answer(
    bib: BibRef,
    answer: ResolutionAnswer | None,
    candidates: Mapping[str, Candidate],
    settings: AgentSettings,
) -> tuple[Candidate | None, str]:
    """(accepted candidate or None, reason) under the acceptance rules above."""
    if answer is None:
        return None, "the agent gave no valid answer"
    if answer.status != "match" or not answer.candidate_id:
        return None, f"agent: unresolved ({answer.reason})"
    cand = candidates.get(answer.candidate_id.strip())
    if cand is None:
        return None, f"agent chose {answer.candidate_id!r}, which no tool returned"
    score = title_score(bib.title, cand.title) if bib.title else 0.0
    title_ok = bool(bib.title) and score >= settings.title_threshold
    year_ok = bib.year is None or (
        cand.year is not None and abs(cand.year - bib.year) <= settings.year_tolerance
    )
    checks = f"title {score:.0f}, year {cand.year if cand.year is not None else 'unknown'}"
    if title_ok and year_ok:
        return cand, f"agent ({cand.source}, {checks}): {answer.reason}"
    explanation = (answer.mismatch_explanation or "").strip()
    if explanation:
        return cand, (
            f"agent ({cand.source}, {checks}; outside the title/year guardrail, explained: "
            f"{explanation}): {answer.reason}"
        )
    return None, f"agent's candidate failed the guardrail ({checks}) without an explanation"


def resolve_with_agent(
    bib: BibRef,
    client: LLMClient,
    run_id: str,
    scholar: Scholar,
    *,
    extra: Mapping[str, str] | None = None,
    failure: str | None = None,
    entry_type: str | None = None,
    settings: AgentSettings | None = None,
) -> AgentOutcome:
    """Run the agent for one entry (paid; raises SpendNotApproved without an approval)."""
    s = settings or AgentSettings()
    toolbox = ToolBox(scholar, s.n_candidates)
    req = agent_request(bib, extra, failure, s, entry_type=entry_type)
    loop: ToolLoopResult = client.run_tool_loop(
        req,
        lambda call: toolbox.execute(call.name, call.input),
        run_id,
        max_tool_calls=s.max_tool_calls,
        cap_message=RESOLUTION_TOOL_CAP.format(n=s.max_tool_calls),
        max_turns=s.max_turns,
    )
    answer = loop.final if isinstance(loop.final, ResolutionAnswer) else None
    cand, reason = check_answer(bib, answer, toolbox.candidates, s)
    if loop.stop != "answered":
        reason = f"{reason} (loop stopped: {loop.stop}; {loop.error})"
    if cand is not None and cand.doi:
        enriched = scholar.openalex_work(cand.doi)  # free: ids and OA links for the fetch step
        if enriched is not None:
            cand.ids = {**enriched.ids, **cand.ids}
            cand.oa_urls = list(dict.fromkeys([*cand.oa_urls, *enriched.oa_urls]))
    if cand is None:
        res = Resolution(
            cite_key=bib.key, status="unresolved", reason=reason, tool_calls=loop.tool_calls
        )
    else:
        res = Resolution(
            cite_key=bib.key,
            status="agent_match",
            doi=cand.doi,
            title=cand.title,
            year=cand.year,
            oa_urls=list(cand.oa_urls),
            ids=dict(cand.ids),
            reason=reason,
            tool_calls=loop.tool_calls,
        )
    return AgentOutcome(
        resolution=res,
        answer=answer,
        stop=loop.stop,
        turns=len(loop.turns),
        cost_usd=loop.cost_usd,
        latency_s=loop.latency_s,
        calls=toolbox.calls,
        usage=[usage_row(t) for t in loop.turns],
        error=loop.error,
    )


# --------------------------------------------------------------------------------------------
# Dry-run estimate
# --------------------------------------------------------------------------------------------


def _padded(req: LLMRequest, turns: int, assistant_chars: int, result_chars: int) -> LLMRequest:
    """A stand-in for turn ``turns + 1``: ``turns`` earlier tool turns of the given sizes."""
    history: list[dict[str, Any]] = []
    for _ in range(turns):
        history.append(
            {"role": "assistant", "content": [{"type": "text", "text": "x" * assistant_chars}]}
        )
        history.append({"role": "user", "content": [{"type": "text", "text": "x" * result_chars}]})
    return req.model_copy(update={"history": tuple(history)})


def estimate_requests(
    bib: BibRef,
    extra: Mapping[str, str] | None,
    failure: str | None,
    settings: AgentSettings,
    *,
    entry_type: str | None = None,
    worst_chars_per_token: float = 2.5,
    max_result_chars: int = 4000,
) -> tuple[LLMRequest, list[LLMRequest], list[LLMRequest]]:
    """(the real first turn, expected turns, worst-case turns) for one entry.

    Expected: ``expected_turns`` turns, each earlier turn adding ``expected_turn_chars``.
    Worst: ``max_tool_calls + 2`` turns (one search per turn, then the cap message, then the
    answer), each earlier turn adding a full ``max_tokens`` assistant turn and a full tool
    result (``MAX_RESULT_CHARS``). The stand-ins are never sent; they only size the estimate.
    """
    first = agent_request(bib, extra, failure, settings, entry_type=entry_type)
    split = settings.expected_turn_chars
    expected = [
        _padded(first, k, split // 5, split - split // 5) for k in range(settings.expected_turns)
    ]
    worst_assistant = math.ceil(settings.max_tokens * worst_chars_per_token)
    worst = [
        _padded(first, k, worst_assistant, max_result_chars) for k in range(settings.max_turns)
    ]
    return first, expected, worst
