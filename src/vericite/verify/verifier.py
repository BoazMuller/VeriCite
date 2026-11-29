"""Citation verifier (pipeline step 6; plan §2.2, §2.5; D9, D16).

One citation -> ``n`` identical requests (sample_idx 0..n-1) -> ``n`` ``VerifierSample`` objects
-> one ``Verdict`` (majority vote, vote share, verbal confidence).

Evidence ids are checked after parsing: ids that are not in the evidence given to the model
are dropped and counted, not retried (a wrong id does not change the label).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vericite.schemas import Instance, Passage, SearchTrace, Verdict, VerifierSample
from vericite.verify import aggregate
from vericite.verify.llm import LLMRequest, LLMResult
from vericite.verify.prompts import PROMPT_VERSION, verifier_prompt

TASK = "verifier"
OUTPUT_MODEL = "VerifierSample"


def build_requests(
    instance: Instance,
    evidence: Sequence[Passage],
    model: str,
    n: int = 10,
    *,
    max_tokens: int = 4096,
    effort: str = "medium",
    evidence_in_system: bool = False,
    window: int = 1,
) -> list[LLMRequest]:
    """``n`` identical requests (sample_idx 0..n-1) for one citation."""
    system, user = verifier_prompt(
        instance.statement,
        instance.context,
        evidence,
        evidence_in_system=evidence_in_system,
        window=window,
    )
    return [
        LLMRequest(
            task=TASK,
            model=model,
            effort=effort,
            system=tuple(system),
            user=user,
            output_model=OUTPUT_MODEL,
            max_tokens=max_tokens,
            sample_idx=i,
            prompt_version=PROMPT_VERSION,
        )
        for i in range(n)
    ]


def parse_sample(
    sample: VerifierSample | None, evidence_pids: Sequence[str]
) -> tuple[VerifierSample | None, list[str]]:
    """(sample with only known evidence ids, the dropped ids)."""
    if sample is None:
        return None, []
    allowed = set(evidence_pids)
    cited = list(dict.fromkeys(sample.evidence_pids))
    kept = [p for p in cited if p in allowed]
    dropped = [p for p in cited if p not in allowed]
    if dropped or len(cited) != len(sample.evidence_pids):
        sample = sample.model_copy(update={"evidence_pids": kept})
    return sample, dropped


def usage_row(r: LLMResult) -> dict[str, Any]:
    u = r.usage
    return {
        "sample_idx": r.key.sample_idx,
        "valid": r.valid,
        "input_tokens": u.input_tokens,
        "cache_write_tokens": u.cache_write_5m_tokens + u.cache_write_1h_tokens,
        "cache_read_tokens": u.cache_read_tokens,
        "output_tokens": u.output_tokens,
        "thinking_tokens": r.thinking_tokens,
        "cost_usd": r.cost_usd,
        "batch": r.batch,
        "from_cache": r.from_cache,
        "stop_reason": r.stop_reason,
        "attempts": r.attempts,
        "error": r.error,
        "latency_s": r.latency_s,
    }


def make_verdict(
    instance: Instance,
    evidence: Sequence[Passage],
    results: Sequence[LLMResult],
    *,
    model: str,
    effort: str = "medium",
    coverage: str = "full_text",
    query: str = "",
) -> tuple[Verdict, dict[str, Any]]:
    """Verdict for one citation from its sample results, plus per-sample bookkeeping.

    ``Verdict.samples`` holds the valid samples in sample order; the info dict gives their
    sample indices (for first-n subsets), the dropped evidence ids and the usage per sample.
    ``latency_s`` is the slowest sample (the samples run in parallel; None in batch mode -> 0).
    """
    ordered = sorted(results, key=lambda r: r.key.sample_idx)
    pids = [p.pid for p in evidence]
    samples: list[VerifierSample | None] = []
    invalid_pids: list[str] = []
    n_cited = 0
    for r in ordered:
        parsed = r.parsed if r.valid and isinstance(r.parsed, VerifierSample) else None
        s, dropped = parse_sample(parsed, pids)
        if parsed is not None:
            n_cited += len(dict.fromkeys(parsed.evidence_pids))
        invalid_pids += dropped
        samples.append(s)
    label = aggregate.majority_vote(samples)
    verdict = Verdict(
        iid=instance.iid,
        label=label,
        confidence=aggregate.vote_share(samples),
        distribution=aggregate.distribution(samples),
        verbal_confidence=aggregate.verbal_mean(samples),
        samples=aggregate.valid(samples),
        evidence=list(evidence),
        trace=SearchTrace(rounds=[(query, pids)], final_pids=pids),
        coverage=coverage,
        model=model,
        effort=effort,
        cost_usd=sum(r.cost_usd for r in ordered),
        latency_s=max((r.latency_s or 0.0 for r in ordered), default=0.0),
    )
    info = {
        "sample_idx": [
            r.key.sample_idx for r, s in zip(ordered, samples, strict=True) if s is not None
        ],
        "n_samples": len(ordered),
        "n_valid": sum(s is not None for s in samples),
        "invalid_pids": invalid_pids,
        "n_cited_pids": n_cited,
        "error_type": aggregate.majority_error_type(samples),
        "usage": [usage_row(r) for r in ordered],
    }
    return verdict, info
