"""E5: does agentic re-search help? Loop off vs loop on (plan §6.2; build step 5).

    uv run python -m vericite.eval.run_experiment e5                    # dry run, both arms
    uv run python -m vericite.eval.run_experiment e5 --arm loop_on      # dry run, one arm
    uv run python -m vericite.eval.run_experiment e5 --execute          # after `vericite approve`

Fixed: Haiku, medium effort, the E1 retriever (BM25 + bge-base -> RRF -> bge-reranker-base ->
top 5, +-1 neighbour), 10 verifier samples. Dev uses all dev citations; ``--final`` the full
test split.

* ``loop_off`` (``e5-<split>-haiku-loopoff``) is the E2 retrieved arm: the prompts are
  identical, so every verifier sample already drawn for E2 comes from the cache ($0 on dev).
* ``loop_on`` (``e5-<split>-haiku-loopon``) starts from the same first-round evidence. The
  evidence-check rounds run as successive Batch API batches across all citations (plan §2.7):
  check round 1 -> local retrieval with the agents' queries -> check round 2 -> retrieval,
  then one verifier batch (10 samples) on the final evidence. Every batch goes through the
  spend guard. Citations whose evidence did not change reuse the cached loop_off samples, and
  a re-run reuses every cached check, so a crashed run resumes without paying twice.

Dry runs print, per stage, the calls and the expected and worst-case cost, then the
``vericite approve`` command. Before the run it is unknown which citations will trigger a
search, so:

* expected = check round 1 for every citation, plus ``research.estimate.assumed_trigger_rate``
  of the citations getting check round 2 and new verifier samples on a full evidence set (the
  first round plus the citing sentence's ranks 6-10); output tokens are the measured means
  (the verifier's as a proxy for the check until the check has its own measurements);
* worst = every check asks for more and every citation ends with the cap of 10 passages,
  bounded by the paper's 10 longest windowed passages, at chars/2.5 and ``max_tokens`` output.

Metrics (plan §6.2 E5, §7): macro-F1 / catch rate overall and on the citations where the first
retrieval missed all gold evidence; Recall@5 of the first round vs the final evidence set (and
the citing sentence's own top 10 as a no-agent control); trigger rate and mean rounds; cost
(verifier + checks) and latency; agent-failure counts for the error analysis (A1 bad query,
A2 premature stop); and the paired bootstrap loop_on - loop_off of ``analysis/compare.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vericite.analysis.compare import compare_pair
from vericite.eval.cls_metrics import accuracy, catch_rate, macro_f1, research_trigger_rate
from vericite.eval.evidence import Evidence, EvidenceBuilder, gold_flags
from vericite.eval.llm_runs import (
    Deps,
    Prepared,
    RunSpec,
    _cfg,
    _dist,
    _fmt_ci,
    _limit,
    _paid_flags,
    _tag,
    _with_cis,
    approve_amount,
    build_rows,
    dry_run_text,
    llm_metrics,
    prepare,
    read_run,
    run_config,
    verdict_metrics,
    verdict_summary,
)
from vericite.eval.retrieval_metrics import hits_at_k
from vericite.eval.run_experiment import log_test_run, make_run_id, resolve_split, write_run
from vericite.eval.stats import bootstrap_ci, paired_bootstrap
from vericite.fetch.segment import window_text
from vericite.research.evidence_check import (
    ResearchSettings,
    ResearchState,
    ScopedSearcher,
    apply_check,
    check_request,
    check_usage,
    merge_evidence,
    needs_check,
    parse_check,
    search,
    start,
    summary,
    wants_search,
)
from vericite.schemas import Instance, Passage, SearchTrace, SourceDocument
from vericite.verify.budget import BudgetExceeded, SpendNotApproved, Usage, cost_usd
from vericite.verify.llm import Estimate, LLMClient, LLMRejected, LLMRequest
from vericite.verify.prompts import EVIDENCE_CHECK_VERSION
from vericite.verify.verifier import build_requests

ARMS: tuple[str, ...] = ("loop_off", "loop_on")
ARM_TAGS = {"loop_off": "loopoff", "loop_on": "loopon"}
EXPECTED_QUERY_CHARS = 60  # dry run: length of an agent query in round-2 check prompts
WORST_QUERY_CHARS = 200


# --------------------------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------------------------


@dataclasses.dataclass
class E5Run:
    spec: RunSpec
    arm: str
    builder: EvidenceBuilder
    client: LLMClient
    settings: ResearchSettings
    batch: bool

    @property
    def llm(self) -> dict[str, Any]:
        return self.spec.cfg.get("llm", {})

    @property
    def window(self) -> int:
        return int(self.spec.cfg.get("retrieval", {}).get("neighbour_window", 1))

    def check_kwargs(self) -> dict[str, Any]:
        return {
            "effort": self.llm.get("effort", "medium"),
            "max_tokens": int(self.llm.get("max_tokens", 2048)),
            "window": self.window,
        }

    def verifier_requests(self, inst: Instance, evidence: Sequence[Passage]) -> list[LLMRequest]:
        return build_requests(
            inst,
            evidence,
            self.spec.model,
            int(self.llm.get("n_samples", 10)),
            max_tokens=int(self.llm.get("max_tokens", 2048)),
            effort=self.llm.get("effort", "medium"),
            window=self.window,
        )


class Searchers:
    """One :class:`ScopedSearcher` per paper (the factory already memoises the indexes)."""

    def __init__(self, builder: EvidenceBuilder):
        self.builder = builder
        self._by_doc: dict[str, ScopedSearcher] = {}

    def __call__(self, inst: Instance) -> ScopedSearcher:
        if inst.doc_id not in self._by_doc:
            self._by_doc[inst.doc_id] = ScopedSearcher(self.builder.retriever_for(inst))
        return self._by_doc[inst.doc_id]


def first_states(run: E5Run, searchers: Searchers) -> dict[str, ResearchState]:
    """State after round 0 for each citation: the E2 retrieved evidence (memoised)."""
    states = {}
    for inst in run.spec.instances:
        ev = run.builder.build(inst, "retrieved")
        states[inst.iid] = start(
            inst, ev.query, ev.passages or [], searchers(inst).order, run.settings
        )
    return states


def run_rounds(
    run: E5Run,
    states: dict[str, ResearchState],
    searchers: Searchers,
    out: Callable[[str], None],
) -> dict[str, ResearchState]:
    """The check rounds as successive batches: round r for every citation still searching,
    then the local retrieval for those that asked for more. Raises the guard's errors."""
    states = dict(states)
    for r in range(1, run.settings.max_extra_rounds + 1):
        active = [iid for iid, s in states.items() if needs_check(s)]
        if not active:
            break
        reqs = [
            check_request(states[iid], run.spec.model, run.settings, **run.check_kwargs())
            for iid in active
        ]
        out(f"{run.spec.run_id}: evidence check round {r} for {len(reqs)} citations")
        results = run.client.run(reqs, run.spec.run_id, batch=run.batch)
        for iid, req, res in zip(active, reqs, results, strict=True):
            states[iid] = apply_check(
                states[iid],
                parse_check(res),
                run.settings,
                prompt_hash=req.prompt_hash,
                usage=check_usage(res),
                error=res.error,
            )
        searching = [iid for iid in active if wants_search(states[iid])]
        out(f"{run.spec.run_id}: round {r}: {len(searching)} citations search again")
        for iid in searching:
            s = states[iid]
            states[iid] = search(s, searchers(s.instance), run.settings)
    return states


# --------------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------------


def longest_passages(searcher: ScopedSearcher, n: int) -> list[Passage]:
    """The ``n`` longest windowed passages of the paper (bound on any n-passage evidence set),
    in document order."""
    r = searcher.retriever
    ps = r.index.passages
    w = r.s.neighbour_window
    lengths = [
        (len(window_text(ps, i, w)) + len(ps[i].section or "main text") + len(ps[i].pid), i)
        for i in range(len(ps))
    ]
    top = sorted(i for _, i in sorted(lengths, reverse=True)[:n])
    return [Passage(pid=ps[i].pid, text=window_text(ps, i, w), section=ps[i].section) for i in top]


def _round2_state(state: ResearchState, evidence: Sequence[Passage], query_chars: int):
    """A stand-in state for a round-2 check (one earlier check, one agent query)."""
    q = "x" * query_chars
    return dataclasses.replace(
        state,
        evidence=tuple(evidence),
        trace=SearchTrace(rounds=[*state.trace.rounds, (q, [])]),
        checks=({"round": 1},),
        extra_rounds=1,
    )


@dataclasses.dataclass
class LoopEstimate:
    n: int
    p_trigger: float
    stages: dict[str, dict[str, Any]]  # stage -> {calls_expected, calls_worst, est_*}
    mode: str

    def total(self, which: str) -> float:
        return sum(s[which] for s in self.stages.values())


def estimate_loop_on(run: E5Run, searchers: Searchers) -> LoopEstimate:
    """Expected and worst cost of the loop_on arm (see the module docstring)."""
    cfg = run.spec.cfg
    p = float(cfg.get("research", {}).get("estimate", {}).get("assumed_trigger_rate", 0.5))
    mode = "batch" if run.batch else "standard"
    cap = run.settings.max_passages
    states = first_states(run, searchers)
    kw = run.check_kwargs()
    model = run.spec.model
    r1, r2_exp, r2_worst, v_same, v_exp, v_worst = [], [], [], [], [], []
    for inst in run.spec.instances:
        s = states[inst.iid]
        searcher = searchers(inst)
        if run.settings.max_extra_rounds >= 1:
            r1.append(check_request(s, model, run.settings, **kw))
        full, _ = merge_evidence(s.evidence, searcher.search(s.queries[0], k=cap), s.order, cap)
        worst_ev = longest_passages(searcher, cap)
        if run.settings.max_extra_rounds >= 2:
            for reqs, ev, chars in (
                (r2_exp, full, EXPECTED_QUERY_CHARS),
                (r2_worst, worst_ev, WORST_QUERY_CHARS),
            ):
                reqs.append(check_request(_round2_state(s, ev, chars), model, run.settings, **kw))
        v_same += run.verifier_requests(inst, s.evidence)
        v_exp += run.verifier_requests(inst, full)
        v_worst += run.verifier_requests(inst, worst_ev)
    est = run.client.estimate
    n = len(run.spec.instances)
    stages: dict[str, dict[str, Any]] = {}
    if r1:
        e = est(r1)
        stages["check round 1"] = {
            "calls_expected": len(r1),
            "calls_worst": len(r1),
            "cached": e.n_cached,
            "expected": e.usd[mode]["expected"],
            "worst": e.usd[mode]["worst"],
            "per_call": e,
        }
    if r2_exp:
        e_exp, e_worst = est(r2_exp), est(r2_worst)
        stages["check round 2"] = {
            "calls_expected": round(p * len(r2_exp)),
            "calls_worst": len(r2_worst),
            "cached": 0,
            "expected": p * e_exp.usd[mode]["expected"],
            "worst": e_worst.usd[mode]["worst"],
            "per_call": e_exp,
        }
    e_same, e_exp, e_worst = est(v_same), est(v_exp), est(v_worst)
    q = p if r1 else 0.0
    stages["verifier"] = {
        "calls_expected": round(q * len(v_exp) + (1 - q) * e_same.n_to_call),
        "calls_worst": len(v_worst),
        "cached": e_same.n_cached,
        "expected": q * e_exp.usd[mode]["expected"] + (1 - q) * e_same.usd[mode]["expected"],
        "worst": e_worst.usd[mode]["worst"],
        "per_call": e_exp,
    }
    return LoopEstimate(n, p, stages, mode)


def _per_call(e: Estimate) -> str:
    k = max(e.n_to_call, 1)
    return (
        f"input {e.input_tokens_expected / k:,.0f} tokens, output "
        f"{e.output_tokens_expected / k:,.0f} ({e.output_source})"
    )


def loop_dry_run_text(run: E5Run, le: LoopEstimate) -> str:
    s = run.settings
    lines = [
        f"== {run.spec.run_id} (dry run) ==",
        (
            f"model {run.spec.model}  effort medium  mode {le.mode}  split {run.spec.split}  "
            f"citations {le.n}"
        ),
        (
            f"loop: <= {s.max_extra_rounds} extra searches, one evidence check before each "
            f"(sample 0, prompt {EVIDENCE_CHECK_VERSION}), evidence cap {s.max_passages} "
            f"passages, then {run.llm.get('n_samples', 10)} verifier samples"
        ),
        (
            "first-round evidence = the E2 retrieved arm; citations whose evidence does not "
            "change reuse its cached verifier samples"
        ),
        "",
        "| stage | calls expected | calls worst | cached | expected | worst |",
        "|---|---|---|---|---|---|",
    ]
    for name, st in le.stages.items():
        lines.append(
            f"| {name} | {st['calls_expected']} | {st['calls_worst']} | {st['cached']} | "
            f"${st['expected']:.4f} | ${st['worst']:.4f} |"
        )
    calls_exp = sum(st["calls_expected"] for st in le.stages.values())
    calls_worst = sum(st["calls_worst"] for st in le.stages.values())
    worst = le.total("worst")
    lines += [
        (f"| total | {calls_exp} | {calls_worst} | | ${le.total('expected'):.4f} | ${worst:.4f} |"),
        "",
        (
            f"expected: trigger rate {le.p_trigger:.2f} (research.estimate.assumed_trigger_rate); "
            "a triggered citation ends with a full evidence set (first round + the citing "
            "sentence's ranks 6-10). worst: every check asks for more and every citation ends "
            "with the cap of passages, bounded by the paper's longest windowed passages; "
            "chars/2.5 and max_tokens output."
        ),
    ]
    for name, st in le.stages.items():
        lines.append(f"tokens/call to call, {name}: {_per_call(st['per_call'])}")
    lines.append(
        f"approve: uv run vericite approve {run.spec.run_id} --max-usd {approve_amount(worst):.2f}"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------


def _research_row(
    state: ResearchState, inst: Instance, doc: SourceDocument, top10: list[str]
) -> dict[str, Any]:
    rec = summary(state)
    gold = set(inst.gold_evidence or [])
    rec["gold_in_first_round"] = bool(gold & set(rec["first_round_pids"])) if gold else None
    rec["gold_in_final"] = bool(gold & set(rec["final_pids"])) if gold else None
    rec["statement_top10"] = top10
    rec["gold_flags_final"] = gold_flags(inst, doc, rec["final_pids"])
    return rec


def execute_arm(
    run: E5Run,
    args: argparse.Namespace,
    out: Callable[[str], None],
    docs: Mapping[str, SourceDocument],
    rows_off: list[dict] | None,
) -> tuple[int, list[dict] | None]:
    spec = run.spec
    searchers = Searchers(run.builder)
    try:
        if run.arm == "loop_on":
            states = run_rounds(run, first_states(run, searchers), searchers, out)
        else:
            states = first_states(run, searchers)
            states = {
                k: dataclasses.replace(s, done=True, stop_reason="loop_off")
                for k, s in states.items()
            }
        items = []
        for inst in spec.instances:
            s = states[inst.iid]
            flags = gold_flags(inst, docs[inst.doc_id], s.evidence_pids)
            ev = Evidence(list(s.evidence), s.queries[0], flags)
            items.append((inst, ev, run.verifier_requests(inst, s.evidence)))
        prep = Prepared(items, [])
        out(f"{spec.run_id}: verifier, {len(prep.requests)} samples")
        results = run.client.run(prep.requests, spec.run_id, batch=run.batch)
    except (SpendNotApproved, BudgetExceeded) as e:
        out(f"NOT RUN {spec.run_id}: {e}")
        if run.arm == "loop_on":
            worst = estimate_loop_on(run, Searchers(run.builder)).total("worst")
        else:
            prep0 = prepare(spec, run.builder)
            worst = run.client.estimate(prep0.requests).usd["batch" if run.batch else "standard"][
                "worst"
            ]
        out(
            f"Ask the user to run in their own terminal:  uv run vericite approve {spec.run_id} "
            f"--max-usd {approve_amount(worst):.2f}  (cached rounds are not billed again)"
        )
        return 1, None
    except LLMRejected as e:
        out(f"FAILED {spec.run_id}: {e}")
        return 1, None
    rows = build_rows(spec, prep, results)
    for row, (inst, _, _) in zip(rows, items, strict=True):
        s = states[inst.iid]
        top10 = searchers(inst).ranked_pids(s.queries[0], 10)
        row["arm"] = run.arm
        row["research"] = _research_row(s, inst, docs[inst.doc_id], top10)
        row["verdict"]["trace"] = s.trace.model_dump()
    metrics = arm_metrics(run, rows, run.client.run_stats(spec.run_id))
    if run.arm == "loop_on" and rows_off is None:
        off_dir = Path(args.results) / make_run_id(
            "e5", spec.split, spec.model_key, arm_tag("loop_off", args)
        )
        if (off_dir / "predictions.jsonl").exists():
            rows_off = read_run(off_dir)[1]
    if run.arm == "loop_on" and rows_off is not None:
        metrics["vs_loop_off"] = paired_vs_off(rows, rows_off, spec.cfg)
    text = e5_summary(run, metrics)
    out_dir = Path(args.results) / spec.run_id
    extra = {
        "e5_arm": run.arm,
        "evidence_check_version": EVIDENCE_CHECK_VERSION,
        "research_settings": dataclasses.asdict(run.settings),
    }
    write_run(out_dir, run_config(spec, args, run.batch, extra), rows, metrics, text)
    out(text)
    out(f"wrote {out_dir}")
    return 0, rows


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------


def _mean(h: Sequence[float]) -> float:
    return float(np.mean(h)) if len(h) else float("nan")


def _price(u: Mapping[str, Any], model: str, pricing: dict, batch: bool) -> float:
    usage = Usage(
        input_tokens=u["input_tokens"],
        output_tokens=u["output_tokens"],
        cache_write_5m_tokens=u["cache_write_tokens"],
        cache_read_tokens=u["cache_read_tokens"],
    )
    return cost_usd(model, usage, pricing, batch)


def agent_failures(rows: Sequence[dict]) -> dict[str, Any]:
    """§7 agent categories, from the traces and the gold evidence.

    * A1 bad re-search query: an extra search that added nothing new to the evidence, or, for
      a citation whose evidence still lacked gold, added no gold sentence.
    * A2 premature stop: the agent said "sufficient" while no gold sentence was in the evidence
      (citations with gold evidence only).
    Also counted: insufficient without a query, failed checks, searches while gold was already
    present (not a failure category, but wasted rounds), gold retrieved but dropped by the cap.
    """
    n_rounds = nothing_new = no_new_gold = gold_missing_rounds = capped_gold = 0
    a1_citations = a2 = a2_den = searched_with_gold = 0
    for r in rows:
        x = r["research"]
        gold = set(r.get("gold_evidence") or [])
        evidence = set(x["first_round_pids"])
        bad = False
        rounds = r["verdict"]["trace"]["rounds"]
        for k, added in enumerate(x["added"], start=1):
            n_rounds += 1
            retrieved = set(rounds[k][1]) if k < len(rounds) else set()
            if not added:
                nothing_new += 1
                bad = True
            if gold and not gold & evidence:
                gold_missing_rounds += 1
                if not gold & set(added):
                    no_new_gold += 1
                    bad = True
                    if gold & retrieved:
                        capped_gold += 1
            evidence |= set(added)
        a1_citations += bad
        for c in x["checks"]:
            seen = set(c["evidence_pids"])
            if gold and c["sufficient"] is True:
                a2_den += 1
                a2 += not gold & seen
            if gold and c["sufficient"] is False and gold & seen:
                searched_with_gold += 1
    stops = Counter(r["research"]["stop_reason"] for r in rows)
    return {
        "a1_bad_query": {
            "citations": a1_citations,
            "extra_rounds": n_rounds,
            "rounds_nothing_new": nothing_new,
            "rounds_gold_missing_before": gold_missing_rounds,
            "rounds_no_new_gold": no_new_gold,
            "rounds_gold_retrieved_but_capped": capped_gold,
        },
        "a2_premature_stop": {
            "citations": a2,
            "sufficient_checks_with_gold": a2_den,
            "rate": a2 / a2_den if a2_den else float("nan"),
        },
        "no_query": stops.get("no_query", 0),
        "check_failed": stops.get("check_failed", 0),
        "searched_with_gold_present": searched_with_gold,
    }


def retrieval_effect(rows: Sequence[dict], boot: Mapping[str, int]) -> dict[str, Any]:
    """Recall@5 of the first round vs the final evidence set (k = None: all 5-10 passages),
    and the citing sentence's own top 10 as a no-agent control, on citations with gold."""
    gold = [r.get("gold_evidence") or None for r in rows]
    keep = [i for i, g in enumerate(gold) if g]
    g = [gold[i] for i in keep]
    first = hits_at_k([rows[i]["research"]["first_round_pids"] for i in keep], g, 5)
    final = hits_at_k([rows[i]["research"]["final_pids"] for i in keep], g, None)
    top10 = hits_at_k([rows[i]["research"].get("statement_top10") or [] for i in keep], g, 10)
    clusters = [rows[i]["doc_id"] for i in keep]
    n, seed = boot.get("n_resamples", 1000), boot.get("seed", 0)

    def ci(h):
        c = bootstrap_ci(_mean, h, n_resamples=n, seed=seed)
        return {"estimate": c.estimate, "ci": [c.lo, c.hi]}

    pb = paired_bootstrap(_mean, (final,), (first,), n_resamples=n, seed=seed)
    pc = paired_bootstrap(_mean, (final,), (first,), n_resamples=n, seed=seed, clusters=clusters)
    sizes = [len(r["research"]["final_pids"]) for r in rows]
    return {
        "n_with_gold": len(keep),
        "recall_first_round_at5": ci(first),
        "recall_final_set": ci(final),
        "recall_statement_top10": ci(top10),
        "final_minus_first": pb.as_dict() | {"cluster_ci": [pc.lo, pc.hi]},
        "n_missed_first_round": int((first == 0).sum()),
        "n_fixed_by_research": int(((first == 0) & (final == 1)).sum()),
        "final_evidence_size": _dist(sizes),
    }


def subset_metrics(rows: Sequence[dict], idx: Sequence[int], boot: dict) -> dict[str, Any]:
    if not idx:
        return {"n": 0}
    yt = [rows[i]["gold_label"] for i in idx]
    yp = [rows[i]["pred_label"] for i in idx]
    cl = [rows[i]["doc_id"] for i in idx]
    return {
        "n": len(idx),
        "macro_f1": _with_cis(macro_f1, yt, yp, cl, boot),
        "catch_rate": _with_cis(catch_rate, yt, yp, cl, boot),
        "accuracy": accuracy(yt, yp),
    }


def missed_idx(rows: Sequence[dict]) -> list[int]:
    """Citations with gold evidence where the first retrieval found none of it."""
    return [i for i, r in enumerate(rows) if r["research"]["gold_in_first_round"] is False]


def research_metrics(rows: Sequence[dict], model: str, cfg: dict) -> dict[str, Any]:
    boot = cfg.get("bootstrap", {"n_resamples": 1000, "seed": 0})
    pricing = cfg["pricing"]
    xs = [r["research"] for r in rows]
    checks = [c for x in xs for c in x["checks"]]
    usage = [c["usage"] for c in checks if c.get("usage")]
    billed = [u for u in usage if u["input_tokens"] or u["output_tokens"]]
    n = max(len(rows), 1)
    std = sum(_price(u, model, pricing, False) for u in billed)
    bat = sum(_price(u, model, pricing, True) for u in billed)
    first_r = [c for c in checks if c["round"] == 1]
    missed = missed_idx(rows)
    hit = [i for i, r in enumerate(rows) if r["research"]["gold_in_first_round"] is True]
    triggered = [i for i, x in enumerate(xs) if x["extra_rounds"] > 0]
    lat_checks = [
        sum((c.get("usage") or {}).get("latency_s") or 0.0 for c in x["checks"]) for x in xs
    ]
    measured = all(
        (c.get("usage") or {}).get("latency_s") is not None for x in xs for c in x["checks"]
    ) and any(r["verdict"]["latency_s"] for r in rows)
    per_citation_latency = [
        x["retrieval_s"] + lc + (r["verdict"]["latency_s"] or 0.0)
        for x, lc, r in zip(xs, lat_checks, rows, strict=True)
    ]
    return {
        "trigger": research_trigger_rate([x["extra_rounds"] for x in xs])
        | {
            "first_check_insufficient": sum(c["sufficient"] is False for c in first_r),
            "n_first_checks": len(first_r),
        },
        "stop_reasons": dict(Counter(x["stop_reason"] for x in xs)),
        "n_checks": len(checks),
        "checks_per_citation": len(checks) / n,
        "retrieval": retrieval_effect(rows, boot),
        "first_round_missed_gold": subset_metrics(rows, missed, boot),
        "first_round_hit_gold": subset_metrics(rows, hit, boot),
        "triggered": subset_metrics(rows, triggered, boot),
        "agent_failures": agent_failures(rows),
        "check_cost": {
            "tokens_per_call": {
                "input": _dist(
                    [
                        u["input_tokens"] + u["cache_write_tokens"] + u["cache_read_tokens"]
                        for u in billed
                    ]
                ),
                "output": _dist([u["output_tokens"] for u in billed]),
                "thinking": _dist([u["thinking_tokens"] for u in billed]),
            },
            "nominal_standard_usd": std,
            "nominal_batch_usd": bat,
            "billed_usd_this_invocation": sum(
                u.get("cost_usd") or 0.0 for u in usage if not u.get("from_cache")
            ),
            "cache_hits": sum(bool(u.get("from_cache")) for u in usage),
        },
        "latency": {
            "extra_retrieval_s": _dist([x["retrieval_s"] for x in xs]),
            "sequential_llm_calls_per_citation": _mean([x["n_checks"] + 1 for x in xs]),
            "measured": measured,
            "per_citation_s": _dist(per_citation_latency) if measured else None,
        },
    }


def arm_metrics(run: E5Run, rows: list[dict], run_stats: dict) -> dict[str, Any]:
    spec = run.spec
    pricing = spec.cfg["pricing"]
    lm = llm_metrics(rows, spec.model, pricing, run_stats)
    rm = research_metrics(rows, spec.model, spec.cfg)
    n = max(len(rows), 1)
    std = lm["cost"]["nominal_standard_usd"] + rm["check_cost"]["nominal_standard_usd"]
    bat = lm["cost"]["nominal_batch_usd"] + rm["check_cost"]["nominal_batch_usd"]
    return {
        "run_id": spec.run_id,
        "split": spec.split,
        "model": spec.model,
        "arm": run.arm,
        "n_instances": len(rows),
        "n_excluded": 0,
        "excluded": [],
        "n_samples_per_citation": int(run.llm.get("n_samples", 10)),
        "verdicts": verdict_metrics(rows, spec.cfg),
        "llm": lm,  # verifier samples only (as in E2-E4)
        "research": rm,
        "cost_total": {
            "nominal_standard_usd": std,
            "nominal_batch_usd": bat,
            "per_50_citation_draft_standard_usd": std / n * 50,
            "per_50_citation_draft_batch_usd": bat / n * 50,
            "billed_usd_this_run": run_stats.get("billed_cost_usd", 0.0),
        },
    }


def paired_vs_off(rows_on: list[dict], rows_off: list[dict], cfg: dict) -> dict[str, Any]:
    """Paired bootstrap loop_on - loop_off (analysis/compare.compare_pair): overall, on the
    citations whose first retrieval missed the gold, and on those where the loop searched."""
    boot = cfg.get("bootstrap", {"n_resamples": 1000, "seed": 0})
    missed = {rows_on[i]["iid"] for i in missed_idx(rows_on)}
    trig = {r["iid"] for r in rows_on if r["research"]["extra_rounds"] > 0}
    out = {"overall": compare_pair(rows_on, rows_off, boot)}
    for name, ids in (("first_round_missed_gold", missed), ("triggered", trig)):
        sub_on = [r for r in rows_on if r["iid"] in ids]
        out[name] = compare_pair(sub_on, rows_off, boot) if sub_on else {"n": 0}
    return out


def e5_summary(run: E5Run, m: dict) -> str:
    spec = dataclasses.replace(
        run.spec, arm="retrieved + re-search loop" if run.arm == "loop_on" else "retrieved"
    )
    lines = [verdict_summary(spec.run_id, spec, m).rstrip(), "", f"## E5 ({run.arm})", ""]
    rm, ct = m["research"], m["cost_total"]
    t, rt = rm["trigger"], rm["retrieval"]
    af = rm["agent_failures"]
    lines += [
        (
            f"Trigger rate {t['trigger_rate']:.3f} (first check insufficient for "
            f"{t['first_check_insufficient']} of {t['n_first_checks']}), mean extra rounds "
            f"{t['mean_extra_rounds']:.2f}, {rm['checks_per_citation']:.2f} checks per citation; "
            f"stop reasons {rm['stop_reasons']}."
        ),
        "",
        "| retrieval (citations with gold) | estimate [95% CI] |",
        "|---|---|",
        f"| Recall@5, first round | {_fmt_ci(rt['recall_first_round_at5'])} |",
        f"| recall of the final evidence set | {_fmt_ci(rt['recall_final_set'])} |",
        f"| recall@10, citing sentence, no agent | {_fmt_ci(rt['recall_statement_top10'])} |",
        "",
        (
            f"Final minus first: {rt['final_minus_first']['diff']:+.3f} "
            f"[{rt['final_minus_first']['lo']:+.3f}, {rt['final_minus_first']['hi']:+.3f}]; "
            f"the first round missed the gold for {rt['n_missed_first_round']} of "
            f"{rt['n_with_gold']}, re-search found it for {rt['n_fixed_by_research']}. "
            f"Final evidence size: mean {rt['final_evidence_size'].get('mean', 0):.1f} passages."
        ),
        "",
        "| subset | n | macro-F1 | catch rate | accuracy |",
        "|---|---|---|---|---|",
    ]
    for name in ("first_round_missed_gold", "first_round_hit_gold", "triggered"):
        s = rm[name]
        if s.get("n"):
            lines.append(
                f"| {name} | {s['n']} | {_fmt_ci(s['macro_f1'])} | {_fmt_ci(s['catch_rate'])} | "
                f"{s['accuracy']:.3f} |"
            )
        else:
            lines.append(f"| {name} | 0 | | | |")
    a1, a2 = af["a1_bad_query"], af["a2_premature_stop"]
    lines += [
        "",
        (
            f"Agent failures (§7): A1 bad query on {a1['citations']} citations "
            f"({a1['rounds_nothing_new']} of {a1['extra_rounds']} extra rounds added nothing new; "
            f"{a1['rounds_no_new_gold']} of {a1['rounds_gold_missing_before']} rounds with gold "
            f"still missing found none, {a1['rounds_gold_retrieved_but_capped']} of them retrieved "
            f"gold that the cap dropped). A2 premature stop: {a2['citations']} of "
            f"{a2['sufficient_checks_with_gold']} 'sufficient' answers on citations with gold had "
            f"no gold in the evidence. No query: {af['no_query']}; failed checks: "
            f"{af['check_failed']}; searches with gold already present: "
            f"{af['searched_with_gold_present']}."
        ),
        "",
        (
            f"Cost, verifier + checks: nominal ${ct['nominal_standard_usd']:.4f} standard / "
            f"${ct['nominal_batch_usd']:.4f} batch; per 50-citation draft "
            f"${ct['per_50_citation_draft_standard_usd']:.3f} / "
            f"${ct['per_50_citation_draft_batch_usd']:.3f}; billed this run "
            f"${ct['billed_usd_this_run']:.4f}. Checks alone: "
            f"${rm['check_cost']['nominal_standard_usd']:.4f} standard."
        ),
        (
            f"Latency: {rm['latency']['sequential_llm_calls_per_citation']:.2f} sequential LLM "
            f"calls per citation; extra retrieval "
            f"{rm['latency']['extra_retrieval_s'].get('mean', 0.0):.3f} s mean"
            + (
                f"; measured per citation median {rm['latency']['per_citation_s']['median']:.1f} s."
                if rm["latency"]["per_citation_s"]
                else " (LLM latency not measured in batch mode; use --no-batch)."
            )
        ),
    ]
    if "vs_loop_off" in m:
        lines += ["", "Paired bootstrap, loop_on - loop_off (95% CI over citations):", ""]
        lines += [
            "| subset | n | metric | on | off | on - off [95% CI] |",
            "|---|---|---|---|---|---|",
        ]
        for name, p in m["vs_loop_off"].items():
            if not p.get("n"):
                continue
            for metric in ("macro_f1", "catch_rate", "accuracy"):
                d = p[metric]
                lines.append(
                    f"| {name} | {p['n']} | {metric} | {d['estimate_a']:.3f} | "
                    f"{d['estimate_b']:.3f} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
                    f"{' *' if d['excludes_zero'] else ''} |"
                )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# Subcommand
# --------------------------------------------------------------------------------------------


def arm_tag(arm: str, args: argparse.Namespace) -> str | None:
    return _tag(
        ARM_TAGS[arm],
        "final" if args.final else None,
        f"smoke{args.limit}" if args.limit else None,
        args.tag,
    )


def run_e5(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    cfg = _cfg(args, "e5")
    split = resolve_split(args.split, args.final)
    insts = _limit(deps.load_instances(split, args.final), args)
    key = cfg.get("model", "haiku")
    model = cfg["models"][key]
    arms = list(ARMS) if args.arm == "all" else [args.arm]
    docs = deps.load_documents()
    builder = EvidenceBuilder(
        docs,
        deps.retriever_factory(cfg, args),
        top_k=args.top_k,
        window=int(cfg.get("retrieval", {}).get("neighbour_window", 1)),
    )
    client = deps.llm_client(cfg, args)
    batch = not args.no_batch
    settings = ResearchSettings.from_config(cfg)
    runs = []
    for arm in arms:
        note = f"all {split} citations; E5 {arm}"
        spec = RunSpec(
            "e5",
            make_run_id("e5", split, key, arm_tag(arm, args)),
            split,
            args.final,
            key,
            model,
            "retrieved",
            insts,
            cfg,
            note,
        )
        runs.append(E5Run(spec, arm, builder, client, settings, batch))
    if not args.execute:
        totals = [0.0, 0.0]
        for run in runs:
            deps.out(f"preparing {run.spec.run_id}: {len(insts)} citations")
            if run.arm == "loop_on":
                le = estimate_loop_on(run, Searchers(builder))
                totals[0] += le.total("expected")
                totals[1] += le.total("worst")
                deps.out(loop_dry_run_text(run, le))
            else:
                prep = prepare(run.spec, builder)
                est = client.estimate(prep.requests)
                mode = "batch" if batch else "standard"
                totals[0] += est.usd[mode]["expected"]
                totals[1] += est.usd[mode]["worst"]
                deps.out(dry_run_text(run.spec, prep, est, batch))
            deps.out("")
        if len(runs) > 1:
            deps.out(
                f"total ({'batch' if batch else 'standard'}): expected ${totals[0]:.4f}, "
                f"worst ${totals[1]:.4f}"
            )
        deps.out("Dry run only: nothing was sent or written. Rerun with --execute once approved.")
        return 0
    status = 0
    rows_off = None
    for run in runs:
        if run.spec.final:
            log_test_run(run.spec.run_id, Path(args.results))
        code, rows = execute_arm(run, args, deps.out, docs, rows_off)
        status = max(status, code)
        if run.arm == "loop_off":
            rows_off = rows
    return status


def add_subcommand(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("e5", help="re-search loop off vs on (paid; dry run default)")
    _paid_flags(p)
    p.add_argument("--arm", default="all", choices=[*ARMS, "all"])
    p.set_defaults(fn=run_e5)
