"""Verifier experiments: pilot, E0, E2, E3 and E4 (plan §6.2; build step 4).

    uv run python -m vericite.eval.run_experiment pilot              # dry run: both models
    uv run python -m vericite.eval.run_experiment pilot --execute    # after `vericite approve`
    uv run python -m vericite.eval.run_experiment e0                 # free
    uv run python -m vericite.eval.run_experiment e2 --arm all       # dry run, four arms
    uv run python -m vericite.eval.run_experiment e3 --model both
    uv run python -m vericite.eval.run_experiment e4 --source results/e2-dev-haiku-retrieved

Paid subcommands are **dry runs by default**: they build the evidence and the requests, print
run_id, calls (cached / to call), token assumptions and expected / worst cost at standard and
batch prices, plus the ``vericite approve`` command for the user, and write nothing. With
``--execute`` the run goes through ``LLMClient`` (spend guard, cache, Batch API unless
``--no-batch``) and writes ``results/<run_id>/{config.yaml, predictions.jsonl, metrics.json,
summary.md}``.

Instances: dev runs use all dev citations (n = 316), except the pilot (a stratified 50).
With ``--final`` (test), the E2 full_paper arm uses the stratified n = 300 test subset (seed 0);
the other E2 arms use the full test split. E3 uses the full test split (``subset_size: null`` in
``configs/experiments/e3.yaml``, decided 30 Nov 2026); a number there restores the subset.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from vericite.data.citation_integrity import FINE_TO_COARSE, ROOT
from vericite.eval.calibration import (
    IsotonicCalibrator,
    accuracy_at_coverage,
    apply_temperature,
    brier,
    calibration_report,
    confidence_histogram,
    cross_fit,
    ece,
    fit_temperature,
    isotonic_fitter,
    reliability_diagram,
    temperature_fitter,
)
from vericite.eval.cls_metrics import (
    accuracy,
    catch_rate,
    catch_rate_by_fine_label,
    classification_report,
    crosstab,
    macro_f1,
)
from vericite.eval.evidence import ARM_TAGS, ARMS, EvidenceBuilder, load_abstracts
from vericite.eval.run_experiment import (
    CONFIGS,
    RESULTS,
    deep_merge,
    git_sha,
    load_config,
    log_test_run,
    make_run_id,
    resolve_split,
    write_run,
)
from vericite.eval.stats import bootstrap_ci, paired_bootstrap
from vericite.fetch.index import retrievable_passages
from vericite.schemas import LABELS, Instance, SourceDocument, VerifierSample
from vericite.verify import aggregate
from vericite.verify.budget import BudgetExceeded, SpendNotApproved, Usage, cost_usd
from vericite.verify.llm import Estimate, LLMClient, LLMRejected, LLMRequest, LLMResult
from vericite.verify.prompts import PROMPT_VERSION
from vericite.verify.verifier import build_requests, make_verdict

PILOT_SIZE = 50
ASSUMED = {"input_tokens": 2000, "output_tokens": 950, "thinking_tokens": 800}  # plan §15
# Planned paid runs (plan §6.2, §15) for the pilot's cost projection: (name, calls, arm).
PROJECTED_RUNS = {
    "haiku": [
        ("E2 retrieved + oracle, test + dev", (606 + 316) * 2 * 10, "retrieved"),
        ("E2 abstract only, test", 606 * 10, "abstract_only"),
        ("E2 full paper, test n=300", 300 * 10, "full_paper"),
    ],
    "sonnet": [("E3 Sonnet, test n=300", 300 * 10, "retrieved")],
}


# --------------------------------------------------------------------------------------------
# Dependencies (injectable for tests)
# --------------------------------------------------------------------------------------------


def _default_instances(split: str, allow_test: bool) -> list[Instance]:
    from vericite.data.citation_integrity import load_instances

    return load_instances(split, allow_test=allow_test)


def _default_documents() -> dict[str, SourceDocument]:
    from vericite.data.citation_integrity import load_documents

    return load_documents()


def _default_retrievers(cfg: dict, args: argparse.Namespace):
    from vericite.eval.evidence import default_retriever_factory

    return default_retriever_factory(cfg, cache_root=getattr(args, "cache_root", None))


def _default_client(cfg: dict, args: argparse.Namespace) -> LLMClient:
    if getattr(args, "cache_db", None):
        cfg = deep_merge(cfg, {"llm": {"cache_db": args.cache_db}})
    if getattr(args, "batch_max_requests", None):
        cfg = deep_merge(cfg, {"llm": {"batch": {"max_requests": args.batch_max_requests}}})
    return LLMClient(cfg)


def _default_nli(cfg: dict, args: argparse.Namespace):
    from vericite.verify.nli import NLIClassifier

    return NLIClassifier.from_config(cfg, device=getattr(args, "device", None))


@dataclass
class Deps:
    load_instances: Callable[[str, bool], list[Instance]] = _default_instances
    load_documents: Callable[[], dict[str, SourceDocument]] = _default_documents
    retriever_factory: Callable[[dict, argparse.Namespace], Any] = _default_retrievers
    llm_client: Callable[[dict, argparse.Namespace], LLMClient] = _default_client
    nli: Callable[[dict, argparse.Namespace], Any] = _default_nli
    out: Callable[[str], None] = field(default=lambda m: print(m, flush=True))


# --------------------------------------------------------------------------------------------
# Subsets and run ids
# --------------------------------------------------------------------------------------------


def stratified_subset(instances: Sequence[Instance], n: int, seed: int = 0) -> list[Instance]:
    """n instances stratified by gold label (largest-remainder allocation), drawn with a seeded
    shuffle per label, returned in the original order. Deterministic for a given seed."""
    if n >= len(instances):
        return list(instances)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, inst in enumerate(instances):
        groups[inst.gold_label or ""].append(i)
    order = sorted(groups, key=lambda lab: (LABELS.index(lab) if lab in LABELS else 99, lab))
    quotas = {lab: n * len(groups[lab]) / len(instances) for lab in order}
    counts = {lab: math.floor(q) for lab, q in quotas.items()}
    for lab in sorted(order, key=lambda lab: -(quotas[lab] - counts[lab]))[
        : n - sum(counts.values())
    ]:
        counts[lab] += 1
    rng = np.random.default_rng(seed)
    keep: set[int] = set()
    for lab in order:
        idx = list(groups[lab])
        rng.shuffle(idx)
        keep.update(idx[: counts[lab]])
    return [inst for i, inst in enumerate(instances) if i in keep]


def _tag(*parts: str | None) -> str | None:
    t = "-".join(p for p in parts if p)
    return t or None


def approve_amount(usd: float) -> float:
    """Worst case rounded up to the next cent (what the user is asked to approve)."""
    return math.ceil(usd * 100 - 1e-9) / 100


# --------------------------------------------------------------------------------------------
# One verifier run
# --------------------------------------------------------------------------------------------


@dataclass
class RunSpec:
    experiment: str
    run_id: str
    split: str
    final: bool
    model_key: str
    model: str
    arm: str
    instances: list[Instance]
    cfg: dict
    note: str = ""


@dataclass
class Prepared:
    items: list[tuple[Instance, Any, list[LLMRequest]]]  # (instance, Evidence, requests)
    excluded: list[str]  # iids without evidence for this arm

    @property
    def requests(self) -> list[LLMRequest]:
        return [r for _, _, reqs in self.items for r in reqs]


def prepare(spec: RunSpec, builder: EvidenceBuilder) -> Prepared:
    llm = spec.cfg.get("llm", {})
    n = int(llm.get("n_samples", 10))
    items, excluded = [], []
    for inst in spec.instances:
        ev = builder.build(inst, spec.arm)
        if ev.passages is None:
            excluded.append(inst.iid)
            continue
        reqs = build_requests(
            inst,
            ev.passages,
            spec.model,
            n,
            max_tokens=int(llm.get("max_tokens", 4096)),
            effort=llm.get("effort", "medium"),
            evidence_in_system=spec.arm == "full_paper",
            window=int(spec.cfg.get("retrieval", {}).get("neighbour_window", 1)),
        )
        items.append((inst, ev, reqs))
    return Prepared(items, excluded)


def dry_run_text(spec: RunSpec, prep: Prepared, est: Estimate, batch: bool) -> str:
    n_inst = len(prep.items)
    n_samples = len(prep.items[0][2]) if prep.items else 0
    per = max(est.n_to_call, 1)
    mode = "batch" if batch else "standard"
    worst = est.usd["batch" if batch else "standard"]["worst"]
    lines = [
        f"== {spec.run_id} (dry run) ==",
        f"model {spec.model}  effort medium  mode {mode}  arm {spec.arm}  split {spec.split}",
        (
            f"instances {n_inst} x samples {n_samples} = {est.n_calls} calls "
            f"(cached {est.n_cached}, to call {est.n_to_call})"
        ),
    ]
    if spec.note:
        lines.append(spec.note)
    if prep.excluded:
        lines.append(f"excluded (no evidence for this arm): {len(prep.excluded)}")
    flags = [ev.flags for _, ev, _ in prep.items]
    if spec.arm == "oracle":
        lines.append(
            f"oracle fallback to retrieved: {sum(f.get('oracle_fallback', False) for f in flags)}"
        )
    a, usd = est.assumptions, est.usd
    lines += [
        (
            f"input tokens/call: expected {est.input_tokens_expected / per:,.0f} "
            f"(chars/{a['chars_per_token']} + {a['overhead_tokens']}), "
            f"worst {est.input_tokens_worst / per:,.0f} "
            f"(chars/{a['worst_chars_per_token']} + {a['overhead_tokens']}); "
            f"mean prompt {est.prompt_chars_mean:,.0f} chars"
        ),
        (
            f"output tokens/call: expected {est.output_tokens_expected / per:,.0f} "
            f"({est.output_source}), worst {est.output_tokens_worst / per:,.0f} (max_tokens)"
        ),
        "",
        "| price | expected | worst |",
        "|---|---|---|",
        f"| standard | ${usd['standard']['expected']:.4f} | ${usd['standard']['worst']:.4f} |",
        f"| batch | ${usd['batch']['expected']:.4f} | ${usd['batch']['worst']:.4f} |",
        "",
    ]
    no_hits = usd["batch" if batch else "standard"]["expected_no_cache_hits"]
    if no_hits > usd["batch" if batch else "standard"]["expected"] + 1e-9:
        lines.append(
            f"expected assumes prompt-cache reads after the first request per paper; "
            f"with no cache hits it is ${no_hits:.4f} ({mode})."
        )
    if est.n_to_call == 0:
        lines.append("nothing to call: every sample is cached; --execute spends nothing.")
    else:
        lines.append(
            f"approve: uv run vericite approve {spec.run_id} --max-usd {approve_amount(worst):.2f}"
        )
    return "\n".join(lines)


def _ci(ci) -> dict[str, Any]:
    return {"estimate": ci.estimate, "ci": [ci.lo, ci.hi], "n_nan": ci.n_nan}


def _with_cis(
    fn: Callable, y_true: Sequence, y_pred: Sequence, clusters: Sequence, boot: dict
) -> dict:
    n, seed = boot.get("n_resamples", 1000), boot.get("seed", 0)
    plain = bootstrap_ci(fn, list(y_true), list(y_pred), n_resamples=n, seed=seed)
    clus = bootstrap_ci(
        fn, list(y_true), list(y_pred), n_resamples=n, seed=seed, clusters=list(clusters)
    )
    return {
        "estimate": plain.estimate,
        "ci": [plain.lo, plain.hi],
        "cluster_ci": [clus.lo, clus.hi],
    }


def _dist(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "total": float(a.sum()),
    }


def nominal_cost(rows: Sequence[dict], model: str, pricing: dict, batch: bool) -> float:
    """Cost of the stored samples' usage at standard or batch prices (cache hits included)."""
    total = 0.0
    for r in rows:
        for u in r["usage"]:
            usage = Usage(
                input_tokens=u["input_tokens"],
                output_tokens=u["output_tokens"],
                cache_write_5m_tokens=u["cache_write_tokens"],
                cache_read_tokens=u["cache_read_tokens"],
            )
            total += cost_usd(model, usage, pricing, batch)
    return total


def verdict_metrics(rows: Sequence[dict], cfg: dict) -> dict[str, Any]:
    """M2-M4, M5/M6 (vote share and verbal), M10 and the ETIQUETTE-excluded view."""
    boot = cfg.get("bootstrap", {"n_resamples": 1000, "seed": 0})
    bins = cfg.get("calibration_bins", 10)
    y_true = [r["gold_label"] for r in rows]
    y_pred = [r["pred_label"] for r in rows]
    fine = [r["gold_fine_label"] for r in rows]
    clusters = [r["doc_id"] for r in rows]
    correct = [float(t == p) for t, p in zip(y_true, y_pred, strict=True)]
    out: dict[str, Any] = {
        "classification": classification_report(y_true, y_pred),
        "macro_f1": _with_cis(macro_f1, y_true, y_pred, clusters, boot),
        "catch_rate": _with_cis(catch_rate, y_true, y_pred, clusters, boot),
        "n_no_label": sum(p is None for p in y_pred),
    }
    keep = [i for i, f in enumerate(fine) if f != "ETIQUETTE"]
    yt = [y_true[i] for i in keep]
    yp = [y_pred[i] for i in keep]
    cl = [clusters[i] for i in keep]
    out["no_etiquette"] = {
        "n": len(keep),
        "macro_f1": _with_cis(macro_f1, yt, yp, cl, boot) if keep else None,
        "catch_rate": _with_cis(catch_rate, yt, yp, cl, boot) if keep else None,
    }
    out["catch_rate_by_fine_label"] = catch_rate_by_fine_label(fine, y_pred, FINE_TO_COARSE)
    out["fine_label_x_error_type"] = {
        str(k): {str(kk): vv for kk, vv in v.items()}
        for k, v in crosstab(fine, [r.get("error_type") or "none" for r in rows]).items()
    }
    out["calibration"] = {
        "vote_share": calibration_report([r["confidence"] for r in rows], correct, bins),
        "verbal": calibration_report([r["verbal_confidence"] for r in rows], correct, bins),
    }
    return out


def llm_metrics(
    rows: Sequence[dict], model: str, pricing: dict, run_stats: dict, draft_size: int = 50
) -> dict[str, Any]:
    usage = [u for r in rows for u in r["usage"]]
    billed = [u for u in usage if u["input_tokens"] or u["output_tokens"]]
    n = max(len(rows), 1)
    std = nominal_cost(rows, model, pricing, batch=False)
    bat = nominal_cost(rows, model, pricing, batch=True)
    lat = [r["verdict"]["latency_s"] for r in rows if r["verdict"]["latency_s"]]
    n_cited = sum(r["n_cited_pids"] for r in rows)
    n_invalid_pids = sum(len(r["invalid_pids"]) for r in rows)
    n_samples = sum(r["n_samples"] for r in rows)
    return {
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
        "cost": {
            "actual_usd_this_run": run_stats.get("billed_cost_usd", 0.0),
            "nominal_standard_usd": std,
            "nominal_batch_usd": bat,
            f"per_{draft_size}_citation_draft_standard_usd": std / n * draft_size,
            f"per_{draft_size}_citation_draft_batch_usd": bat / n * draft_size,
        },
        "cache_hits": sum(u["from_cache"] for u in usage),
        "n_samples": n_samples,
        "n_valid_samples": sum(r["n_valid"] for r in rows),
        "failed_samples": n_samples - sum(r["n_valid"] for r in rows),
        "invalid_evidence_id_rate": n_invalid_pids / n_cited if n_cited else 0.0,
        "median_latency_s": float(np.median(lat)) if lat else None,
        "attempts": run_stats,
    }


def measured_vs_assumed(
    rows: Sequence[dict], model: str, pricing: dict, cfg: dict
) -> dict[str, Any]:
    """Pilot: measured tokens per call against the plan's assumptions (§15), and the measured
    characters per input token, for updating the estimates.

    ``measured_chars_per_token`` divides prompt characters by measured input tokens minus the
    assumed overhead; ``fit`` regresses input tokens on prompt characters across calls, which
    estimates the fixed overhead (system scaffolding, output schema) and chars/token jointly.
    """
    calls = [
        (r["prompt_chars"], u)
        for r in rows
        for u in r["usage"]
        if u["input_tokens"] or u["output_tokens"]
    ]
    if not calls:
        return {}
    chars = np.array([c for c, _ in calls], dtype=float)
    inp = np.array(
        [u["input_tokens"] + u["cache_write_tokens"] + u["cache_read_tokens"] for _, u in calls],
        dtype=float,
    )
    est = cfg.get("llm", {}).get("estimate", {})
    overhead = est.get("overhead_tokens", 300)

    def call_cost(u: dict) -> float:
        usage = Usage(
            input_tokens=u["input_tokens"],
            output_tokens=u["output_tokens"],
            cache_write_5m_tokens=u["cache_write_tokens"],
            cache_read_tokens=u["cache_read_tokens"],
        )
        return cost_usd(model, usage, pricing)

    assumed = Usage(input_tokens=ASSUMED["input_tokens"], output_tokens=ASSUMED["output_tokens"])
    fit = None
    if len(set(chars.tolist())) >= 2:
        slope, intercept = np.polyfit(chars, inp, 1)
        if slope > 0:
            fit = {"chars_per_token": float(1 / slope), "overhead_tokens": float(intercept)}
    return {
        "n_calls": len(calls),
        "input_tokens": {
            "measured_mean": float(inp.mean()),
            "assumed": ASSUMED["input_tokens"],
            "heuristic_mean": float(chars.mean() / est.get("chars_per_token", 3.5) + overhead),
        },
        "output_tokens": {
            "measured_mean": statistics.fmean(u["output_tokens"] for _, u in calls),
            "assumed": ASSUMED["output_tokens"],
        },
        "thinking_tokens": {
            "measured_mean": statistics.fmean(u["thinking_tokens"] for _, u in calls),
            "assumed": ASSUMED["thinking_tokens"],
        },
        "measured_chars_per_token": float(chars.sum() / max((inp - overhead).sum(), 1.0)),
        "fit": fit,
        "cost_per_call_standard": {
            "measured": statistics.fmean(call_cost(u) for _, u in calls),
            "assumed": cost_usd(model, assumed, pricing),
        },
    }


def project_costs(
    model_key: str,
    model: str,
    mva: dict,
    pricing: dict,
    full_paper_chars: float | None,
    overhead: int,
) -> list[dict[str, Any]]:
    """Cost of the planned runs (plan §15 lines) at the measured tokens per call."""
    if not mva:
        return []
    inp = mva["input_tokens"]["measured_mean"]
    out = mva["output_tokens"]["measured_mean"]
    cpt = mva["measured_chars_per_token"]
    rows = []
    for name, calls, arm in PROJECTED_RUNS.get(model_key, []):
        per_in = inp
        basis = "measured retrieved-arm input"
        if arm == "full_paper" and full_paper_chars:
            per_in = full_paper_chars / cpt + overhead
            basis = f"dev full-paper prompts at {cpt:.2f} chars/token, no prompt-cache discount"
        u = Usage(input_tokens=round(per_in), output_tokens=round(out))
        rows.append(
            {
                "run": name,
                "calls": calls,
                "input_tokens_per_call": per_in,
                "output_tokens_per_call": out,
                "basis": basis,
                "standard_usd": calls * cost_usd(model, u, pricing),
                "batch_usd": calls * cost_usd(model, u, pricing, batch=True),
            }
        )
    return rows


def _fmt_ci(m: dict | None) -> str:
    if not m:
        return "n/a"
    return f"{m['estimate']:.3f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"


def verdict_summary(run_id: str, spec: RunSpec, metrics: dict) -> str:
    vm, lm = metrics["verdicts"], metrics["llm"]
    att = lm["attempts"]
    cost = lm["cost"]
    lines = [
        f"# {run_id}",
        "",
        (
            f"{spec.model}, medium effort, evidence = {spec.arm}, split = {spec.split}; "
            f"n = {metrics['n_instances']} citations ({metrics['n_excluded']} excluded), "
            f"{metrics['n_samples_per_citation']} samples each. 95% bootstrap CIs over citations "
            "(cluster-by-article CIs in metrics.json)."
        ),
        "",
        "| metric | estimate [95% CI] |",
        "|---|---|",
        f"| macro-F1 | {_fmt_ci(vm['macro_f1'])} |",
        f"| catch rate (NOT_ACCURATE recall) | {_fmt_ci(vm['catch_rate'])} |",
        f"| macro-F1 without ETIQUETTE | {_fmt_ci(vm['no_etiquette']['macro_f1'])} |",
        f"| catch rate without ETIQUETTE | {_fmt_ci(vm['no_etiquette']['catch_rate'])} |",
        f"| accuracy | {vm['classification']['accuracy']:.3f} |",
        f"| ECE (10 bins), vote share | {vm['calibration']['vote_share']['ece']:.3f} |",
        f"| ECE (10 bins), verbal | {vm['calibration']['verbal']['ece']:.3f} |",
        (
            f"| accuracy at 80% coverage (vote share) | "
            f"{vm['calibration']['vote_share']['accuracy_at_80_coverage']:.3f} |"
        ),
        "",
        (
            f"Cost: ${cost['actual_usd_this_run']:.4f} actually billed in this run; nominal "
            f"${cost['nominal_standard_usd']:.4f} standard / "
            f"${cost['nominal_batch_usd']:.4f} batch; "
            f"per 50-citation draft ${cost['per_50_citation_draft_standard_usd']:.3f} standard / "
            f"${cost['per_50_citation_draft_batch_usd']:.3f} batch."
        ),
        "",
        "| tokens per call | mean | median | p95 |",
        "|---|---|---|---|",
    ]
    for k, d in lm["tokens_per_call"].items():
        if d.get("n"):
            lines.append(f"| {k} | {d['mean']:.0f} | {d['median']:.0f} | {d['p95']:.0f} |")
    lines += [
        "",
        (
            f"Samples: {lm['n_valid_samples']}/{lm['n_samples']} valid, "
            f"{lm['cache_hits']} from cache. "
            f"Attempts this run: {att['n_billed_attempts']} billed; validation-retry rate "
            f"{att['validation_retry_rate']:.3f}, truncation rate {att['truncation_rate']:.3f}, "
            f"refusal rate {att['refusal_rate']:.3f}, API retries {att['n_api_retries']}; "
            f"invalid evidence-id rate {lm['invalid_evidence_id_rate']:.3f}."
        ),
    ]
    if "oracle" in metrics:
        o = metrics["oracle"]
        lines += [
            "",
            (
                f"Oracle: {o['n_fallback']} citations fell back to retrieved evidence (no gold). "
                f"Gold-evidence-only subset (n = {o['gold_only']['n']}): macro-F1 "
                f"{_fmt_ci(o['gold_only']['macro_f1'])}, macro-F1 over the labels present "
                f"{o['gold_only']['macro_f1_present_labels']:.3f}."
            ),
        ]
    if "abstract" in metrics:
        a = metrics["abstract"]
        lines += [
            "",
            f"Abstract sources: {a['sources']}; excluded (no abstract): {a['n_missing']}.",
        ]
    if metrics.get("pilot"):
        p = metrics["pilot"]
        m = p["measured_vs_assumed"]
        if m:
            lines += [
                "",
                "Measured vs assumed (plan §15), per call:",
                "",
                "| | measured mean | assumed |",
                "|---|---|---|",
                (
                    f"| input tokens | {m['input_tokens']['measured_mean']:.0f} | "
                    f"{m['input_tokens']['assumed']} "
                    f"(heuristic {m['input_tokens']['heuristic_mean']:.0f}) |"
                ),
                (
                    f"| output tokens | {m['output_tokens']['measured_mean']:.0f} | "
                    f"{m['output_tokens']['assumed']} |"
                ),
                (
                    f"| thinking tokens | {m['thinking_tokens']['measured_mean']:.0f} | "
                    f"{m['thinking_tokens']['assumed']} |"
                ),
                (
                    f"| cost, standard | ${m['cost_per_call_standard']['measured']:.5f} | "
                    f"${m['cost_per_call_standard']['assumed']:.5f} |"
                ),
                "",
                f"Measured characters per input token: {m['measured_chars_per_token']:.2f}"
                + (
                    f"; fit: {m['fit']['chars_per_token']:.2f} chars/token + "
                    f"{m['fit']['overhead_tokens']:.0f} overhead tokens."
                    if m.get("fit")
                    else "."
                ),
            ]
        if p["projection"]:
            lines += ["", "| projected run | calls | standard | batch |", "|---|---|---|---|"]
            for r in p["projection"]:
                lines.append(
                    f"| {r['run']} | {r['calls']} | ${r['standard_usd']:.2f} | "
                    f"${r['batch_usd']:.2f} |"
                )
    cm = vm["classification"]["confusion_matrix"]
    lines += [
        "",
        "Confusion matrix (rows gold, columns predicted):",
        "",
        "| | " + " | ".join(LABELS) + " |",
    ]
    lines.append("|---|" + "---|" * len(LABELS))
    for lab, row in zip(LABELS, cm, strict=True):
        lines.append(f"| {lab} | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"


def run_config(
    spec: RunSpec, args: argparse.Namespace, batch: bool, extra: dict | None = None
) -> dict:
    return spec.cfg | {
        "run": {
            "run_id": spec.run_id,
            "experiment": spec.experiment,
            "split": spec.split,
            "final": spec.final,
            "model": spec.model,
            "model_key": spec.model_key,
            "arm": spec.arm,
            "batch": batch,
            "limit": getattr(args, "limit", None),
            "top_k": getattr(args, "top_k", None),
            "prompt_version": PROMPT_VERSION,
            "git_sha": git_sha(),
            "python": platform.python_version(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "instance_ids": [i.iid for i in spec.instances],
            **(extra or {}),
        }
    }


def build_rows(spec: RunSpec, prep: Prepared, results: Sequence[LLMResult]) -> list[dict]:
    by_key = {r.key: res for r, res in zip(prep.requests, results, strict=True)}
    rows = []
    for inst, ev, reqs in prep.items:
        res = [by_key[r.key] for r in reqs]
        verdict, info = make_verdict(
            inst,
            ev.passages,
            res,
            model=spec.model,
            effort=spec.cfg.get("llm", {}).get("effort", "medium"),
            coverage="abstract_only" if spec.arm == "abstract_only" else "full_text",
            query=ev.query,
        )
        vd = verdict.model_dump()
        if spec.arm == "full_paper":  # the whole paper per row would bloat predictions.jsonl
            vd["evidence"] = []
            vd["trace"]["rounds"] = [(ev.query, [])]
        rows.append(
            {
                "iid": inst.iid,
                "doc_id": inst.doc_id,
                "statement": inst.statement,
                "gold_label": inst.gold_label,
                "gold_fine_label": inst.gold_fine_label,
                "gold_evidence": inst.gold_evidence or [],
                "arm": spec.arm,
                "model": spec.model,
                "query": ev.query,
                "pred_label": verdict.label,
                "confidence": verdict.confidence,
                "verbal_confidence": verdict.verbal_confidence,
                "error_type": info["error_type"],
                "evidence_pids": [p.pid for p in ev.passages],
                "prompt_hash": reqs[0].prompt_hash,
                "prompt_chars": reqs[0].prompt_chars,
                **{k: v for k, v in info.items() if k != "error_type"},
                **ev.flags,
                "verdict": vd,
            }
        )
    return rows


def execute_run(
    spec: RunSpec,
    prep: Prepared,
    client: LLMClient,
    args: argparse.Namespace,
    batch: bool,
    out: Callable[[str], None],
    docs: dict[str, SourceDocument],
) -> int:
    reqs = prep.requests
    est = client.estimate(reqs)
    worst = est.usd["batch" if batch else "standard"]["worst"]
    try:
        results = client.run(reqs, spec.run_id, batch=batch)
    except (SpendNotApproved, BudgetExceeded) as e:
        out(f"NOT RUN {spec.run_id}: {e}")
        out(
            f"Ask the user to run in their own terminal:  uv run vericite approve {spec.run_id} "
            f"--max-usd {approve_amount(worst):.2f}"
        )
        return 1
    except LLMRejected as e:
        out(f"FAILED {spec.run_id}: {e}")
        return 1
    rows = build_rows(spec, prep, results)
    pricing = spec.cfg["pricing"]
    metrics: dict[str, Any] = {
        "run_id": spec.run_id,
        "split": spec.split,
        "model": spec.model,
        "arm": spec.arm,
        "n_instances": len(rows),
        "n_excluded": len(prep.excluded),
        "excluded": prep.excluded,
        "n_samples_per_citation": int(spec.cfg.get("llm", {}).get("n_samples", 10)),
        "verdicts": verdict_metrics(rows, spec.cfg),
        "llm": llm_metrics(rows, spec.model, pricing, client.run_stats(spec.run_id)),
    }
    if spec.arm == "oracle":
        gold_rows = [r for r in rows if not r.get("oracle_fallback")]
        present = sorted({r["gold_label"] for r in gold_rows}, key=LABELS.index)
        yt = [r["gold_label"] for r in gold_rows]
        yp = [r["pred_label"] for r in gold_rows]
        boot = spec.cfg.get("bootstrap", {})
        metrics["oracle"] = {
            "n_fallback": len(rows) - len(gold_rows),
            "gold_only": {
                "n": len(gold_rows),
                "labels_present": present,
                "classification": classification_report(yt, yp) if gold_rows else None,
                "macro_f1": _with_cis(macro_f1, yt, yp, [r["doc_id"] for r in gold_rows], boot)
                if gold_rows
                else None,
                "macro_f1_present_labels": macro_f1(yt, yp, present) if gold_rows else float("nan"),
            },
        }
    if spec.arm == "abstract_only":
        metrics["abstract"] = {
            "sources": dict(Counter(r.get("abstract_source") for r in rows)),
            "n_missing": len(prep.excluded),
            "by_gold_in_abstract": {
                str(k): {
                    "n": len(g),
                    "accuracy": accuracy(
                        [r["gold_label"] for r in g], [r["pred_label"] for r in g]
                    ),
                }
                for k, g in _group(rows, "gold_in_abstract").items()
            },
        }
    if spec.experiment == "pilot":
        mva = measured_vs_assumed(rows, spec.model, pricing, spec.cfg)
        fp_chars = _full_paper_chars(spec, docs)
        overhead = spec.cfg.get("llm", {}).get("estimate", {}).get("overhead_tokens", 300)
        metrics["pilot"] = {
            "measured_vs_assumed": mva,
            "projection": project_costs(
                spec.model_key, spec.model, mva, pricing, fp_chars, overhead
            ),
        }
    summary = verdict_summary(spec.run_id, spec, metrics)
    out_dir = Path(args.results) / spec.run_id
    write_run(out_dir, run_config(spec, args, batch), rows, metrics, summary)
    out(summary)
    out(f"wrote {out_dir}")
    return 0


def _group(rows: Sequence[dict], key: str) -> dict[Any, list[dict]]:
    g: dict[Any, list[dict]] = defaultdict(list)
    for r in rows:
        g[r.get(key)].append(r)
    return g


def _full_paper_chars(spec: RunSpec, docs: dict[str, SourceDocument]) -> float | None:
    """Mean full-paper prompt length (chars) over the papers of this run's citations."""
    from vericite.verify.prompts import VERIFIER_SYSTEM, format_evidence

    ids = sorted({i.doc_id for i in spec.instances if i.doc_id in docs})
    if not ids:
        return None
    lens = [
        len(VERIFIER_SYSTEM) + len(format_evidence(retrievable_passages(docs[d]))) + 1500
        for d in ids
    ]
    return statistics.fmean(lens)


def run_specs(
    specs: Sequence[RunSpec],
    args: argparse.Namespace,
    deps: Deps,
    docs: dict[str, SourceDocument],
) -> int:
    """Dry run (default) or execute each spec; shares evidence across specs."""
    if not specs:
        return 0
    cfg = specs[0].cfg
    needs_retrieval = any(s.arm in ("retrieved", "oracle") for s in specs)
    factory = deps.retriever_factory(cfg, args) if needs_retrieval else None
    abstracts = load_abstracts(ROOT / cfg.get("abstracts_path", "data/abstracts.json"))
    builder = EvidenceBuilder(
        docs,
        factory,
        abstracts=abstracts,
        top_k=getattr(args, "top_k", None),
        window=int(cfg.get("retrieval", {}).get("neighbour_window", 1)),
    )
    client = deps.llm_client(cfg, args)
    batch = not getattr(args, "no_batch", False)
    status = 0
    totals = {"standard": [0.0, 0.0], "batch": [0.0, 0.0]}
    for spec in specs:
        deps.out(f"preparing {spec.run_id}: {len(spec.instances)} citations, evidence = {spec.arm}")
        prep = prepare(spec, builder)
        if not args.execute:
            est = client.estimate(prep.requests)
            for mode, tot in totals.items():
                tot[0] += est.usd[mode]["expected"]
                tot[1] += est.usd[mode]["worst"]
            deps.out(dry_run_text(spec, prep, est, batch))
            deps.out("")
            continue
        if spec.final:
            log_test_run(spec.run_id, Path(args.results))
        status = max(status, execute_run(spec, prep, client, args, batch, deps.out, docs))
    if not args.execute:
        if len(specs) > 1:
            std, bat = totals["standard"], totals["batch"]
            deps.out(
                f"total: expected ${std[0]:.4f} standard / ${bat[0]:.4f} batch; "
                f"worst ${std[1]:.4f} / ${bat[1]:.4f}"
            )
        deps.out("Dry run only: nothing was sent or written. Rerun with --execute once approved.")
    return status


# --------------------------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------------------------


def _cfg(args: argparse.Namespace, name: str) -> dict:
    return load_config(args.config or CONFIGS / "experiments" / f"{name}.yaml")


def _models(cfg: dict, choice: str) -> list[str]:
    keys = ["haiku", "sonnet"] if choice == "both" else [choice]
    for k in keys:
        if k not in cfg.get("models", {}):
            raise SystemExit(f"unknown model key {k!r}; base.yaml models: {cfg.get('models')}")
    return keys


def _limit(instances: list[Instance], args: argparse.Namespace) -> list[Instance]:
    return instances[: args.limit] if args.limit else instances


def run_pilot(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    if args.final:
        raise SystemExit("the pilot runs on dev only")
    cfg = _cfg(args, "pilot")
    dev = deps.load_instances("dev", False)
    insts = _limit(
        stratified_subset(dev, int(cfg.get("n_instances", PILOT_SIZE)), int(cfg.get("seed", 0))),
        args,
    )
    tag = _tag(f"smoke{args.limit}" if args.limit else None, args.tag)
    specs = [
        RunSpec(
            "pilot",
            make_run_id("pilot", "dev", key, tag),
            "dev",
            False,
            key,
            cfg["models"][key],
            cfg.get("evidence", "retrieved"),
            insts,
            cfg,
        )
        for key in _models(cfg, args.model)
    ]
    return run_specs(specs, args, deps, deps.load_documents())


def run_e2(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    cfg = _cfg(args, "e2")
    split = resolve_split(args.split, args.final)
    insts = deps.load_instances(split, args.final)
    key = cfg.get("model", "haiku")
    model = cfg["models"][key]
    arms = list(ARMS) if args.arm == "all" else [args.arm]
    specs = []
    seed = int(cfg.get("seed", 0))
    for arm in arms:
        chosen, note = insts, f"all {split} citations"
        if args.subset:
            chosen = stratified_subset(insts, args.subset, seed)
            note = f"stratified subset n={len(chosen)} (seed {seed})"
        elif arm == "full_paper" and split == "test":
            chosen = stratified_subset(insts, int(cfg.get("subset_size", 300)), seed)
            note = (
                f"stratified test subset n={len(chosen)} (seed {seed}), contained in E3 (full test)"
            )
        chosen = _limit(chosen, args)
        tag = _tag(
            ARM_TAGS[arm],
            "final" if args.final else None,
            f"sub{args.subset}" if args.subset else None,
            f"smoke{args.limit}" if args.limit else None,
            args.tag,
        )
        specs.append(
            RunSpec(
                "e2",
                make_run_id("e2", split, key, tag),
                split,
                args.final,
                key,
                model,
                arm,
                chosen,
                cfg,
                note,
            )
        )
    return run_specs(specs, args, deps, deps.load_documents())


def run_e3(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    cfg = _cfg(args, "e3")
    split = resolve_split(args.split, args.final)
    insts = deps.load_instances(split, args.final)
    seed = int(cfg.get("seed", 0))
    if args.subset:
        insts = stratified_subset(insts, args.subset, seed)
        note = f"stratified subset n={len(insts)} (seed {seed})"
    elif split == "test" and cfg.get("subset_size"):
        insts = stratified_subset(insts, int(cfg["subset_size"]), seed)
        note = f"stratified test subset n={len(insts)} (seed {seed}), shared with E2 full_paper"
    else:
        note = f"all {split} citations"
    insts = _limit(insts, args)
    tag = _tag(
        "final" if args.final else None,
        f"sub{args.subset}" if args.subset else None,
        f"smoke{args.limit}" if args.limit else None,
        args.tag,
    )
    reuse = "; same prompts as the e2 retrieved arm, so its samples are reused from the cache"
    specs = [
        RunSpec(
            "e3",
            make_run_id("e3", split, key, tag),
            split,
            args.final,
            key,
            cfg["models"][key],
            cfg.get("evidence", "retrieved"),
            insts,
            cfg,
            note + (reuse if key == cfg.get("e2_model", "haiku") else ""),
        )
        for key in _models(cfg, args.model)
    ]
    return run_specs(specs, args, deps, deps.load_documents())


# --------------------------------------------------------------------------------------------
# E0 (free)
# --------------------------------------------------------------------------------------------


def run_e0(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    cfg = _cfg(args, "e0")
    split = resolve_split(args.split, args.final)
    train = deps.load_instances("train", False)
    counts = Counter(i.gold_label for i in train)
    majority = max(LABELS, key=lambda lab: (counts.get(lab, 0), -LABELS.index(lab)))
    insts = _limit(deps.load_instances(split, args.final), args)
    tag = _tag(
        "final" if args.final else None, f"smoke{args.limit}" if args.limit else None, args.tag
    )
    run_id = make_run_id("e0", split, "local", tag)
    if args.final:
        log_test_run(run_id, Path(args.results))
    y_true = [i.gold_label for i in insts]
    y_pred = [majority] * len(insts)
    boot = cfg.get("bootstrap", {})
    rows = [
        {
            "iid": i.iid,
            "doc_id": i.doc_id,
            "gold_label": i.gold_label,
            "gold_fine_label": i.gold_fine_label,
            "pred_label": majority,
        }
        for i in insts
    ]
    keep = [k for k, i in enumerate(insts) if i.gold_fine_label != "ETIQUETTE"]
    pub = cfg.get("published", {})
    metrics = {
        "run_id": run_id,
        "split": split,
        "n_instances": len(insts),
        "majority_class": {
            "label": majority,
            "train_counts": {lab: counts.get(lab, 0) for lab in LABELS},
            "classification": classification_report(y_true, y_pred),
            "macro_f1": _with_cis(macro_f1, y_true, y_pred, [i.doc_id for i in insts], boot),
            "micro_f1": accuracy(y_true, y_pred),  # = accuracy for single-label multi-class
            "macro_f1_no_etiquette": macro_f1([y_true[k] for k in keep], [y_pred[k] for k in keep]),
        },
        "published": pub,
    }
    mc = metrics["majority_class"]
    summary = "\n".join(
        [
            f"# {run_id}",
            "",
            (
                f"n = {len(insts)} {split} citations. Majority class from the train labels "
                f"({sum(counts.values())} citations): {majority}."
            ),
            "",
            "| system | macro-F1 | micro-F1 |",
            "|---|---|---|",
            f"| majority class ({majority}) | {_fmt_ci(mc['macro_f1'])} | {mc['micro_f1']:.3f} |",
            (
                f"| published: {pub.get('system', 'Sarol et al. (2024)')} (test) | "
                f"{pub.get('macro_f1', float('nan')):.2f} | "
                f"{pub.get('micro_f1', float('nan')):.2f} |"
            ),
            "",
        ]
    )
    run_cfg = cfg | {
        "run": {
            "run_id": run_id,
            "experiment": "e0",
            "split": split,
            "final": args.final,
            "git_sha": git_sha(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
        }
    }
    out_dir = Path(args.results) / run_id
    write_run(out_dir, run_cfg, rows, metrics, summary)
    deps.out(summary)
    deps.out(f"wrote {out_dir}")
    return 0


# --------------------------------------------------------------------------------------------
# E4 (no API calls)
# --------------------------------------------------------------------------------------------


def read_run(run_dir: Path | str) -> tuple[dict, list[dict]]:
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    rows = [json.loads(x) for x in (run_dir / "predictions.jsonl").read_text().splitlines() if x]
    return cfg, rows


def ordered_samples(row: dict) -> list[VerifierSample | None]:
    """The row's samples in sample order, None where a sample failed."""
    valid = dict(zip(row["sample_idx"], row["verdict"]["samples"], strict=True))
    return [
        VerifierSample.model_validate(valid[i]) if i in valid else None
        for i in range(row["n_samples"])
    ]


def nli_logits_for(run_dir: Path, rows: Sequence[dict], nli: Any) -> np.ndarray:
    """NLI logits on each row's stored evidence, cached in the run dir (nli_logits.json)."""
    from vericite.schemas import Passage
    from vericite.verify.nli import hypothesis_text, premise_text

    path = Path(run_dir) / "nli_logits.json"
    iids = [r["iid"] for r in rows]
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("model") == nli.name and cached.get("iids") == iids:
            return np.asarray(cached["logits"], dtype=float)
    premises = [premise_text([Passage(**p) for p in r["verdict"]["evidence"]]) for r in rows]
    hyps = [hypothesis_text(r["statement"]) for r in rows]
    logits = nli.logits(premises, hyps)
    path.write_text(
        json.dumps(
            {"model": nli.name, "columns": nli.columns, "iids": iids, "logits": logits.tolist()}
        )
    )
    return logits


def confidence_sources(rows: Sequence[dict], ns: Sequence[int]) -> dict[str, dict[str, list]]:
    """Per source: predicted labels and confidences ((i)-(iii); (iv) is added separately)."""
    out: dict[str, dict[str, list]] = {"verbal_single": {"label": [], "conf": []}}
    for n in ns:
        out[f"vote_n{n}"] = {"label": [], "conf": []}
    out["verbal_mean"] = {"label": [], "conf": []}
    for r in rows:
        samples = ordered_samples(r)
        first = next((s for s in samples if s is not None), None)
        out["verbal_single"]["label"].append(first.label if first else None)
        out["verbal_single"]["conf"].append(first.verbal_confidence / 100 if first else 0.0)
        for n in ns:
            sub = aggregate.subset(samples, n)
            out[f"vote_n{n}"]["label"].append(aggregate.majority_vote(sub))
            out[f"vote_n{n}"]["conf"].append(aggregate.vote_share(sub))
        out["verbal_mean"]["label"].append(aggregate.majority_vote(samples))
        out["verbal_mean"]["conf"].append(aggregate.verbal_mean(samples))
    return out


def source_metrics(
    gold: Sequence[str],
    labels: Sequence[str | None],
    conf: Sequence[float],
    bins: int,
    coverage: float,
) -> dict[str, Any]:
    correct = [float(g == p) for g, p in zip(gold, labels, strict=True)]
    c = np.clip(np.asarray(conf, dtype=float), 0.0, 1.0)
    return {
        "n": len(gold),
        "macro_f1": macro_f1(gold, labels),
        "accuracy": accuracy(gold, labels),
        "ece_10": ece(c, correct, bins),
        "ece_unique": ece(c, correct, "unique"),
        "brier": brier(c, correct),
        f"acc_at_{int(coverage * 100)}": accuracy_at_coverage(c, correct, coverage),
        "reliability": reliability_diagram(c, correct, bins),
        "histogram": confidence_histogram(c),
    }


def run_e4(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    cfg = _cfg(args, "e4")
    src_dir = Path(args.source)
    cal_dir = Path(args.calib) if args.calib else src_dir
    src_cfg, src_rows = read_run(src_dir)
    cal_cfg, cal_rows = read_run(cal_dir)
    split = src_cfg["run"]["split"]
    if split == "test" and not args.final:
        raise SystemExit("the source run is on the locked test split: rerun with --final")
    if args.final and split != "test":
        raise SystemExit("--final needs a test-split source run")
    if cal_cfg["run"]["split"] != "dev":
        raise SystemExit("calibrators are fitted on dev only: --calib must be a dev run")
    same = src_dir.resolve() == cal_dir.resolve()
    if split == "dev" and not same:
        raise SystemExit("on dev, E4 cross-fits on the source run itself: omit --calib")
    model_key = src_cfg["run"]["model_key"]
    run_id = make_run_id("e4", split, model_key, _tag("final" if args.final else None, args.tag))
    if args.final:
        log_test_run(run_id, Path(args.results))
    ns = [int(n) for n in cfg.get("n_samples_subsets", [1, 3, 5, 10])]
    bins = int(cfg.get("bins", 10))
    folds, seed = int(cfg.get("folds", 5)), int(cfg.get("seed", 0))
    coverage = float(cfg.get("coverage", 0.8))
    boot = cfg.get("bootstrap", {"n_resamples": 1000, "seed": 0})

    nli = deps.nli(cfg, args)
    columns = nli.columns
    gold = [r["gold_label"] for r in src_rows]
    src = confidence_sources(src_rows, ns)
    src_logits = nli_logits_for(src_dir, src_rows, nli)
    pred_nli = nli.predict_logits(src_logits)
    src["nli"] = {"label": pred_nli.labels, "conf": pred_nli.max_prob.tolist()}

    cal_gold = [r["gold_label"] for r in cal_rows]
    cal = confidence_sources(cal_rows, ns) if not same else src
    cal_logits = src_logits if same else nli_logits_for(cal_dir, cal_rows, nli)
    gold_idx_cal = [columns.index(g) for g in cal_gold]

    recal: dict[str, list[float]] = {}
    for name, d in src.items():
        if name == "nli":
            if same:
                recal[name] = cross_fit(
                    temperature_fitter, src_logits, gold_idx_cal, folds=folds, seed=seed
                ).tolist()
            else:
                t = fit_temperature(cal_logits, gold_idx_cal)
                recal[name] = apply_temperature(src_logits, t).max(axis=1).tolist()
            continue
        correct_src = [float(g == p) for g, p in zip(gold, d["label"], strict=True)]
        if same:
            recal[name] = cross_fit(
                isotonic_fitter, d["conf"], correct_src, folds=folds, seed=seed
            ).tolist()
        else:
            c_cal = cal[name]
            correct_cal = [float(g == p) for g, p in zip(cal_gold, c_cal["label"], strict=True)]
            recal[name] = (
                IsotonicCalibrator().fit(c_cal["conf"], correct_cal).predict(d["conf"]).tolist()
            )

    sources: dict[str, Any] = {}
    for name, d in src.items():
        sources[name] = {
            "raw": source_metrics(gold, d["label"], d["conf"], bins, coverage),
            "recalibrated": source_metrics(gold, d["label"], recal[name], bins, coverage),
        }

    def ece10(c, y):
        return ece(c, y, bins)

    def acc_cov(c, y):
        return accuracy_at_coverage(c, y, coverage)

    nmax = f"vote_n{max(ns)}"
    clusters = [r["doc_id"] for r in src_rows]
    paired: dict[str, Any] = {}
    for variant, confs in (
        ("raw", {k: v["conf"] for k, v in src.items()}),
        ("recalibrated", recal),
    ):
        a_corr = [float(g == p) for g, p in zip(gold, src["verbal_single"]["label"], strict=True)]
        b_corr = [float(g == p) for g, p in zip(gold, src[nmax]["label"], strict=True)]
        a = (np.asarray(confs["verbal_single"], dtype=float), np.asarray(a_corr))
        b = (np.asarray(confs[nmax], dtype=float), np.asarray(b_corr))
        paired[variant] = {}
        for mname, fn in (
            ("delta_ece_10", ece10),
            (f"delta_acc_at_{int(coverage * 100)}", acc_cov),
        ):
            pb = paired_bootstrap(
                fn, a, b, n_resamples=boot.get("n_resamples", 1000), seed=boot.get("seed", 0)
            )
            pc = paired_bootstrap(
                fn,
                a,
                b,
                n_resamples=boot.get("n_resamples", 1000),
                seed=boot.get("seed", 0),
                clusters=clusters,
            )
            paired[variant][mname] = pb.as_dict() | {"cluster_ci": [pc.lo, pc.hi]}

    metrics = {
        "run_id": run_id,
        "split": split,
        "source_run": src_cfg["run"]["run_id"],
        "calibration_run": cal_cfg["run"]["run_id"],
        "recalibration": f"{folds}-fold cross-fit on dev" if same else "fitted on all of dev",
        "n_instances": len(src_rows),
        "nli_model": nli.name,
        "nli_columns": columns,
        "sources": sources,
        "paired_single_vs_vote": {"a": "verbal_single", "b": nmax, **paired},
    }
    rows = []
    for k, r in enumerate(src_rows):
        rows.append(
            {
                "iid": r["iid"],
                "doc_id": r["doc_id"],
                "gold_label": r["gold_label"],
                "gold_fine_label": r.get("gold_fine_label"),
                **{
                    name: {"label": d["label"][k], "conf": d["conf"][k], "recal": recal[name][k]}
                    for name, d in src.items()
                },
                "nli_logits": src_logits[k].tolist(),
            }
        )
    summary = e4_summary(run_id, metrics, coverage)
    run_cfg = cfg | {
        "run": {
            "run_id": run_id,
            "experiment": "e4",
            "split": split,
            "final": args.final,
            "model_key": model_key,
            "source": str(src_dir),
            "calib": str(cal_dir),
            "git_sha": git_sha(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
        }
    }
    out_dir = Path(args.results) / run_id
    write_run(out_dir, run_cfg, rows, metrics, summary)
    deps.out(summary)
    deps.out(f"wrote {out_dir}")
    return 0


def e4_summary(run_id: str, m: dict, coverage: float) -> str:
    acc_key = f"acc_at_{int(coverage * 100)}"
    lines = [
        f"# {run_id}",
        "",
        (
            f"Source {m['source_run']}, n = {m['n_instances']}; "
            f"recalibration: {m['recalibration']} "
            f"({m['calibration_run']}). NLI: {m['nli_model']}."
        ),
        "",
        (
            f"| source | macro-F1 | ECE10 raw | ECE10 recal | Brier raw | {acc_key} raw | "
            f"{acc_key} recal | distinct values |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in m["sources"].items():
        r, c = s["raw"], s["recalibrated"]
        lines.append(
            f"| {name} | {r['macro_f1']:.3f} | {r['ece_10']:.3f} | {c['ece_10']:.3f} | "
            f"{r['brier']:.3f} | {r[acc_key]:.3f} | {c[acc_key]:.3f} | "
            f"{r['histogram']['n_distinct']} |"
        )
    p = m["paired_single_vs_vote"]
    lines += ["", f"Paired bootstrap, {p['a']} minus {p['b']} (95% CI):", ""]
    for variant in ("raw", "recalibrated"):
        for k, v in p[variant].items():
            lines.append(
                f"- {variant} {k}: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
                f"{' (excludes 0)' if v['excludes_zero'] else ''}"
            )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# CLI wiring (called from run_experiment.main)
# --------------------------------------------------------------------------------------------


def _paid_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--final", action="store_true", help="run on the locked test split (logged)")
    p.add_argument("--limit", type=int, default=None, help="first N instances (smoke run)")
    p.add_argument("--tag", default=None)
    p.add_argument("--no-batch", action="store_true", help="standard API instead of Batch API")
    p.add_argument(
        "--batch-max-requests",
        type=int,
        default=None,
        help="split the run into batches of at most N requests; a chunk whose worst case does "
        "not fit the approval or monthly cap waits for the earlier chunks to settle",
    )
    p.add_argument("--execute", action="store_true", help="send requests (needs an approval)")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--cache-db", default=None, help="LLM cache (default: llm.cache_db)")
    p.add_argument("--cache-root", default="~/.vericite/cache", help="index cache root")
    p.add_argument("--top-k", type=int, default=None, help="evidence passages (default: config)")


def add_subcommands(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("pilot", help="50 dev citations, Haiku and Sonnet (paid; dry run default)")
    _paid_flags(p)
    p.add_argument("--model", default="both", choices=["haiku", "sonnet", "both"])
    p.set_defaults(fn=run_pilot)

    p = sub.add_parser("e2", help="evidence source (paid; dry run default)")
    _paid_flags(p)
    p.add_argument("--arm", default="all", choices=[*ARMS, "all"])
    p.add_argument("--subset", type=int, default=None, help="stratified subset of N citations")
    p.set_defaults(fn=run_e2)

    p = sub.add_parser("e3", help="Haiku vs Sonnet (paid; dry run default)")
    _paid_flags(p)
    p.add_argument("--model", default="both", choices=["haiku", "sonnet", "both"])
    p.add_argument("--subset", type=int, default=None, help="stratified subset of N citations")
    p.set_defaults(fn=run_e3)

    p = sub.add_parser("e0", help="majority class + published reference (free)")
    p.add_argument("--config", default=None)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--final", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(fn=run_e0)

    p = sub.add_parser("e4", help="confidence sources and recalibration (no API; NLI local)")
    p.add_argument("--config", default=None)
    p.add_argument("--source", required=True, help="results/<run_id> of a verifier run")
    p.add_argument("--calib", default=None, help="dev run to fit calibrators on (test only)")
    p.add_argument("--final", action="store_true")
    p.add_argument("--tag", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(fn=run_e4)
