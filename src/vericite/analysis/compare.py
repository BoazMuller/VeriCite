"""Paired comparisons between saved verifier runs (plan §6.2 headline results; §6.3).

    uv run python -m vericite.eval.run_experiment compare     # dev -> results/compare-dev/

Re-analysis of saved predictions; no API calls. For each pair (A, B) the runs are matched on
citation id (only citations present in both count, e.g. the abstract-only arm lacks the
articles without an abstract), and ``eval.stats.paired_bootstrap`` gives the 95% CI of
metric(A) - metric(B) for macro-F1, catch rate and accuracy, resampling citations (and, as the
conservative variant, whole cited articles). Also tabulates cost per run and per 50-citation
draft from each run's metrics.json, and bootstrap CIs of ECE, Brier and accuracy at 80%
coverage for each E4 confidence source.

Default dev pairs (plan §6.2 E2/E3):

* oracle - retrieved = loss due to retrieval;
* full paper - retrieved = is RAG worth it (long-context vs retrieval);
* retrieved - abstract only = cost of a paywall (on the citations with an abstract);
* Sonnet - Haiku (both retrieved) = is the bigger model worth it;
* loop on - loop off (E5) = re-search gain, once both E5 runs exist.

``cost_row`` prices the verifier samples only; for E5 the checks' cost is in the run's own
``metrics.json`` (``cost_total``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vericite.eval.calibration import accuracy_at_coverage, brier, ece
from vericite.eval.cls_metrics import accuracy, catch_rate, macro_f1
from vericite.eval.stats import bootstrap_ci, paired_bootstrap

DEV_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("e2-dev-haiku-oracle", "e2-dev-haiku-retrieved", "retrieval loss (oracle - retrieved)"),
    ("e2-dev-haiku-fullpaper", "e2-dev-haiku-retrieved", "full paper - retrieved"),
    ("e2-dev-haiku-retrieved", "e2-dev-haiku-abstract", "paywall cost (retrieved - abstract)"),
    ("e3-dev-sonnet", "e3-dev-haiku", "Sonnet - Haiku (retrieved)"),
)
# Included by default once both runs exist (E5 is run after the others).
OPTIONAL_DEV_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("e5-dev-haiku-loopon", "e5-dev-haiku-loopoff", "re-search gain (loop on - loop off)"),
)
COST_RUNS = (
    "e2-dev-haiku-oracle",
    "e2-dev-haiku-retrieved",
    "e2-dev-haiku-fullpaper",
    "e2-dev-haiku-abstract",
    "e3-dev-sonnet",
)
E4_RUNS = ("e4-dev-haiku", "e4-dev-sonnet")
E4_SOURCES = ("verbal_single", "vote_n1", "vote_n3", "vote_n5", "vote_n10", "verbal_mean", "nli")
METRICS: dict[str, Callable[[Sequence[str], Sequence[str | None]], float]] = {
    "macro_f1": macro_f1,
    "catch_rate": catch_rate,
    "accuracy": accuracy,
}


def matched(rows_a: Sequence[dict], rows_b: Sequence[dict]) -> tuple[list[str], list, list]:
    """Gold labels and both runs' predictions on the citations present in both runs."""
    b = {r["iid"]: r for r in rows_b}
    common = [r for r in rows_a if r["iid"] in b]
    return (
        [r["gold_label"] for r in common],
        [r["pred_label"] for r in common],
        [b[r["iid"]]["pred_label"] for r in common],
    ), [r["doc_id"] for r in common]


def compare_pair(
    rows_a: Sequence[dict], rows_b: Sequence[dict], boot: dict[str, int]
) -> dict[str, Any]:
    (gold, pa, pb), clusters = matched(rows_a, rows_b)
    n, seed = boot.get("n_resamples", 1000), boot.get("seed", 0)
    out: dict[str, Any] = {"n": len(gold), "n_a": len(rows_a), "n_b": len(rows_b)}
    for name, fn in METRICS.items():
        plain = paired_bootstrap(fn, (gold, pa), (gold, pb), n_resamples=n, seed=seed)
        clus = paired_bootstrap(
            fn, (gold, pa), (gold, pb), n_resamples=n, seed=seed, clusters=clusters
        )
        out[name] = plain.as_dict() | {"cluster_ci": [clus.lo, clus.hi]}
    return out


def confidence_cis(rows: Sequence[dict], boot: dict[str, int]) -> dict[str, dict[str, Any]]:
    """Bootstrap CIs of ECE (10 bins), Brier and accuracy at 80% coverage per E4 source, raw
    and recalibrated (E4 itself reports only the paired differences)."""
    n, seed = boot.get("n_resamples", 1000), boot.get("seed", 0)
    gold = [r["gold_label"] for r in rows]
    out: dict[str, dict[str, Any]] = {}
    for src in E4_SOURCES:
        if src not in rows[0]:
            continue
        correct = np.array([float(g == r[src]["label"]) for g, r in zip(gold, rows, strict=True)])
        out[src] = {}
        for variant, key in (("raw", "conf"), ("recalibrated", "recal")):
            conf = np.clip(np.array([r[src][key] for r in rows], dtype=float), 0.0, 1.0)
            out[src][variant] = {
                name: {"estimate": ci.estimate, "ci": [ci.lo, ci.hi]}
                for name, fn in (
                    ("ece_10", lambda c, y: ece(c, y, 10)),
                    ("brier", brier),
                    ("acc_at_80", lambda c, y: accuracy_at_coverage(c, y, 0.8)),
                )
                for ci in [bootstrap_ci(fn, conf, correct, n_resamples=n, seed=seed)]
            }
    return out


def cost_row(metrics: dict) -> dict[str, Any]:
    llm = metrics["llm"]
    tok = llm["tokens_per_call"]
    return {
        "model": metrics["model"],
        "arm": metrics["arm"],
        "n": metrics["n_instances"],
        "input_tokens": tok["input"].get("mean"),
        "output_tokens": tok["output"].get("mean"),
        "thinking_tokens": tok["thinking"].get("mean"),
        "thinking_median": tok["thinking"].get("median"),
        "billed_usd": llm["cost"]["actual_usd_this_run"],
        "nominal_standard_usd": llm["cost"]["nominal_standard_usd"],
        "nominal_batch_usd": llm["cost"]["nominal_batch_usd"],
        "per_draft_standard_usd": llm["cost"]["per_50_citation_draft_standard_usd"],
        "per_draft_batch_usd": llm["cost"]["per_50_citation_draft_batch_usd"],
    }


def compare_summary(m: dict) -> str:
    lines = [
        f"# {m['run_id']}",
        "",
        (
            "Paired bootstrap of A - B on the citations both runs share "
            f"({m['bootstrap']['n_resamples']} resamples; CI over citations, cluster-by-article "
            "CI in brackets after it). Dev only: differences whose CI includes 0 are not "
            "distinguishable from noise at n = 316."
        ),
        "",
        "| comparison | n | metric | A | B | A - B [95% CI] | cluster CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in m["pairs"]:
        for name in METRICS:
            d = p[name]
            mark = " *" if d["excludes_zero"] else ""
            lines.append(
                f"| {p['label']} | {p['n']} | {name} | {d['estimate_a']:.3f} | "
                f"{d['estimate_b']:.3f} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
                f"{mark} | [{d['cluster_ci'][0]:+.3f}, {d['cluster_ci'][1]:+.3f}] |"
            )
    lines += [
        "",
        "\\* CI over citations excludes 0.",
        "",
        "## Cost (nominal = the stored samples' token usage priced at standard / batch rates)",
        "",
        "| run | n | input tok/call | output tok/call | thinking tok/call (mean / median) | "
        "billed this run | nominal standard | nominal batch | per 50-citation draft "
        "standard / batch |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run_id, c in m["cost"].items():
        lines.append(
            f"| {run_id} | {c['n']} | {c['input_tokens']:,.0f} | {c['output_tokens']:,.0f} | "
            f"{c['thinking_tokens']:,.0f} / {c['thinking_median']:,.0f} | "
            f"${c['billed_usd']:.2f} | ${c['nominal_standard_usd']:.2f} | "
            f"${c['nominal_batch_usd']:.2f} | ${c['per_draft_standard_usd']:.3f} / "
            f"${c['per_draft_batch_usd']:.3f} |"
        )
    for run_id, srcs in m.get("confidence", {}).items():
        lines += [
            "",
            f"## Confidence sources, {run_id} (95% bootstrap CIs over citations)",
            "",
            "| source | ECE10 raw | ECE10 recal | Brier raw | acc@80 raw | acc@80 recal |",
            "|---|---|---|---|---|---|",
        ]
        for src, v in srcs.items():
            r, c = v["raw"], v["recalibrated"]
            lines.append(
                f"| {src} | {_fmt(r['ece_10'])} | {_fmt(c['ece_10'])} | {_fmt(r['brier'])} | "
                f"{_fmt(r['acc_at_80'])} | {_fmt(c['acc_at_80'])} |"
            )
    return "\n".join(lines) + "\n"


def _fmt(x: dict) -> str:
    return f"{x['estimate']:.3f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"


def run_compare(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    from vericite.eval.llm_runs import read_run
    from vericite.eval.run_experiment import git_sha, write_run

    results = Path(args.results)
    if args.pairs:
        pairs = [tuple(p.split(",", 2)) for p in args.pairs]
    else:
        pairs = list(DEV_PAIRS) + [
            p
            for p in OPTIONAL_DEV_PAIRS
            if all((results / r / "predictions.jsonl").exists() for r in p[:2])
        ]
    boot = {"n_resamples": args.n_resamples, "seed": 0}
    cache: dict[str, list[dict]] = {}

    def rows(run_id: str) -> list[dict]:
        if run_id not in cache:
            cfg, r = read_run(results / run_id)
            if cfg["run"]["split"] != "dev" and not args.final:
                raise SystemExit(f"{run_id} is a test run: compare on test needs --final")
            cache[run_id] = r
        return cache[run_id]

    out_pairs = []
    for p in pairs:
        a, b = p[0], p[1]
        label = p[2] if len(p) > 2 else f"{a} - {b}"
        out_pairs.append({"a": a, "b": b, "label": label, **compare_pair(rows(a), rows(b), boot)})
    cost_runs = args.cost_runs if args.cost_runs is not None else list(COST_RUNS)
    cost = {r: cost_row(json.loads((results / r / "metrics.json").read_text())) for r in cost_runs}
    e4_runs = args.e4_runs if args.e4_runs is not None else list(E4_RUNS)
    confidence = {}
    for r in e4_runs:
        _, e4_rows = read_run(results / r)
        confidence[r] = confidence_cis(e4_rows, boot)
    run_id = "compare-test" if args.final else "compare-dev"
    if args.tag:
        run_id += f"-{args.tag}"
    m = {
        "run_id": run_id,
        "bootstrap": boot,
        "pairs": out_pairs,
        "cost": cost,
        "confidence": confidence,
    }
    summary = compare_summary(m)
    cfg = {
        "run": {
            "run_id": run_id,
            "experiment": "compare",
            "pairs": [list(p) for p in pairs],
            "git_sha": git_sha(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
        }
    }
    out_dir = results / run_id
    write_run(out_dir, cfg, [], m, summary)
    (out_dir / "predictions.jsonl").unlink()
    out(summary)
    out(f"wrote {out_dir}")
    return 0


def add_subcommand(sub: argparse._SubParsersAction) -> None:
    from vericite.eval.run_experiment import RESULTS

    p = sub.add_parser("compare", help="paired run-vs-run differences and costs (no API)")
    p.add_argument(
        "--pairs", nargs="*", default=None, help='"run_a,run_b[,label]" (default: dev E2/E3)'
    )
    p.add_argument("--cost-runs", nargs="*", default=None)
    p.add_argument("--e4-runs", nargs="*", default=None, help="E4 runs for confidence CIs")
    p.add_argument("--final", action="store_true", help="allow test-split source runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--n-resamples", type=int, default=1000)
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(fn=run_compare)
