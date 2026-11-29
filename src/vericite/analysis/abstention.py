"""Abstention threshold tau on dev (D10; plan §1.4, §6.1 M6).

    uv run python -m vericite.eval.run_experiment tau     # default config -> results/tau-dev-haiku/

Re-analysis of a saved verifier run (default: ``e3-dev-haiku`` = Haiku, retrieved evidence,
10 samples); no API calls. For each confidence source

* ``vote_share``: share of the 10 samples that voted for the majority label (D9, the tool's
  confidence);
* ``verbal_mean``: mean verbal confidence of the samples that agree with the majority label;
* ``vote_then_verbal``: the vote share with ties broken by the mean verbal confidence
  (vote share + verbal_mean / 1000), a diagnostic for the clustering at 1.0;

it computes the dev risk-coverage curve (``eval.calibration.risk_coverage_curve``), the tau
chosen by ``verify.aggregate.choose_tau`` for each target coverage, and at each candidate tau:
coverage, accuracy on the kept citations, macro-F1 on the kept citations, and what the user
sees with ``aggregate.status``: the review load (share not shown as ACCURATE) and the share of
gold NOT_ACCURATE citations that are flagged (NOT_ACCURATE or NEEDS_REVIEW), i.e. the catch rate
at that operating point (§1.4 target >= 0.70). Accuracy on the kept citations has a
bootstrap CI.

tau is chosen on the same dev citations it is evaluated on, so these numbers are in-sample;
the test run reports the out-of-sample values.
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vericite.eval.calibration import accuracy_at_coverage, risk_coverage_curve
from vericite.eval.cls_metrics import NOT_ACCURATE, macro_f1
from vericite.eval.stats import bootstrap_ci
from vericite.schemas import Verdict
from vericite.verify import aggregate

TARGETS = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7)  # coverage targets for choose_tau
SOURCES = ("vote_share", "verbal_mean", "vote_then_verbal")


def confidences(rows: Sequence[dict]) -> dict[str, list[float]]:
    """Per source, the confidence of the majority label for each row."""
    from vericite.eval.llm_runs import ordered_samples

    vote, verbal = [], []
    for r in rows:
        samples = ordered_samples(r)
        vote.append(aggregate.vote_share(samples))
        verbal.append(aggregate.verbal_mean(samples))
    tie = [v + w / 1000 for v, w in zip(vote, verbal, strict=True)]
    # Rescale into [0, 1] so the calibration helpers accept it; the order is all that matters.
    top = max(tie) if tie else 1.0
    return {"vote_share": vote, "verbal_mean": verbal, "vote_then_verbal": [t / top for t in tie]}


def operating_point(
    gold: Sequence[str],
    pred: Sequence[str | None],
    conf: Sequence[float],
    tau: float | None,
    boot: dict[str, int] | None = None,
) -> dict[str, Any]:
    """What the tool shows at threshold ``tau`` (None = no abstention)."""
    statuses = [
        aggregate.status(Verdict.model_construct(iid=str(i), label=p, confidence=c), tau)
        for i, (p, c) in enumerate(zip(pred, conf, strict=True))
    ]
    kept = [i for i, s in enumerate(statuses) if s != aggregate.NEEDS_REVIEW]
    correct = np.array([float(gold[i] == pred[i]) for i in kept])
    n_na = sum(g == NOT_ACCURATE for g in gold)
    flagged_na = sum(
        g == NOT_ACCURATE and s in (NOT_ACCURATE, aggregate.NEEDS_REVIEW)
        for g, s in zip(gold, statuses, strict=True)
    )
    out: dict[str, Any] = {
        "tau": tau,
        "coverage": len(kept) / len(gold),
        "n_kept": len(kept),
        "accuracy_kept": float(correct.mean()) if kept else float("nan"),
        "macro_f1_kept": macro_f1([gold[i] for i in kept], [pred[i] for i in kept])
        if kept
        else float("nan"),
        "needs_review": sum(s == aggregate.NEEDS_REVIEW for s in statuses) / len(gold),
        "review_load": sum(s != "ACCURATE" for s in statuses) / len(gold),
        "catch_rate_flagged": flagged_na / n_na if n_na else float("nan"),
        "catch_rate_strict": sum(
            g == NOT_ACCURATE and s == NOT_ACCURATE for g, s in zip(gold, statuses, strict=True)
        )
        / n_na
        if n_na
        else float("nan"),
    }
    if boot and kept:
        ci = bootstrap_ci(
            lambda x: float(np.mean(x)),
            correct,
            n_resamples=boot.get("n_resamples", 1000),
            seed=boot.get("seed", 0),
        )
        out["accuracy_kept_ci"] = [ci.lo, ci.hi]
    return out


def analyse(rows: Sequence[dict], boot: dict[str, int], targets=TARGETS) -> dict[str, Any]:
    gold = [r["gold_label"] for r in rows]
    pred = [r["pred_label"] for r in rows]
    correct = [float(g == p) for g, p in zip(gold, pred, strict=True)]
    confs = confidences(rows)
    out: dict[str, Any] = {
        "n": len(rows),
        "no_abstention": operating_point(gold, pred, [1.0] * len(gold), None),
    }
    for name, conf in confs.items():
        curve = risk_coverage_curve(conf, correct)
        chosen = {}
        for t in targets:
            tau = aggregate.choose_tau(conf, correct, t)
            chosen[f"{t:.2f}"] = operating_point(gold, pred, conf, tau, boot)
        out[name] = {
            "n_distinct": len({round(c, 6) for c in conf}),
            "share_at_max": float(np.mean(np.isclose(conf, max(conf)))),
            "accuracy_at_80_coverage": accuracy_at_coverage(conf, correct, 0.8),
            "curve": curve,
            "chosen": chosen,
        }
    return out


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------

LABEL = {
    "vote_share": "vote share (N = 10)",
    "verbal_mean": "mean verbal confidence",
    "vote_then_verbal": "vote share, ties broken by verbal",
}


def _ci(op: dict) -> str:
    lo, hi = op.get("accuracy_kept_ci", (float("nan"), float("nan")))
    return f"{op['accuracy_kept']:.3f} [{lo:.2f}, {hi:.2f}]"


def tau_summary(m: dict) -> str:
    na = m["no_abstention"]
    lines = [
        f"# {m['run_id']}",
        "",
        (
            f"Abstention threshold tau (D10) on dev for the default configuration: source run "
            f"`{m['source_run']}` (Haiku, retrieved evidence, 10 samples), n = {m['n']}. "
            "A citation whose confidence is below tau is shown as NEEDS_REVIEW. "
            "tau is chosen and evaluated on the same dev citations (in-sample); **dev only**, "
            "test comes later."
        ),
        "",
        (
            f"No abstention: accuracy {na['accuracy_kept']:.3f}, macro-F1 "
            f"{na['macro_f1_kept']:.3f}, catch rate {na['catch_rate_strict']:.3f}, "
            f"review load {na['review_load']:.3f} (share not shown as ACCURATE)."
        ),
        "",
        "Column key: *flag catch* = share of gold NOT_ACCURATE shown as NOT_ACCURATE or "
        'NEEDS_REVIEW (the §1.4 "catch rate at the operating point", target >= 0.70); '
        "*review load* = share of all citations not shown as ACCURATE.",
        "",
    ]
    for name in SOURCES:
        s = m[name]
        lines += [
            f"## {LABEL[name]}",
            "",
            (
                f"{s['n_distinct']} distinct values; {s['share_at_max']:.0%} of citations at the "
                f"maximum. Accuracy at 80% coverage (ties split evenly): "
                f"{s['accuracy_at_80_coverage']:.3f}."
            ),
            "",
            "| target coverage | tau | coverage | accuracy kept [95% CI] | macro-F1 kept | "
            "needs review | review load | flag catch |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for t, op in s["chosen"].items():
            tau = op["tau"]
            tau_txt = f"{tau:.3f}" if name != "vote_then_verbal" else f"{tau:.4f}"
            lines.append(
                f"| {t} | {tau_txt} | {op['coverage']:.3f} | {_ci(op)} | "
                f"{op['macro_f1_kept']:.3f} | {op['needs_review']:.3f} | "
                f"{op['review_load']:.3f} | {op['catch_rate_flagged']:.3f} |"
            )
        if name == "vote_share":
            lines += [
                "",
                "Full risk-coverage curve (every distinct vote share):",
                "",
                "| tau | coverage | accuracy |",
                "|---|---|---|",
                *[
                    f"| {p['tau']:.1f} | {p['coverage']:.3f} | {p['accuracy']:.3f} |"
                    for p in s["curve"]
                ],
            ]
        lines.append("")
    if m.get("recommendation"):
        lines += ["## Recommendation", "", m["recommendation"], ""]
    return "\n".join(lines)


def recommend(m: dict) -> str:
    """Plain-language recommendation from the numbers (the user edits configs/base.yaml)."""
    v = m["vote_share"]["chosen"]["0.80"]
    w = m["verbal_mean"]["chosen"]["0.80"]
    t = m["vote_then_verbal"]["chosen"]["0.80"]
    pick = (
        f"**Recommended: tau = {v['tau']:.1f} on the vote share** (D9 keeps the vote share as "
        f"the tool's confidence): the highest threshold with coverage >= 80%, accuracy "
        f"{v['accuracy_kept']:.3f} on the kept {v['coverage']:.0%}, flag catch "
        f"{v['catch_rate_flagged']:.3f} "
        f"(no abstention: {m['no_abstention']['catch_rate_strict']:.3f})."
        " If the tool moves to a single call (E4), use the verbal tau above instead.\n\n"
    )
    return pick + (
        "- **Vote share** cannot hit 80% coverage exactly: it takes "
        f"{m['vote_share']['n_distinct']} values and "
        f"{m['vote_share']['share_at_max']:.0%} of citations are unanimous, so the choice is "
        "between tau = 1.0 and the next value down. choose_tau picks tau = "
        f"{v['tau']:.1f} (coverage {v['coverage']:.3f}, accuracy {v['accuracy_kept']:.3f}, "
        f"flag catch {v['catch_rate_flagged']:.3f}).\n"
        f"- **Mean verbal confidence** reaches the target almost exactly: tau = {w['tau']:.2f} "
        f"(coverage {w['coverage']:.3f}, accuracy {w['accuracy_kept']:.3f}, flag catch "
        f"{w['catch_rate_flagged']:.3f}).\n"
        f"- **Vote share with verbal tie-break**: coverage {t['coverage']:.3f}, accuracy "
        f"{t['accuracy_kept']:.3f}, flag catch {t['catch_rate_flagged']:.3f}.\n"
        + (
            "- None of them reaches the §1.4 target of accuracy >= 0.80 at 80% coverage on dev.\n"
            if max(v["accuracy_kept"], w["accuracy_kept"], t["accuracy_kept"]) < 0.8
            else ""
        )
    )


def run_tau(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    from vericite.eval.llm_runs import read_run
    from vericite.eval.run_experiment import git_sha, write_run

    src = Path(args.source)
    cfg, rows = read_run(src)
    split = cfg["run"]["split"]
    if split != "dev":
        raise SystemExit("tau is chosen on dev only (D10): --source must be a dev run")
    boot = {"n_resamples": args.n_resamples, "seed": 0}
    run_id = "-".join(x for x in ("tau", split, cfg["run"]["model_key"], args.tag) if x)
    m = {"run_id": run_id, "source_run": cfg["run"]["run_id"], **analyse(rows, boot)}
    m["recommendation"] = recommend(m)
    summary = tau_summary(m)
    run_cfg = {
        "run": {
            "run_id": run_id,
            "experiment": "tau",
            "source": str(src),
            "git_sha": git_sha(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
        }
    }
    out_dir = Path(args.results) / run_id
    write_run(out_dir, run_cfg, [], m, summary)
    (out_dir / "predictions.jsonl").unlink()
    out(summary)
    out(f"wrote {out_dir}")
    return 0


def add_subcommand(sub: argparse._SubParsersAction) -> None:
    from vericite.eval.run_experiment import RESULTS

    p = sub.add_parser("tau", help="abstention threshold on dev (D10; no API)")
    p.add_argument("--source", default=str(RESULTS / "e3-dev-haiku"))
    p.add_argument("--tag", default=None)
    p.add_argument("--n-resamples", type=int, default=1000)
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(fn=run_tau)
