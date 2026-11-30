"""Analysis A1: which error types are hardest to detect? (plan §6.2, §7 step 0; M10).

    uv run python -m vericite.eval.run_experiment a1        # dev runs -> results/a1-dev/

A re-analysis of saved verifier predictions; no API calls and no models. For each run
(evidence arm or model) and each gold fine-grained label:

* the five error types that map to NOT_ACCURATE (CONTRADICT, NOT_SUBSTANTIATE, OVERSIMPLIFY,
  MISQUOTE, ETIQUETTE): **catch rate** = share predicted NOT_ACCURATE;
* the other labels are shown as their coarse class (plan §6.2): ACCURATE (plain), INDIRECT
  (INDIRECT + INDIRECT_NOT_REVIEW; share kept ACCURATE) and IRRELEVANT (share predicted
  IRRELEVANT);
* a secondary **flag rate** = share predicted anything but ACCURATE, which is what a user sees
  as a flag (a NOT_SUBSTANTIATE citation judged IRRELEVANT is still flagged);

each with n, prevalence and a 95% percentile-bootstrap CI over the citations of that type.
Plus the confusion matrix of the verifier's predicted ``error_type`` (the majority among the
samples that voted for the winning label) against the gold fine label, and the share of caught
errors whose ``error_type`` names the gold type (``EXPECTED_ERROR_TYPES``).

Runs whose predictions are identical (E3 Haiku reuses the E2 retrieved samples from the cache)
are detected and shown once in the summary.
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vericite.data.citation_integrity import FINE_TO_COARSE
from vericite.eval.cls_metrics import NOT_ACCURATE, catch_rate, crosstab
from vericite.eval.stats import bootstrap_ci
from vericite.schemas import LABELS

# (run_id, display name). Order = columns of the comparison table.
DEV_RUNS: tuple[tuple[str, str], ...] = (
    ("e2-dev-haiku-oracle", "Haiku oracle"),
    ("e2-dev-haiku-retrieved", "Haiku retrieved"),
    ("e2-dev-haiku-fullpaper", "Haiku full paper"),
    ("e2-dev-haiku-abstract", "Haiku abstract"),
    ("e3-dev-haiku", "E3 Haiku"),
    ("e3-dev-sonnet", "Sonnet retrieved"),
)

ERROR_TYPES = ("CONTRADICT", "NOT_SUBSTANTIATE", "OVERSIMPLIFY", "MISQUOTE", "ETIQUETTE")
# Gold fine label -> A1 row. INDIRECT_NOT_REVIEW is counted under INDIRECT, as in Table 1.
GROUP_OF = {f: f for f in FINE_TO_COARSE} | {"INDIRECT_NOT_REVIEW": "INDIRECT"}
GROUPS = (*ERROR_TYPES, "ACCURATE", "INDIRECT", "IRRELEVANT")
# Verifier error_type values that name each gold type (prompt v2, verify/prompts.py).
EXPECTED_ERROR_TYPES: dict[str, tuple[str, ...]] = {
    "CONTRADICT": ("contradiction",),
    "NOT_SUBSTANTIATE": ("not_addressed",),
    "OVERSIMPLIFY": ("overstatement", "wrong_population"),
    "MISQUOTE": ("numeric",),
    "ETIQUETTE": ("misattribution",),
}
ERROR_TYPE_ORDER = (
    "none",
    "contradiction",
    "not_addressed",
    "overstatement",
    "wrong_population",
    "numeric",
    "misattribution",
    "other",
)


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else float("nan")


def rate_ci(hits: Sequence[bool], boot: Mapping[str, int]) -> dict[str, Any]:
    """Share of True with a percentile-bootstrap CI over the citations (NaN if empty)."""
    h = np.asarray(hits, dtype=float)
    if h.size == 0:
        return {"estimate": float("nan"), "ci": [float("nan"), float("nan")], "k": 0, "n": 0}
    ci = bootstrap_ci(_mean, h, n_resamples=boot.get("n_resamples", 1000), seed=boot.get("seed", 0))
    return {"estimate": ci.estimate, "ci": [ci.lo, ci.hi], "k": int(h.sum()), "n": int(h.size)}


def type_rates(
    fine: Sequence[str], pred: Sequence[str | None], boot: Mapping[str, int]
) -> dict[str, dict[str, Any]]:
    """Per A1 row: n, prevalence, the rate of the row's target class and the flag rate."""
    groups = [GROUP_OF[f] for f in fine]
    n_total = len(fine)
    out: dict[str, dict[str, Any]] = {}
    for g in GROUPS:
        preds = [p for gg, p in zip(groups, pred, strict=True) if gg == g]
        target = NOT_ACCURATE if g in ERROR_TYPES else FINE_TO_COARSE[g]
        out[g] = {
            "coarse": FINE_TO_COARSE[g],
            "target": target,
            "n": len(preds),
            "prevalence": len(preds) / n_total if n_total else float("nan"),
            "rate": rate_ci([p == target for p in preds], boot),
            "flag_rate": rate_ci([p is not None and p != "ACCURATE" for p in preds], boot),
        }
    return out


def overall_rates(
    gold: Sequence[str], fine: Sequence[str], pred: Sequence[str | None], boot: Mapping[str, int]
) -> dict[str, dict[str, Any]]:
    """Catch rate over all NOT_ACCURATE citations, and without ETIQUETTE."""
    na = [p for g, p in zip(gold, pred, strict=True) if g == NOT_ACCURATE]
    na_noet = [
        p
        for g, f, p in zip(gold, fine, pred, strict=True)
        if g == NOT_ACCURATE and f != "ETIQUETTE"
    ]
    return {
        "all_not_accurate": rate_ci([p == NOT_ACCURATE for p in na], boot),
        "not_accurate_no_etiquette": rate_ci([p == NOT_ACCURATE for p in na_noet], boot),
        "all_not_accurate_flag": rate_ci([p is not None and p != "ACCURATE" for p in na], boot),
    }


def error_type_confusion(
    fine: Sequence[str], error_type: Sequence[str | None]
) -> dict[str, dict[str, int]]:
    """Counts of gold A1 row x predicted error_type, every row and column present."""
    tab = crosstab([GROUP_OF[f] for f in fine], [e or "none" for e in error_type])
    cols = list(ERROR_TYPE_ORDER) + sorted(
        {str(e) for row in tab.values() for e in row} - set(ERROR_TYPE_ORDER)
    )
    return {g: {c: int(tab.get(g, {}).get(c, 0)) for c in cols} for g in GROUPS}


def type_agreement(
    fine: Sequence[str], pred: Sequence[str | None], error_type: Sequence[str | None]
) -> dict[str, dict[str, Any]]:
    """Among caught errors of each type, the share whose error_type names the gold type."""
    out: dict[str, dict[str, Any]] = {}
    for g in ERROR_TYPES:
        caught = [
            e
            for f, p, e in zip(fine, pred, error_type, strict=True)
            if GROUP_OF[f] == g and p == NOT_ACCURATE
        ]
        k = sum(e in EXPECTED_ERROR_TYPES[g] for e in caught)
        out[g] = {
            "caught": len(caught),
            "matching": k,
            "share": k / len(caught) if caught else None,
        }
    return out


def analyse_run(rows: Sequence[dict], boot: Mapping[str, int]) -> dict[str, Any]:
    gold = [r["gold_label"] for r in rows]
    fine = [r["gold_fine_label"] for r in rows]
    pred = [r["pred_label"] for r in rows]
    etype = [r.get("error_type") for r in rows]
    return {
        "n": len(rows),
        "catch_rate": catch_rate(gold, pred),
        "overall": overall_rates(gold, fine, pred, boot),
        "by_type": type_rates(fine, pred, boot),
        "error_type_confusion": error_type_confusion(fine, etype),
        "error_type_agreement": type_agreement(fine, pred, etype),
    }


def duplicate_of(runs: Mapping[str, Sequence[dict]]) -> dict[str, str]:
    """run -> earlier run with the same iids, labels and error types (shown once)."""
    keys = {
        name: tuple((r["iid"], r["pred_label"], r.get("error_type")) for r in rows)
        for name, rows in runs.items()
    }
    out: dict[str, str] = {}
    names = list(runs)
    for i, name in enumerate(names):
        for prev in names[:i]:
            if prev not in out and keys[prev] == keys[name]:
                out[name] = prev
                break
    return out


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------


def _cell(r: dict[str, Any]) -> str:
    if not r["n"]:
        return "–"
    lo, hi = r["ci"]
    return f"{r['estimate']:.2f} [{lo:.2f}, {hi:.2f}]"


ROW_NAMES = {
    "CONTRADICT": "CONTRADICT",
    "NOT_SUBSTANTIATE": "NOT_SUBSTANTIATE",
    "OVERSIMPLIFY": "OVERSIMPLIFY",
    "MISQUOTE": "MISQUOTE",
    "ETIQUETTE": "ETIQUETTE",
    "ACCURATE": "ACCURATE (kept ACCURATE)",
    "INDIRECT": "INDIRECT (kept ACCURATE)",
    "IRRELEVANT": "IRRELEVANT (predicted IRRELEVANT)",
}
FLAG_ROW_NAMES = ROW_NAMES | {
    "ACCURATE": "ACCURATE (false alarm)",
    "INDIRECT": "INDIRECT (false alarm)",
    "IRRELEVANT": "IRRELEVANT (flagged)",
}


def _table(
    metrics: dict, shown: list[str], names: Mapping[str, str], key: str, ref: str
) -> list[str]:
    runs = metrics["runs"]
    head = "| gold type | n | prev. | " + " | ".join(names[r] for r in shown) + " |"
    lines = [head, "|---|---|---|" + "---|" * len(shown)]
    row_names = ROW_NAMES if key == "rate" else FLAG_ROW_NAMES
    for g in GROUPS:
        t = runs[ref]["by_type"][g]
        cells = []
        for r in shown:
            x = runs[r]["by_type"][g]
            c = _cell(x[key])
            if x["n"] != t["n"]:
                c += f" (n={x['n']})"
            cells.append(c)
        lines.append(
            f"| {row_names[g]} | {t['n']} | {t['prevalence']:.3f} | " + " | ".join(cells) + " |"
        )
        if g == "ETIQUETTE":
            for okey, label in (
                ("all_not_accurate" if key == "rate" else "all_not_accurate_flag", "all errors"),
                ("not_accurate_no_etiquette", "errors without ETIQUETTE"),
            ):
                if key != "rate" and okey == "not_accurate_no_etiquette":
                    continue
                o = runs[ref]["overall"][okey]
                cells = [_cell(runs[r]["overall"][okey]) for r in shown]
                lines.append(
                    f"| **{label}** | {o['n']} | {o['n'] / runs[ref]['n']:.3f} | "
                    + " | ".join(f"**{c}**" for c in cells)
                    + " |"
                )
    return lines


def a1_summary(metrics: dict) -> str:
    runs = metrics["runs"]
    names = metrics["names"]
    dup = metrics["duplicates"]
    shown = [r for r in runs if r not in dup]
    ref = next(r for r in shown if runs[r]["n"] == max(runs[x]["n"] for x in shown))
    split = "test" if str(metrics["run_id"]).startswith("a1-test") else "dev"
    lines = [
        f"# {metrics['run_id']}",
        "",
        (
            f"Analysis A1 on {split} (plan §6.2, M10): catch rate per gold fine-grained error "
            "type, re-analysed from the saved predictions (no API calls). Haiku and Sonnet at "
            "medium effort, 10 samples, label = majority vote. 95% percentile-bootstrap CIs "
            f"({metrics['bootstrap']['n_resamples']} resamples) over the citations of each type."
        ),
        "",
        (
            f"n = {runs[ref]['n']} citations. Small types have wide intervals, and a bootstrap "
            "CI of a 0/n or n/n rate collapses to a point. Read the rows as a description, not "
            "as differences between types."
            + (" Dev only; the test runs are in `a1-test`." if split == "dev" else "")
        ),
        "",
    ]
    if dup:
        lines += [
            "Identical predictions, shown once: "
            + "; ".join(f"{names[a]} = {names[b]} (`{a}` = `{b}`)" for a, b in dup.items())
            + ".",
            "",
        ]
    abstract = [r for r in shown if runs[r]["n"] != runs[ref]["n"]]
    if abstract:
        lines += [
            "The abstract-only arm has fewer citations (no abstract for some articles), so its "
            "n per type is given where it differs.",
            "",
        ]
    lines += [
        "## Catch rate per error type",
        "",
        (
            "Error-type rows: share predicted NOT_ACCURATE. Other rows: share predicted as their "
            "coarse class (INDIRECT includes INDIRECT_NOT_REVIEW)."
        ),
        "",
        *_table(metrics, shown, names, "rate", ref),
        "",
        "## Flag rate per type (predicted NOT_ACCURATE or IRRELEVANT)",
        "",
        (
            "What a user would see flagged. For the error types this is the catch rate plus the "
            "errors judged IRRELEVANT; for ACCURATE and INDIRECT it is the false-alarm rate."
        ),
        "",
        *_table(metrics, shown, names, "flag_rate", ref),
        "",
        "## Verifier error_type vs gold fine label",
        "",
        (
            "error_type = the majority among the samples that voted for the winning label; "
            "`none` when the verdict is ACCURATE."
        ),
    ]
    for r in shown:
        conf = runs[r]["error_type_confusion"]
        cols = [c for c in next(iter(conf.values())) if any(conf[g][c] for g in conf)]
        lines += [
            "",
            f"**{names[r]}** (`{r}`)",
            "",
            "| gold \\ error_type | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for g in GROUPS:
            lines.append(f"| {g} | " + " | ".join(str(conf[g][c]) for c in cols) + " |")
    lines += [
        "",
        "## Does the error_type name the gold type? (caught errors only)",
        "",
        (
            "Expected: CONTRADICT → contradiction; NOT_SUBSTANTIATE → not_addressed; "
            "OVERSIMPLIFY → overstatement or wrong_population; MISQUOTE → numeric; "
            "ETIQUETTE → misattribution."
        ),
        "",
        "| gold type | " + " | ".join(names[r] for r in shown) + " |",
        "|---|" + "---|" * len(shown),
    ]
    for g in ERROR_TYPES:
        cells = []
        for r in shown:
            a = runs[r]["error_type_agreement"][g]
            cells.append(f"{a['matching']}/{a['caught']}" if a["caught"] else "–")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def run_a1(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    from vericite.eval.llm_runs import read_run
    from vericite.eval.run_experiment import git_sha, write_run

    results = Path(args.results)
    pairs = [p.split("=", 1) if "=" in p else (p, p) for p in args.runs] if args.runs else DEV_RUNS
    runs: dict[str, list[dict]] = {}
    names: dict[str, str] = {}
    for run_id, name in pairs:
        cfg, rows = read_run(results / run_id)
        if cfg["run"]["split"] != "dev" and not args.final:
            raise SystemExit(f"{run_id} is a test run: A1 on test needs --final")
        runs[run_id], names[run_id] = rows, name
    boot = {"n_resamples": args.n_resamples, "seed": 0}
    run_id = "a1-test" if args.final else "a1-dev"
    if args.tag:
        run_id += f"-{args.tag}"
    metrics = {
        "run_id": run_id,
        "bootstrap": boot,
        "names": names,
        "duplicates": duplicate_of(runs),
        "groups": list(GROUPS),
        "labels": list(LABELS),
        "runs": {r: analyse_run(rows, boot) for r, rows in runs.items()},
    }
    summary = a1_summary(metrics)
    cfg = {
        "run": {
            "run_id": run_id,
            "experiment": "a1",
            "sources": list(runs),
            "git_sha": git_sha(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
        }
    }
    out_dir = results / run_id
    write_run(out_dir, cfg, [], metrics, summary)
    (out_dir / "predictions.jsonl").unlink()  # re-analysis: no per-citation output of its own
    out(summary)
    out(f"wrote {out_dir}")
    return 0


def add_subcommand(sub: argparse._SubParsersAction) -> None:
    from vericite.eval.run_experiment import RESULTS

    p = sub.add_parser("a1", help="catch rate per fine-grained error type (no API)")
    p.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="run_id or run_id=Name under --results (default: the dev E2/E3 runs)",
    )
    p.add_argument("--final", action="store_true", help="allow test-split source runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--n-resamples", type=int, default=1000)
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(fn=run_a1)
