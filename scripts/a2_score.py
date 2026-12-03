"""Score the thesis runs (A2) against the author's hand labels (plan §4.2, protocol step 3).

    uv run python scripts/a2_score.py                     # every run file that exists
    uv run python scripts/a2_score.py --runs a2-thesis-haiku

Inputs (git-ignored, contain draft text): ``data/thesis/labels_template.csv`` and
``data/thesis/<run_id>.jsonl``. Outputs:

- ``results/a2-thesis/metrics.json`` and ``summary.md``: counts only, no draft text (committed).
- ``data/thesis/a2_rows.csv``: one row per citation with label and each run's status (git-ignored).

Scoring: a citation is *flagged* when the tool's status is NOT_ACCURATE, IRRELEVANT or
NEEDS_REVIEW. Hand label ``problem`` = positive, ``supported`` = negative; ``cant_tell`` and
empty labels are left out of the 2x2 table and counted separately. NEEDS_REVIEW is split into
"no source" (nothing readable, so no verdict) and "below tau" (judged, low confidence).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "data" / "thesis"
OUT = ROOT / "results" / "a2-thesis"
RUNS = {
    "a2-thesis-haiku": "A: automatic (sealed)",
    "a2-thesis-haiku-pdfmissing": "B: + PDFs for no-source works",
    "a2-thesis-haiku-pdfall": "C: + PDFs for abstract-only works too",
}
FLAGGED = {"NOT_ACCURATE", "IRRELEVANT", "NEEDS_REVIEW"}
TYPO = {"outout_of_context": "out_of_context"}


def n_revised(labels: dict[str, dict[str, str]]) -> int:
    return sum(v["revised"] for v in labels.values())


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    labels = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # final_label: the author's label after rechecking the tool's objections (if any)
            final = (r.get("final_label") or "").strip()
            label = (final or r["my_label"].strip()).lower() or "cant_tell"
            ptype = ((r.get("final_type") if final else None) or r["problem_type"]).strip().lower()
            labels[r["iid"]] = {
                "label": label,
                "type": TYPO.get(ptype, ptype),
                "cite_key": r["cite_key"],
                "statement": r["statement"],
                "revised": bool(final) and final.lower() != r["my_label"].strip().lower(),
            }
    return labels


def review_kind(row: dict) -> str:
    """For NEEDS_REVIEW: 'no_source' if there was nothing to judge, else 'below_tau'."""
    v = row.get("verdict")
    return "no_source" if not v or v.get("label") is None else "below_tau"


def score(rows: list[dict], labels: dict[str, dict[str, str]]) -> dict:
    by_iid = {r["iid"]: r for r in rows}
    if set(by_iid) != set(labels):
        raise SystemExit(f"citation ids differ between labels and run ({len(by_iid)} rows)")
    status = Counter(r["status"] for r in rows)
    coverage = Counter((r.get("document") or {}).get("coverage") or "none" for r in rows)
    review = Counter(review_kind(r) for r in rows if r["status"] == "NEEDS_REVIEW")
    cells = Counter()
    by_coverage: dict[str, Counter] = {}
    for iid, lab in labels.items():
        r = by_iid[iid]
        if lab["label"] not in ("problem", "supported"):
            cells["excluded"] += 1
            continue
        flagged = r["status"] in FLAGGED
        pos = lab["label"] == "problem"
        cell = {(True, True): "tp", (True, False): "fp", (False, True): "fn", (False, False): "tn"}[
            (flagged, pos)
        ]
        cells[cell] += 1
        # false alarms by why they were raised: a verdict, low confidence, or no source
        if cell == "fp":
            kind = r["status"]
            if kind == "NEEDS_REVIEW":
                kind += "_" + review_kind(r)
            cells["fp_" + kind.lower()] += 1
        cov = (r.get("document") or {}).get("coverage") or "none"
        by_coverage.setdefault(cov, Counter())[cell] += 1
    tp, fp, fn, tn = (cells[k] for k in ("tp", "fp", "fn", "tn"))
    n = tp + fp + fn + tn
    # judged-only view: the model's verdict alone (NOT_ACCURATE/IRRELEVANT vs ACCURATE)
    verdict_cells = Counter()
    for iid, lab in labels.items():
        r = by_iid[iid]
        if lab["label"] in ("problem", "supported") and r["status"] != "NEEDS_REVIEW":
            verdict_cells[(r["status"] != "ACCURATE", lab["label"] == "problem")] += 1
    return {
        "n_citations": len(rows),
        "n_scored": n,
        "status": dict(status),
        "needs_review": dict(review),
        "coverage": dict(coverage),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "excluded_cant_tell": cells["excluded"],
        "false_alarms_by_reason": {k[3:]: v for k, v in cells.items() if k.startswith("fp_")},
        "flag_precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "review_load": (tp + fp) / n if n else None,
        "cleared_share": (tn + fn) / n if n else None,
        "verdict_only": {
            "n": sum(verdict_cells.values()),
            "flag_and_problem": verdict_cells[(True, True)],
            "flag_and_supported": verdict_cells[(True, False)],
            "accurate_and_problem": verdict_cells[(False, True)],
            "accurate_and_supported": verdict_cells[(False, False)],
        },
        "cells_by_coverage": {k: dict(v) for k, v in sorted(by_coverage.items())},
        "cost_usd": round(sum((r.get("verdict") or {}).get("cost_usd") or 0 for r in rows), 4),
    }


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.0%}"


def summary_md(results: dict[str, dict], labels: dict[str, dict[str, str]]) -> str:
    lab = Counter(v["label"] for v in labels.values())
    types = Counter(v["type"] for v in labels.values() if v["label"] == "problem")
    lines = [
        "# A2: the thesis, scored against the author's hand labels",
        "",
        f"54 citation instances, 33 cited works. Hand labels: {dict(lab)}; problem types: "
        f"{dict(types)}. Flagged = Not accurate, Irrelevant or Needs review. "
        "`cant_tell` / unlabelled rows are left out of the 2x2 table.",
        "",
        "Labels: the author labelled every citation before seeing any tool output; for the "
        "citations the tool flagged, the author then checked the tool's specific objections "
        f"against the sources and relabelled {n_revised(labels)} as problems after confirming "
        "them. The table uses these final labels.",
        "",
        "| Run | full text / abstract / none | flagged | correct flags | false alarms "
        "| misses | flag precision | recall | review load | cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rid, m in results.items():
        cov = m["coverage"]
        none = cov.get("unverifiable", 0) + cov.get("none", 0) + cov.get("unresolved", 0)
        lines.append(
            f"| {RUNS.get(rid, rid)} | {cov.get('full_text', 0)} / {cov.get('abstract_only', 0)} / "
            f"{none} | {m['tp'] + m['fp']} | {m['tp']} | {m['fp']} | {m['fn']} "
            f"| {pct(m['flag_precision'])} | {pct(m['recall'])} | {pct(m['review_load'])} "
            f"| ${m['cost_usd']:.2f} |"
        )
    lines += ["", "## Why false alarms were raised", ""]
    lines += [
        "| Run | status counts | needs review (no source / below τ) | false alarms by reason |"
    ]
    lines += ["|---|---|---|---|"]
    for rid, m in results.items():
        nr = m["needs_review"]
        lines.append(
            f"| {RUNS.get(rid, rid)} | {m['status']} | {nr.get('no_source', 0)} / "
            f"{nr.get('below_tau', 0)} | {m['false_alarms_by_reason']} |"
        )
    lines += ["", "## Verdicts alone (citations the model judged confidently)", ""]
    lines += ["| Run | n | flagged + problem | flagged + supported | accurate + problem |"]
    lines += ["|---|---|---|---|---|"]
    for rid, m in results.items():
        v = m["verdict_only"]
        lines.append(
            f"| {RUNS.get(rid, rid)} | {v['n']} | {v['flag_and_problem']} "
            f"| {v['flag_and_supported']} | {v['accurate_and_problem']} |"
        )
    lines += [
        "",
        "Source: `scripts/a2_score.py`; row-level file (git-ignored): `data/thesis/a2_rows.csv`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    args = ap.parse_args(argv)
    labels = load_labels(THESIS / "labels_template.csv")
    results, run_rows = {}, {}
    for rid in args.runs:
        path = THESIS / f"{rid}.jsonl"
        if not path.exists():
            print(f"skip {rid}: {path.name} not found")
            continue
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        run_rows[rid] = {r["iid"]: r for r in rows}
        results[rid] = score(rows, labels)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.md").write_text(summary_md(results, labels), encoding="utf-8")
    with (THESIS / "a2_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iid", "cite_key", "my_label", "problem_type", *results, "statement"])
        for iid, lab in labels.items():
            cells = []
            for rid in results:
                r = run_rows[rid][iid]
                s = r["status"]
                if s == "NEEDS_REVIEW":
                    s += f" ({review_kind(r)})"
                cov = (r.get("document") or {}).get("coverage") or "none"
                cells.append(f"{s} [{cov}]")
            w.writerow([iid, lab["cite_key"], lab["label"], lab["type"], *cells, lab["statement"]])
    print((OUT / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
