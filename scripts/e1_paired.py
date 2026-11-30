"""Paired comparison of retrieval variants from a saved E1 run (no models, no API).

    uv run python scripts/e1_paired.py results/e1-train-local
    uv run python scripts/e1_paired.py results/e1-test-local-final --k 5

For each pair (reranked pipeline vs an alternative) it reports the R@k difference with a paired
bootstrap 95% CI over citations and a cluster (article) CI, resampling the same citations for
both variants. Writes ``paired_r<k>.json`` and ``paired_r<k>.md`` into the run folder. Used for
the final tool's reranker decision (docs/findings.md, decision of 30 Nov 2026).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vericite.eval.retrieval_metrics import hits_at_k
from vericite.eval.stats import paired_bootstrap

FROZEN = "hybrid_rerank:bge-base"
ALTERNATIVES = ("hybrid:bge-base", "dense:bge-base")


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.any(~np.isnan(x)) else float("nan")


def compare(run_dir: Path, k: int, n_resamples: int, seed: int) -> dict:
    rows = [json.loads(line) for line in (run_dir / "predictions.jsonl").open()]
    gold = [r["gold_evidence"] or None for r in rows]
    keep = [i for i, g in enumerate(gold) if g]
    clusters = [rows[i]["doc_id"] for i in keep]

    def hits(variant: str) -> np.ndarray:
        h = hits_at_k([r["retrieved"].get(variant, []) for r in rows], gold, k)
        return h[keep]

    frozen = hits(FROZEN)
    out = {"run": run_dir.name, "k": k, "n_citations": len(keep), "frozen": FROZEN, "pairs": []}
    for alt in ALTERNATIVES:
        other = hits(alt)
        pb = paired_bootstrap(_nanmean, (frozen,), (other,), n_resamples=n_resamples, seed=seed)
        pc = paired_bootstrap(
            _nanmean, (frozen,), (other,), n_resamples=n_resamples, seed=seed, clusters=clusters
        )
        out["pairs"].append(
            {
                "a": FROZEN,
                "b": alt,
                "recall_a": pb.estimate_a,
                "recall_b": pb.estimate_b,
                "diff": pb.diff,
                "ci": [pb.lo, pb.hi],
                "cluster_ci": [pc.lo, pc.hi],
            }
        )
    return out


def to_markdown(res: dict) -> str:
    k = res["k"]
    lines = [
        f"# Paired R@{k}: {res['frozen']} vs alternatives ({res['run']})",
        "",
        f"n = {res['n_citations']} citations with gold evidence; paired bootstrap 95% CIs "
        "(citations; articles as clusters).",
        "",
        f"| A − B | R@{k} A | R@{k} B | difference | 95% CI | cluster CI |",
        "|---|---|---|---|---|---|",
    ]
    for p in res["pairs"]:
        lines.append(
            f"| {p['a']} − {p['b']} | {p['recall_a']:.3f} | {p['recall_b']:.3f} | "
            f"{p['diff']:+.3f} | [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] | "
            f"[{p['cluster_ci'][0]:+.3f}, {p['cluster_ci'][1]:+.3f}] |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = compare(args.run_dir, args.k, args.n_resamples, args.seed)
    (args.run_dir / f"paired_r{args.k}.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (args.run_dir / f"paired_r{args.k}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
