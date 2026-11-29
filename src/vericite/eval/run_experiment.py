"""Experiment runner; the test split requires --final (plan §6.3).

    uv run python -m vericite.eval.run_experiment e1             # E1 on dev
    uv run python -m vericite.eval.run_experiment e1 --limit 40  # quick smoke run (tagged)
    uv run python -m vericite.eval.run_experiment e1 --final     # E1 on test (logged)
    uv run python -m vericite.eval.run_experiment e0             # majority class (free)
    uv run python -m vericite.eval.run_experiment pilot          # dry run; --execute once approved
    uv run python -m vericite.eval.run_experiment e2 --arm all   # dry run
    uv run python -m vericite.eval.run_experiment e3 --model both
    uv run python -m vericite.eval.run_experiment e4 --source results/e2-dev-haiku-retrieved
    uv run python -m vericite.eval.run_experiment e5             # re-search loop off/on; dry run
    uv run python -m vericite.eval.run_experiment a1             # A1 error types (no API)
    uv run python -m vericite.eval.run_experiment tau            # abstention threshold on dev
    uv run python -m vericite.eval.run_experiment compare        # paired run differences, costs

The verifier experiments (pilot, E0, E2-E4) live in ``eval/llm_runs.py`` and E5 (evidence-check
agent) in ``eval/research_runs.py``; paid subcommands are
dry runs unless ``--execute`` is given and the user has approved the run_id. The re-analyses
(a1, tau, compare) live in ``vericite/analysis/`` and read saved predictions only.

Every run writes ``results/<run_id>/{config.yaml, predictions.jsonl, metrics.json}`` plus a
``summary.md`` table. run_id = ``<experiment>-<split>-<model>[-<tag>]``; E1 uses no LLM, so its
"model" field is ``local`` (e.g. ``e1-dev-local``, ``e1-test-local-final``).

E1 (plan §6.2): BM25 . dense x {MiniLM, bge-small, bge-base, bge-large} . hybrid (RRF) .
hybrid + bge-reranker-base, scored by recall@1/3/5/10 against the gold evidence sentences, with
1,000-resample bootstrap CIs over citations and over cited articles (cluster bootstrap), plus
indexing time per paper. Optional A5 ablation: bge dense retrieval without the query instruction.
No paid calls.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import yaml

from vericite.data.citation_integrity import ROOT, load_documents, load_instances
from vericite.eval.retrieval_metrics import hits_at_k
from vericite.eval.stats import bootstrap_ci
from vericite.fetch.index import IndexCache, retrievable_passages
from vericite.retrieval.dense import (
    BGE_QUERY_INSTRUCTION,
    Embedder,
    SentenceTransformerEmbedder,
    best_device,
    is_bge,
    short_name,
)
from vericite.retrieval.pipeline import RetrievalSettings, ScopedRetriever
from vericite.retrieval.query import build_query
from vericite.retrieval.rerank import CrossEncoderReranker, Reranker
from vericite.schemas import Instance, SourceDocument

CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"


# --------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = (
            deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def load_config(experiment_yaml: Path | str, base_yaml: Path | str = CONFIGS / "base.yaml") -> dict:
    base = yaml.safe_load(Path(base_yaml).read_text()) or {}
    exp = yaml.safe_load(Path(experiment_yaml).read_text()) or {}
    return deep_merge(base, exp)


def make_run_id(experiment: str, split: str, model: str, tag: str | None = None) -> str:
    return "-".join(x for x in (experiment, split, model, tag) if x)


def resolve_split(split: str, final: bool) -> str:
    """dev unless --final; test is refused without --final (plan §6.3)."""
    if final:
        return "test"
    if split == "test":
        raise SystemExit("the test split is locked: rerun with --final for a final test run")
    return split


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def log_test_run(run_id: str, results_root: Path) -> None:
    results_root.mkdir(parents=True, exist_ok=True)
    with (results_root / "test_runs.jsonl").open("a") as f:
        f.write(json.dumps({"run_id": run_id, "time": dt.datetime.now().isoformat()}) + "\n")


def write_run(
    out_dir: Path, config: dict, predictions: Sequence[dict], metrics: dict, summary: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    with (out_dir / "predictions.jsonl").open("w") as f:
        for row in predictions:
            f.write(json.dumps(row) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out_dir / "summary.md").write_text(summary)


# --------------------------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------------------------


class MemoReranker:
    """Caches cross-encoder scores per (query, text): the fused lists of the four embedders
    overlap heavily, so each pair is scored once."""

    def __init__(self, inner: Reranker):
        self.inner = inner
        self.name = inner.name
        self._memo: dict[tuple[str, str], float] = {}
        self.seconds = 0.0
        self.pairs_scored = 0

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        todo = list(dict.fromkeys(t for t in texts if (query, t) not in self._memo))
        if todo:
            t0 = time.perf_counter()
            s = self.inner.score(query, todo)
            self.seconds += time.perf_counter() - t0
            self.pairs_scored += len(todo)
            self._memo.update({(query, t): float(v) for t, v in zip(todo, s, strict=True)})
        return np.array([self._memo[(query, t)] for t in texts])


def variant_names(embedder_names: Sequence[str], methods: Sequence[str], ablate: bool) -> list[str]:
    names = ["bm25"] if "bm25" in methods else []
    for e in embedder_names:
        s = short_name(e)
        for m in methods:
            if m != "bm25":
                names.append(f"{m}:{s}")
        if ablate and is_bge(e) and "dense" in methods:
            names.append(f"dense:{s}:noinstr")
    return names


def run_e1_retrieval(
    instances: Sequence[Instance],
    docs: dict[str, SourceDocument],
    embedders: Sequence[Embedder],
    reranker: Reranker | None,
    cfg: dict,
    *,
    cache: IndexCache,
    noinstr_embedders: dict[str, Embedder] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[list[dict], dict]:
    """Rank every instance's cited document with every retriever variant.

    Returns per-instance prediction rows (top-``candidates`` pids per variant) and timing info.
    ``noinstr_embedders`` maps an embedder name to a copy without the bge query instruction
    (A5 ablation); it reuses the passage embeddings of the original.
    """
    rcfg = cfg.get("retrieval", {})
    settings = RetrievalSettings.from_config(rcfg)
    methods = cfg.get("methods", ["bm25", "dense", "hybrid", "hybrid_rerank"])
    bm25_cfg = rcfg.get("bm25", {})
    drop_backmatter = cfg.get("drop_backmatter", True)
    use_cache = cfg.get("use_index_cache", False)
    noinstr_embedders = noinstr_embedders or {}
    memo = MemoReranker(reranker) if reranker is not None else None

    by_doc: dict[str, list[Instance]] = defaultdict(list)
    for inst in instances:
        by_doc[inst.doc_id].append(inst)

    timing: dict = {
        "index_seconds": defaultdict(dict),
        "query_encode_seconds": defaultdict(float),
        "n_sentences": {},
    }
    rows: dict[str, dict] = {}
    for d_i, (doc_id, insts) in enumerate(sorted(by_doc.items())):
        doc = docs[doc_id]
        index = cache.build(
            doc,
            embedders,
            k1=bm25_cfg.get("k1", 1.5),
            b=bm25_cfg.get("b", 0.75),
            drop_backmatter=drop_backmatter,
            use_cache=use_cache,
        )
        timing["n_sentences"][doc_id] = len(index.passages)
        timing["index_seconds"]["bm25"][doc_id] = index.timings.get("bm25")
        for e in embedders:
            timing["index_seconds"][e.name][doc_id] = index.timings.get(e.name)
        progress(
            f"[{d_i + 1}/{len(by_doc)}] {doc_id}: {len(index.passages)} sentences, "
            f"{len(insts)} citations"
        )

        pid_set = set(index.pids)
        queries = [build_query(i.statement, i.context) for i in insts]
        for inst, q in zip(insts, queries, strict=True):
            gold = inst.gold_evidence or []
            rows[inst.iid] = {
                "iid": inst.iid,
                "doc_id": doc_id,
                "gold_label": inst.gold_label,
                "gold_fine_label": inst.gold_fine_label,
                "query": q,
                "gold_evidence": gold,
                "gold_reachable": [g for g in gold if g in pid_set],
                "retrieved": {},
            }

        base = ScopedRetriever(index, None, memo, settings)
        bm25_ranked = [base.bm25(q) for q in queries]
        if "bm25" in methods:
            for inst, r in zip(insts, bm25_ranked, strict=True):
                rows[inst.iid]["retrieved"]["bm25"] = [index.pids[i] for i in r]

        for e in embedders:
            s = short_name(e.name)
            ret = ScopedRetriever(index, e, memo, settings)
            t0 = time.perf_counter()
            qv = e.encode_queries(queries)
            timing["query_encode_seconds"][e.name] += time.perf_counter() - t0
            for k, (inst, q) in enumerate(zip(insts, queries, strict=True)):
                out = rows[inst.iid]["retrieved"]
                dense = ret.dense(q, qv[k])
                if "dense" in methods:
                    out[f"dense:{s}"] = [index.pids[i] for i in dense]
                if "hybrid" in methods or "hybrid_rerank" in methods:
                    fused = ret.hybrid(q, bm25_ranked=bm25_ranked[k], dense_ranked=dense)
                    if "hybrid" in methods:
                        out[f"hybrid:{s}"] = [index.pids[i] for i in fused]
                    if "hybrid_rerank" in methods and memo is not None:
                        rr = ret.hybrid_rerank(q, fused=fused)
                        out[f"hybrid_rerank:{s}"] = [index.pids[i] for i in rr]
            ni = noinstr_embedders.get(e.name)
            if ni is not None and "dense" in methods:
                ret_ni = ScopedRetriever(index, ni, None, settings)
                qv_ni = ni.encode_queries(queries)
                for k, (inst, q) in enumerate(zip(insts, queries, strict=True)):
                    rows[inst.iid]["retrieved"][f"dense:{s}:noinstr"] = [
                        index.pids[i] for i in ret_ni.dense(q, qv_ni[k])
                    ]

    timing["rerank_seconds"] = memo.seconds if memo else 0.0
    timing["rerank_pairs"] = memo.pairs_scored if memo else 0
    ordered = [rows[i.iid] for i in instances]
    return ordered, timing


def _nanmean(h: np.ndarray) -> float:
    h = h[~np.isnan(h)]
    return float(h.mean()) if h.size else float("nan")


def e1_metrics(
    rows: Sequence[dict],
    variants: Sequence[str],
    ks: Sequence[int] = (1, 3, 5, 10),
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """recall@k per variant with plain and cluster-by-article bootstrap CIs."""
    gold = [r["gold_evidence"] or None for r in rows]
    clusters = [r["doc_id"] for r in rows]
    out: dict = {}
    for v in variants:
        retrieved = [r["retrieved"].get(v, []) for r in rows]
        per_k = {}
        for k in ks:
            h = hits_at_k(retrieved, gold, k)
            ci = bootstrap_ci(_nanmean, h, n_resamples=n_resamples, seed=seed)
            cci = bootstrap_ci(_nanmean, h, n_resamples=n_resamples, seed=seed, clusters=clusters)
            per_k[f"recall@{k}"] = {
                "estimate": ci.estimate,
                "ci": [ci.lo, ci.hi],
                "cluster_ci": [cci.lo, cci.hi],
            }
        out[v] = per_k
    return out


def timing_summary(timing: dict, embedders: Sequence[str]) -> dict:
    n_sent = timing["n_sentences"]
    out = {}
    for name in ["bm25", *embedders]:
        secs = [s for s in timing["index_seconds"].get(name, {}).values() if s is not None]
        if not secs:
            continue
        total_sent = sum(
            n_sent[d] for d, s in timing["index_seconds"][name].items() if s is not None
        )
        out[name] = {
            "papers": len(secs),
            "mean_s_per_paper": statistics.fmean(secs),
            "median_s_per_paper": statistics.median(secs),
            "max_s_per_paper": max(secs),
            "ms_per_sentence": 1000 * sum(secs) / max(total_sent, 1),
        }
    return out


def cpu_index_timing(
    docs: Sequence[SourceDocument], embedder_names: Sequence[str], drop_backmatter: bool = True
) -> dict:
    """Seconds to embed each paper on CPU (A16 reports CPU time), after a warm-up call."""
    out = {}
    for name in embedder_names:
        emb = SentenceTransformerEmbedder(name, device="cpu")
        emb.encode_passages(["warm up"])
        secs = []
        for d in docs:
            texts = [p.text for p in retrievable_passages(d, drop_backmatter=drop_backmatter)]
            t0 = time.perf_counter()
            emb.encode_passages(texts)
            secs.append(time.perf_counter() - t0)
        out[name] = {
            "papers": len(secs),
            "mean_s_per_paper": statistics.fmean(secs),
            "per_paper_s": secs,
        }
    return out


def _fmt_ci(m: dict) -> str:
    return f"{m['estimate']:.3f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"


def e1_summary(run_id: str, metrics: dict, ks: Sequence[int]) -> str:
    lines = [
        f"# {run_id}",
        "",
        (
            f"n = {metrics['n_instances']} citations ({metrics['n_with_gold']} with gold "
            f"evidence; {metrics['n_gold_unreachable']} whose gold is only in filtered lines) "
            f"over {metrics['n_articles']} articles. Recall@k with 95% bootstrap CI over "
            "citations; cluster (article) CI in metrics.json."
        ),
        "",
        "| variant | " + " | ".join(f"R@{k}" for k in ks) + " |",
        "|---|" + "---|" * len(ks),
    ]
    for v, per_k in metrics["recall"].items():
        lines.append(f"| {v} | " + " | ".join(_fmt_ci(per_k[f"recall@{k}"]) for k in ks) + " |")
    lines += [
        "",
        f"Indexing time per paper ({metrics['device']}):",
        "",
        "| index | mean s/paper | median s/paper | ms/sentence |",
        "|---|---|---|---|",
    ]
    for name, t in metrics["indexing_time"].items():
        lines.append(
            f"| {short_name(name) if name != 'bm25' else 'bm25'} | "
            f"{t['mean_s_per_paper']:.3f} | {t['median_s_per_paper']:.3f} | "
            f"{t['ms_per_sentence']:.2f} |"
        )
    if metrics.get("indexing_time_cpu"):
        lines += ["", "CPU indexing time (subset):", ""]
        for name, t in metrics["indexing_time_cpu"].items():
            lines.append(
                f"- {short_name(name)}: {t['mean_s_per_paper']:.2f} s/paper ({t['papers']} papers)"
            )
    return "\n".join(lines) + "\n"


def run_e1(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    split = resolve_split(args.split, args.final)
    tag = "final" if args.final else None
    if args.limit:
        tag = "-".join(x for x in (tag, f"smoke{args.limit}") if x)
    if args.tag:
        tag = "-".join(x for x in (tag, args.tag) if x)
    run_id = make_run_id("e1", split, "local", tag)
    results_root = Path(args.results)
    if args.final:
        log_test_run(run_id, results_root)

    print(f"E1 {run_id}: loading Citation-Integrity ({split})", flush=True)
    docs = load_documents()
    instances = load_instances(split, allow_test=args.final)
    if args.limit:
        instances = instances[: args.limit]

    device = args.device or best_device()
    rcfg = cfg.get("retrieval", {})
    instruction = rcfg.get("bge_query_instruction", BGE_QUERY_INSTRUCTION)
    emb_names = cfg.get("embedders", [])
    embedders = [
        SentenceTransformerEmbedder(n, device=device, query_instruction=instruction)
        for n in emb_names
    ]
    noinstr = (
        {
            e.name: SentenceTransformerEmbedder(e.name, device=device, use_query_instruction=False)
            for e in embedders
            if is_bge(e.name)
        }
        if cfg.get("bge_instruction_ablation", False)
        else {}
    )
    methods = cfg.get("methods", [])
    reranker = (
        CrossEncoderReranker(rcfg.get("reranker", "BAAI/bge-reranker-base"), device=device)
        if "hybrid_rerank" in methods
        else None
    )
    for e in embedders:  # warm up (model load + first MPS call) so it is not timed as indexing
        e.encode_passages(["warm up"])
    if reranker is not None:
        reranker.score("warm up", ["warm up"])

    cache = IndexCache(args.cache_root)
    t0 = time.perf_counter()
    rows, timing = run_e1_retrieval(
        instances,
        docs,
        embedders,
        reranker,
        cfg,
        cache=cache,
        noinstr_embedders=noinstr,
        progress=lambda m: print(m, flush=True),
    )
    wall = time.perf_counter() - t0

    ks = cfg.get("ks", [1, 3, 5, 10])
    variants = variant_names(emb_names, methods, bool(noinstr))
    bcfg = cfg.get("bootstrap", {})
    metrics = {
        "run_id": run_id,
        "split": split,
        "n_instances": len(rows),
        "n_with_gold": sum(bool(r["gold_evidence"]) for r in rows),
        "n_gold_unreachable": sum(
            bool(r["gold_evidence"]) and not r["gold_reachable"] for r in rows
        ),
        "n_articles": len({r["doc_id"] for r in rows}),
        "device": device,
        "recall": e1_metrics(
            rows, variants, ks, n_resamples=bcfg.get("n_resamples", 1000), seed=bcfg.get("seed", 0)
        ),
        "indexing_time": timing_summary(timing, emb_names),
        "query_encode_seconds_total": dict(timing["query_encode_seconds"]),
        "rerank_seconds_total": timing["rerank_seconds"],
        "rerank_pairs": timing["rerank_pairs"],
        "wall_seconds": wall,
    }
    n_cpu = cfg.get("cpu_timing_docs", 0)
    if n_cpu and not args.skip_cpu_timing:
        doc_ids = sorted({r["doc_id"] for r in rows})[:n_cpu]
        print(f"CPU indexing timing on {len(doc_ids)} papers", flush=True)
        metrics["indexing_time_cpu"] = cpu_index_timing(
            [docs[d] for d in doc_ids], emb_names, cfg.get("drop_backmatter", True)
        )

    run_config = cfg | {
        "run": {
            "run_id": run_id,
            "experiment": "e1",
            "split": split,
            "final": args.final,
            "limit": args.limit,
            "device": device,
            "git_sha": git_sha(),
            "python": platform.python_version(),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
        }
    }
    summary = e1_summary(run_id, metrics, ks)
    out_dir = results_root / run_id
    write_run(out_dir, run_config, rows, metrics, summary)
    print(summary)
    print(f"wrote {out_dir}")
    return 0


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_experiment")
    sub = parser.add_subparsers(dest="experiment", required=True)

    e1 = sub.add_parser("e1", help="retrieval and embedders (no LLM, free)")
    e1.add_argument("--config", default=str(CONFIGS / "experiments" / "e1.yaml"))
    e1.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    e1.add_argument("--final", action="store_true", help="run on the locked test split")
    e1.add_argument("--limit", type=int, default=None, help="first N instances (smoke run)")
    e1.add_argument("--tag", default=None)
    e1.add_argument("--device", default=None, help="mps / cpu / cuda (default: best available)")
    e1.add_argument("--results", default=str(RESULTS))
    e1.add_argument("--cache-root", default="~/.vericite/cache")
    e1.add_argument("--skip-cpu-timing", action="store_true")
    e1.set_defaults(fn=run_e1)

    from vericite.eval import llm_runs  # imported here: llm_runs imports this module

    llm_runs.add_subcommands(sub)

    from vericite.eval import research_runs

    research_runs.add_subcommand(sub)

    from vericite.analysis import abstention, compare, error_types

    error_types.add_subcommand(sub)
    abstention.add_subcommand(sub)
    compare.add_subcommand(sub)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
