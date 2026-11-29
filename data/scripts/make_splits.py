"""Write data/splits.json from the official Citation-Integrity splits (plan §4.1) and print
dataset statistics, also saved to results/dataset_stats.json.

    uv run python data/scripts/make_splits.py [--raw-dir data/raw/citation_integrity]

splits.json lists instance ids (``<ref_id>/<citing file stem>``) per split after removing
duplicate (statement, cited article) pairs, plus the articles per split and the dropped ids.
It contains ids only, no corpus text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vericite.data.citation_integrity import (
    DEFAULT_RAW,
    DEFAULT_SPLITS,
    FINE_TO_COARSE,
    ROOT,
    SPLITS,
    dataset_stats,
    load_citation_integrity,
)

DEFAULT_STATS = ROOT / "results" / "dataset_stats.json"


def build_splits(ci) -> dict:
    return {
        "source": "Citation-Integrity (Sarol et al., 2024), official splits; deduplicated",
        "fine_to_coarse": FINE_TO_COARSE,
        "splits": {s: [i.iid for i in ci.instances[s]] for s in SPLITS},
        "articles": {
            s: sorted(d for d, split in ci.article_split.items() if split == s) for s in SPLITS
        },
        "dropped_duplicates": {s: [d["dropped"] for d in ci.duplicates[s]] for s in SPLITS},
    }


def print_stats(stats: dict) -> None:
    print(f"{'split':6} {'raw':>5} {'dups':>4} {'inst':>5} {'arts':>4} {'abs':>4}  coarse labels")
    for s, v in stats["splits"].items():
        coarse = ", ".join(f"{k} {n}" for k, n in v["coarse_labels"].items())
        print(
            f"{s:6} {v['instances_raw']:5} {v['duplicates_dropped']:4} {v['instances']:5} "
            f"{v['articles']:4} {v['articles_with_marked_abstract']:4}  {coarse}"
        )
    print("\nfine labels:")
    for s, v in stats["splits"].items():
        print(f"  {s:6} " + ", ".join(f"{k} {n}" for k, n in v["fine_labels"].items()))
    print("\ngold evidence (instances with any / evidence in abstract: any, all):")
    for s, v in stats["splits"].items():
        print(
            f"  {s:6} {v['instances_with_gold_evidence']} / "
            f"{v['gold_evidence_in_abstract_any']}, {v['gold_evidence_in_abstract_all']}"
        )
    t1 = stats["paper_table1"]
    print(f"\npaper Table 1 reproduced: {t1['matches']} (total {t1['reproduced']['TOTAL']})")
    print("fine -> coarse vs coarse label implied by the multivers jsonl files:")
    for s, c in stats["label_check"].items():
        print(
            f"  {s:6} {c['n_coarse_mismatches']} mismatches {c['coarse_mismatches']}; "
            f"fine-label mismatches {c['n_fine_mismatches']}"
        )
    print(f"missing gold-evidence sentence ids: {stats['missing_evidence_pids']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--stats-out", type=Path, default=DEFAULT_STATS)
    args = ap.parse_args(argv)

    ci = load_citation_integrity(args.raw_dir)
    stats = dataset_stats(ci)
    args.out.write_text(json.dumps(build_splits(ci), indent=1) + "\n")
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, indent=2) + "\n")
    print_stats(stats)
    print(f"\nwrote {args.out} and {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
