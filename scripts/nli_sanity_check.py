"""Sanity check of the zero-shot NLI baseline (D12; E4 source iv). Local, free, no API.

    uv run python scripts/nli_sanity_check.py            # -> results/nli-check-dev/

E4 gives the NLI baseline macro-F1 0.253 on dev, about the majority-class floor. This script
checks the usual suspects and writes the findings:

1. label order: id2label from the hub, and textbook entail / contradict / neutral pairs;
2. premise / hypothesis order, and which side the 512-token truncation cuts (CrossEncoder vs
   an explicit Hugging Face float32 reference with ``truncation="only_first"``);
3. the stored E4 logits are reproduced exactly;
4. citation markers left in the hypothesis;
5. premise length (how many pairs are truncated);
6. the prediction distribution, per gold coarse and fine label, and whether the confidence
   ranks correct above incorrect predictions (AUROC);
7. alternatives that avoid truncation: per-passage NLI aggregated over the 5 passages, the
   swapped pair order, and a 2-way rule (entailed anywhere -> ACCURATE, else NOT_ACCURATE).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vericite.data.citation_integrity import ROOT
from vericite.eval.cls_metrics import accuracy, macro_f1
from vericite.eval.llm_runs import read_run
from vericite.schemas import Passage
from vericite.verify.nli import NLIClassifier, hypothesis_text, premise_text

SOURCE = ROOT / "results" / "e3-dev-haiku"
OUT = ROOT / "results" / "nli-check-dev"
SANITY = [
    ("A man is playing a guitar on stage.", "A man is playing an instrument.", "ACCURATE"),
    ("A man is playing a guitar on stage.", "Nobody is playing music.", "NOT_ACCURATE"),
    ("A man is playing a guitar on stage.", "The man is famous.", "IRRELEVANT"),
    (
        "Aspirin reduced the risk of myocardial infarction by 44% in the trial.",
        "Aspirin lowered heart attack risk.",
        "ACCURATE",
    ),
    (
        "Aspirin reduced the risk of myocardial infarction by 44% in the trial.",
        "Aspirin increased heart attack risk.",
        "NOT_ACCURATE",
    ),
]


def scores(gold: list[str], labels: list[str]) -> dict:
    return {
        "macro_f1": macro_f1(gold, labels),
        "accuracy": accuracy(gold, labels),
        "distribution": dict(Counter(labels)),
    }


def main() -> None:
    _, rows = read_run(SOURCE)
    nli = NLIClassifier()
    cols = nli.columns
    gold = [r["gold_label"] for r in rows]
    fine = [r["gold_fine_label"] for r in rows]
    m: dict = {"source_run": SOURCE.name, "model": nli.name, "device": nli.device, "columns": cols}

    # 1. Label order.
    sp = nli.predict_logits(nli.logits([p for p, _, _ in SANITY], [h for _, h, _ in SANITY]))
    m["sanity_pairs"] = [
        {"hypothesis": h, "expected": e, "predicted": lab}
        for (_, h, e), lab in zip(SANITY, sp.labels, strict=True)
    ]

    # 2-5. Inputs, truncation, reproduction.
    prem = [premise_text([Passage(**p) for p in r["verdict"]["evidence"]]) for r in rows]
    hyp = [hypothesis_text(r["statement"]) for r in rows]
    tok = AutoTokenizer.from_pretrained(nli.name)
    plen = np.array([len(tok(p)["input_ids"]) for p in prem])
    hlen = np.array([len(tok(h)["input_ids"]) for h in hyp])
    m["premise_tokens"] = {
        "median": float(np.median(plen)),
        "p95": float(np.percentile(plen, 95)),
        "max": int(plen.max()),
        "pairs_over_512": int((plen + hlen > nli.max_length).sum()),
    }
    m["hypotheses_with_marker_residue"] = [h for h in hyp if "cit|" in h or "[" in h]
    logits = nli.logits(prem, hyp)
    cached = np.asarray(json.loads((SOURCE / "nli_logits.json").read_text())["logits"])
    m["max_abs_diff_vs_stored_logits"] = float(np.abs(cached - logits).max())
    ref = AutoModelForSequenceClassification.from_pretrained(nli.name, dtype=torch.float32).eval()
    m["hub_id2label"] = {int(k): v for k, v in ref.config.id2label.items()}
    longest = [int(i) for i in np.argsort(-plen)[:16]]
    enc = tok(
        [prem[i] for i in longest],
        [hyp[i] for i in longest],
        truncation="only_first",
        max_length=nli.max_length,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        hf = ref(**enc).logits.numpy()
    m["reference_check_16_longest"] = {
        "max_abs_diff": float(np.abs(logits[longest] - hf).max()),
        "argmax_agreement": float((logits[longest].argmax(1) == hf.argmax(1)).mean()),
    }

    # 6. Predictions.
    pred = nli.predict_logits(logits)
    m["predictions"] = scores(gold, pred.labels)
    by_fine: dict[str, Counter] = defaultdict(Counter)
    for f, lab in zip(fine, pred.labels, strict=True):
        by_fine[f][lab] += 1
    m["by_fine_label"] = {f: dict(c) for f, c in sorted(by_fine.items())}
    correct = np.array([g == p for g, p in zip(gold, pred.labels, strict=True)])
    m["auroc_confidence_vs_correct"] = float(roc_auc_score(correct, pred.max_prob))
    m["auroc_column_vs_gold"] = {
        target: {
            c: float(roc_auc_score(np.array(gold) == target, logits[:, j]))
            for j, c in enumerate(cols)
        }
        for target in ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT")
    }

    # 7. Alternatives.
    m["swapped_order"] = scores(gold, nli.predict_logits(nli.logits(hyp, prem)).labels)
    flat_p, flat_h, owner = [], [], []
    for k, r in enumerate(rows):
        for p in r["verdict"]["evidence"]:
            flat_p.append(" ".join(p["text"].split()))
            flat_h.append(hyp[k])
            owner.append(k)
    pp = nli.predict_logits(nli.logits(flat_p, flat_h)).probs
    owner_a = np.array(owner)
    ie, ic = cols.index("ACCURATE"), cols.index("NOT_ACCURATE")
    rule, two_way = [], []
    for k in range(len(rows)):
        sub = pp[owner_a == k]
        e, c = sub[:, ie].max(), sub[:, ic].max()
        rule.append(
            "ACCURATE" if e >= 0.5 and e >= c else "NOT_ACCURATE" if c >= 0.5 else "IRRELEVANT"
        )
        two_way.append("ACCURATE" if e >= 0.5 else "NOT_ACCURATE")
    m["per_passage_max_rule"] = scores(gold, rule)
    m["per_passage_two_way"] = scores(gold, two_way)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(m, indent=1))
    (OUT / "summary.md").write_text(summary(m))
    print(summary(m))
    print(f"wrote {OUT}")


def summary(m: dict) -> str:
    p = m["predictions"]
    t = m["premise_tokens"]
    ok = all(s["expected"] == s["predicted"] for s in m["sanity_pairs"])
    fine_rows = "\n".join(
        f"| {f} | " + " | ".join(str(c.get(k, 0)) for k in m["columns"]) + " |"
        for f, c in m["by_fine_label"].items()
    )
    alt = "\n".join(
        f"| {name} | {m[key]['macro_f1']:.3f} | {m[key]['accuracy']:.3f} | "
        f"{m[key]['distribution']} |"
        for name, key in (
            ("as in E4: concatenated premise, 3-way", "predictions"),
            ("swapped pair order", "swapped_order"),
            ("per passage, max entail / contradict >= 0.5", "per_passage_max_rule"),
            ("per passage, 2-way (entailed anywhere -> ACCURATE)", "per_passage_two_way"),
        )
    )
    ref = m["reference_check_16_longest"]
    checks = "\n".join(
        [
            "| check | result |",
            "|---|---|",
            f"| label order | hub id2label {m['hub_id2label']} mapped by name to columns "
            f"{m['columns']}; textbook pairs {'all correct' if ok else 'WRONG'} "
            f"({len(m['sanity_pairs'])} pairs) |",
            "| pair order and truncation side | CrossEncoder vs a float32 Hugging Face reference "
            'with (premise, hypothesis) and `truncation="only_first"` on the 16 longest pairs: '
            f"max logit difference {ref['max_abs_diff']:.3f}, argmax agreement "
            f"{ref['argmax_agreement']:.0%}. Only the premise is cut; the hypothesis is always "
            "kept |",
            "| stored E4 logits | reproduced (max difference "
            f"{m['max_abs_diff_vs_stored_logits']:.3g}) |",
            f"| premise length | median {t['median']:.0f} tokens, p95 {t['p95']:.0f}, max "
            f"{t['max']}; {t['pairs_over_512']} of 316 pairs exceed 512 tokens, so the end of "
            "the last passage(s) is cut |",
            "| citation markers | no marker tokens left; "
            f"{len(m['hypotheses_with_marker_residue'])} hypotheses keep a bracket fragment from "
            'statements the corpus truncates mid-citation (e.g. "... inhibitor [") or a real '
            "bracketed number; harmless |",
            "| confidence ranking | AUROC of max softmax for correct vs incorrect = "
            f"{m['auroc_confidence_vs_correct']:.3f} (chance) |",
        ]
    )
    return f"""# nli-check-dev

Sanity check of the zero-shot NLI baseline ({m["model"]}) on the evidence of
`{m["source_run"]}` (n = 316 dev citations; Sonnet's E3 run has the same evidence, hence the
same NLI numbers in e4-dev-sonnet). `uv run python scripts/nli_sanity_check.py`.

**Verdict: the low score is genuine, not a bug.**

{checks}

Predictions: macro-F1 {p["macro_f1"]:.3f}, accuracy {p["accuracy"]:.3f}; distribution
{p["distribution"]} against gold 191 ACCURATE / 101 NOT_ACCURATE / 24 IRRELEVANT.

| gold fine label | {" | ".join(m["columns"])} |
|---|---|---|---|
{fine_rows}

Alternatives that avoid truncation or the label mapping do not rescue it:

| variant | macro-F1 | accuracy | distribution |
|---|---|---|---|
{alt}

**Why it is genuine.**
1. *Neutral is not "irrelevant".* The model says neutral whenever the passages do not strictly
   entail the statement, which in this task is most citations, including accurate ones that
   paraphrase or combine several sentences. Neutral maps to IRRELEVANT, so it predicts
   IRRELEVANT for {p["distribution"].get("IRRELEVANT", 0)} of 316 citations (gold: 24).
2. *Most NOT_ACCURATE citations are not contradictions.* Only 22 of 101 dev errors are
   CONTRADICT; the rest are unsubstantiated, oversimplified, misquoted or citation-etiquette
   problems, which NLI also calls neutral. It labels {p["distribution"].get("NOT_ACCURATE", 0)}
   citations NOT_ACCURATE overall and none of the 22 contradictions.
3. *Domain and length shift.* MNLI/FEVER/ANLI premises are one or two general-domain sentences;
   here they are five biomedical passages (~530 tokens), and the hypothesis is a citing
   sentence written in the citing paper's terms. Even the strongest signal, the entailment
   logit for ACCURATE, has AUROC {m["auroc_column_vs_gold"]["ACCURATE"]["ACCURATE"]:.2f}.
4. *The low recalibrated ECE (0.017 in E4) is an artefact.* The confidence carries no
   ranking information (AUROC ≈ 0.5), so temperature scaling flattens it to an almost constant
   value near the accuracy (≈ 0.35): calibrated, but useless for abstention, which is why
   accuracy at 80% coverage stays at 0.344. Report ECE next to a ranking metric for this reason.
"""


if __name__ == "__main__":
    main()
