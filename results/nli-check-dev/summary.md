# nli-check-dev

Sanity check of the zero-shot NLI baseline (MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) on the evidence of
`e3-dev-haiku` (n = 316 dev citations; Sonnet's E3 run has the same evidence, hence the
same NLI numbers in e4-dev-sonnet). `uv run python scripts/nli_sanity_check.py`.

**Verdict: the low score is genuine, not a bug.**

| check | result |
|---|---|
| label order | hub id2label {0: 'entailment', 1: 'neutral', 2: 'contradiction'} mapped by name to columns ['ACCURATE', 'IRRELEVANT', 'NOT_ACCURATE']; textbook pairs all correct (5 pairs) |
| pair order and truncation side | CrossEncoder vs a float32 Hugging Face reference with (premise, hypothesis) and `truncation="only_first"` on the 16 longest pairs: max logit difference 0.005, argmax agreement 100%. Only the premise is cut; the hypothesis is always kept |
| stored E4 logits | reproduced (max difference 0) |
| premise length | median 530 tokens, p95 814, max 1665; 232 of 316 pairs exceed 512 tokens, so the end of the last passage(s) is cut |
| citation markers | no marker tokens left; 13 hypotheses keep a bracket fragment from statements the corpus truncates mid-citation (e.g. "... inhibitor [") or a real bracketed number; harmless |
| confidence ranking | AUROC of max softmax for correct vs incorrect = 0.501 (chance) |

Predictions: macro-F1 0.253, accuracy 0.329; distribution
{'IRRELEVANT': 187, 'ACCURATE': 117, 'NOT_ACCURATE': 12} against gold 191 ACCURATE / 101 NOT_ACCURATE / 24 IRRELEVANT.

| gold fine label | ACCURATE | IRRELEVANT | NOT_ACCURATE |
|---|---|---|---|
| ACCURATE | 81 | 97 | 7 |
| CONTRADICT | 8 | 14 | 0 |
| ETIQUETTE | 9 | 30 | 1 |
| INDIRECT | 3 | 3 | 0 |
| IRRELEVANT | 5 | 17 | 2 |
| MISQUOTE | 2 | 4 | 0 |
| NOT_SUBSTANTIATE | 7 | 17 | 1 |
| OVERSIMPLIFY | 2 | 5 | 1 |

Alternatives that avoid truncation or the label mapping do not rescue it:

| variant | macro-F1 | accuracy | distribution |
|---|---|---|---|
| as in E4: concatenated premise, 3-way | 0.253 | 0.329 | {'IRRELEVANT': 187, 'ACCURATE': 117, 'NOT_ACCURATE': 12} |
| swapped pair order | 0.248 | 0.329 | {'IRRELEVANT': 167, 'ACCURATE': 134, 'NOT_ACCURATE': 15} |
| per passage, max entail / contradict >= 0.5 | 0.278 | 0.342 | {'IRRELEVANT': 182, 'ACCURATE': 114, 'NOT_ACCURATE': 20} |
| per passage, 2-way (entailed anywhere -> ACCURATE) | 0.348 | 0.503 | {'NOT_ACCURATE': 200, 'ACCURATE': 116} |

**Why it is genuine.**
1. *Neutral is not "irrelevant".* The model says neutral whenever the passages do not strictly
   entail the statement, which in this task is most citations, including accurate ones that
   paraphrase or combine several sentences. Neutral maps to IRRELEVANT, so it predicts
   IRRELEVANT for 187 of 316 citations (gold: 24).
2. *Most NOT_ACCURATE citations are not contradictions.* Only 22 of 101 dev errors are
   CONTRADICT; the rest are unsubstantiated, oversimplified, misquoted or citation-etiquette
   problems, which NLI also calls neutral. It labels 12
   citations NOT_ACCURATE overall and none of the 22 contradictions.
3. *Domain and length shift.* MNLI/FEVER/ANLI premises are one or two general-domain sentences;
   here they are five biomedical passages (~530 tokens), and the hypothesis is a citing
   sentence written in the citing paper's terms. Even the strongest signal, the entailment
   logit for ACCURATE, has AUROC 0.60.
4. *The low recalibrated ECE (0.017 in E4) is an artefact.* The confidence carries no
   ranking information (AUROC ≈ 0.5), so temperature scaling flattens it to an almost constant
   value near the accuracy (≈ 0.35): calibrated, but useless for abstention, which is why
   accuracy at 80% coverage stays at 0.344. Report ECE next to a ranking metric for this reason.
