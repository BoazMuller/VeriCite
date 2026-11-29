# VeriCite: dev results (E0–E4, A1, τ)

All numbers are on the **dev split** (316 citations to 10 cited articles: 191 ACCURATE /
101 NOT_ACCURATE / 24 IRRELEVANT). They are for model and design choices only. The CIs are
wide (a 101-citation catch rate has a ±0.10 interval), so most differences between
configurations are within noise. **The test runs (606 citations, `--final`) come later.** They
are the numbers to compare with the published 0.52 and the §1.4 targets.

Setup: Claude Haiku 5.5 / Sonnet 5.5, medium effort, 10 samples per citation, label = majority
vote, prompt v2. Brackets are 95% percentile-bootstrap CIs over citations (1,000 resamples);
cluster-by-article CIs are in each `metrics.json`. Sources: `results/{e0,e1,e2,e3,e4}-dev-*`,
`results/a1-dev`, `results/tau-dev-haiku`, `results/compare-dev` (paired differences, costs,
confidence CIs) and `results/nli-check-dev`.

## 1. Reference points and retrieval (E0, E1)

| system | macro-F1 |
|---|---|
| majority class (ACCURATE) | 0.251 [0.24, 0.27] |
| published BM25 + MonoT5 + fine-tuned MultiVerS (Sarol et al., 2024), *test* | 0.52 |
| zero-shot NLI, DeBERTa-v3 (E4, same retrieved evidence) | 0.253 |

E1: the chosen retriever (BM25 + bge-base → RRF → bge-reranker-base → top 5) reaches
**recall@5 = 0.592 [0.53, 0.65]** on the 255 citations with gold evidence. That is well below
the §1.4 target of 0.80. bge-large is no better and about 3× slower.

## 2. Verdict quality and cost per arm (E2, E3)

| arm (model, evidence) | n | macro-F1 | catch rate | macro-F1 w/o ETIQUETTE | catch w/o ETIQUETTE | accuracy | per 50-citation draft, standard / batch |
|---|---|---|---|---|---|---|---|
| Haiku, oracle | 316 | 0.619 [0.54, 0.69] | 0.554 [0.46, 0.65] | 0.648 [0.56, 0.73] | 0.607 [0.48, 0.74] | 0.706 | $0.196 / $0.098 |
| **Haiku, retrieved (default)** | 316 | **0.599 [0.52, 0.67]** | **0.475 [0.39, 0.57]** | 0.625 [0.54, 0.70] | 0.492 [0.37, 0.60] | 0.696 | **$0.231 / $0.116** |
| Haiku, full paper (long context) | 316 | 0.593 [0.52, 0.66] | 0.436 [0.34, 0.55] | 0.629 [0.56, 0.69] | 0.475 [0.36, 0.60] | 0.677 | $0.158 / $0.079 |
| Haiku, abstract only | 293 | 0.532 [0.46, 0.60] | 0.528 [0.42, 0.63] | 0.540 [0.46, 0.61] | 0.561 [0.45, 0.69] | 0.584 | $0.207 / $0.104 |
| Sonnet, retrieved | 316 | 0.614 [0.53, 0.69] | 0.574 [0.48, 0.68] | 0.605 [0.52, 0.68] | 0.557 [0.43, 0.68] | 0.706 | $3.519 / $1.759 |

E3's Haiku arm is the E2 retrieved run reused from the cache: the predictions are identical, so
it is not independent evidence. Per-draft cost is the stored samples' tokens priced at
standard or Batch rates, 10 samples, verifier only (the evidence-check agent of E5 comes on
top). Spend on dev so far: pilot $1.89 + E2 $2.20 + E3 Sonnet $9.35 ≈ **$13.4** (Batch API).

| tokens per call (mean) | input | output | thinking (mean / median) | share of calls that think |
|---|---|---|---|---|
| Haiku retrieved | 2,797 | 366 | 204 / 184 | 55% |
| Haiku oracle / abstract | 2,352 / 2,509 | 313 / 326 | 155 / 0, 164 / 0 | 45% / 46% |
| Haiku full paper | 16,860 (98% cache reads) | 224 | 52 / 0 | 13% |
| Sonnet retrieved | 2,797 | 144 | **0 / 0** | 0% |

## 3. Key comparisons (paired bootstrap on the shared citations; `results/compare-dev`)

| comparison | n | Δ macro-F1 | Δ catch rate | Δ accuracy |
|---|---|---|---|---|
| **retrieval loss** = oracle − retrieved | 316 | +0.021 [−0.016, +0.056] | **+0.079 [+0.010, +0.144]** | +0.009 [−0.028, +0.051] |
| full paper − retrieved | 316 | −0.005 [−0.077, +0.073] | −0.040 [−0.164, +0.094] | −0.019 [−0.073, +0.035] |
| **paywall cost** = retrieved − abstract | 293 | **+0.073 [+0.006, +0.140]** | −0.045 [−0.145, +0.052] | **+0.126 [+0.072, +0.184]** |
| Sonnet − Haiku (retrieved) | 316 | +0.015 [−0.060, +0.094] | +0.099 [−0.011, +0.217] | +0.009 [−0.041, +0.063] |

**Retrieval loss.** Small on macro-F1 and accuracy, visible on the catch rate (the cluster CI
just touches 0: [+0.000, +0.171]). Retrieval found the gold evidence for 151 of the 255
citations that have any. On the 104 where it missed, oracle evidence lifts accuracy from 0.635 to
0.692 and the catch rate from 0.44 to 0.62. Where it hit, retrieved evidence does slightly
*better* than oracle (0.828 vs 0.808), because the oracle arm passes the gold sentences
without neighbouring context. So the oracle is not an upper bound per citation. The gap
between oracle and perfect (1 − 0.62 = 0.38 macro-F1) is the larger loss: it comes from reasoning or the labels, not
from retrieval. This is where E5 (re-search) can help at most on the missed 104.

**RAG vs long context.** Within noise on every metric (macro-F1 −0.005). §1.4 asks for "within
2 points at ≤ 25% of the cost": the accuracy half holds on dev, the cost half does not. On this
benchmark the full paper is *cheaper* ($0.158 vs $0.231 per draft). The paper sits in the cached
system prompt and each cited article has about 30 citations × 10 samples, so 98% of its input
tokens are cache reads; Haiku also thinks on only 13% of long-context calls. A live draft cites
each paper once or twice, so the cache amortises over the 10 samples only. A rough estimate
then puts long context at about the same cost as RAG with Haiku (~$0.24 per draft). RAG still
wins on latency, on papers over ~100k tokens (Haiku's price is 5× higher above 100k), and on
transparency (5 cited passages vs a whole paper). The full-paper arm has the lowest catch rate
(0.44): on long context Haiku says "not addressed" more often, and NOT_SUBSTANTIATE catch
drops to 0.32.

**Paywall cost.** Abstract-only loses 0.073 macro-F1 and 0.126 accuracy on the same 293
citations. It keeps **88% of the retrieved macro-F1** (0.532 / 0.605), which meets the §1.4
target of ≥ 80% on dev. Its catch rate is not lower, but only because it flags much more: 39%
of ACCURATE citations are flagged vs 17% with retrieval, and 5 of 6 INDIRECT. Which citations
can be checked from the abstract alone? Where the gold evidence lies in the abstract (n = 89),
accuracy is 0.730 (retrieved: 0.764). Where it lies only in the body (n = 85), it is 0.447
(retrieved: 0.718).

**Haiku vs Sonnet.** No distinguishable gain on macro-F1 (+0.015) or accuracy (+0.009) for
about 15× the cost ($3.52 vs $0.23 per draft at standard price). The +0.10 catch rate is not
significant and comes mostly from ETIQUETTE (0.60 vs 0.45); without ETIQUETTE Sonnet's
macro-F1 is *lower* (0.605 vs 0.625). Sonnet also finds fewer IRRELEVANT citations (0.38 vs
0.50). At medium effort Sonnet's adaptive thinking **never thinks** on this task (0 thinking
tokens in all 3,160 calls). Haiku thinks on about half its calls (mean 204, median 184 thinking
tokens). So E3 compares a non-thinking Sonnet with a lightly thinking Haiku, not two equally
deliberate models. D4 fixes effort for a clean comparison; the report should say this. Sonnet
is also far more unanimous (94% of citations get 10/10 votes vs 72% for Haiku).

## 4. Confidence: single call vs 10 votes (E4; `results/e4-dev-*`, CIs from `compare-dev`)

| source | Haiku ECE10 | Haiku acc@80% cov. | Sonnet ECE10 | Sonnet acc@80% cov. | distinct values (H / S) |
|---|---|---|---|---|---|
| (i) verbal, single call (sample 1) | **0.049 [0.03, 0.11]** | 0.738 [0.68, 0.79] | **0.083 [0.05, 0.13]** | **0.772 [0.72, 0.82]** | 23 / 22 |
| (ii) vote share, N = 10 | 0.237 [0.19, 0.29] | 0.753 [0.70, 0.80] | 0.284 [0.24, 0.33] | 0.721 [0.67, 0.77] | 6 / 5 |
| (ii) vote share, N = 3 | 0.251 [0.20, 0.30] | 0.745 [0.69, 0.80] | 0.285 [0.24, 0.33] | 0.716 [0.67, 0.76] | 3 / 2 |
| (iii) mean verbal, 10 samples | 0.061 [0.03, 0.11] | 0.738 [0.68, 0.79] | 0.091 [0.05, 0.14] | 0.773 [0.73, 0.83] | 49 / 46 |
| (iv) NLI softmax | 0.455 [0.40, 0.51] | 0.344 [0.28, 0.40] | (same evidence) | | 54 |

After isotonic recalibration (5-fold cross-fit on dev), vote share N = 10 reaches ECE 0.079
(Haiku) / 0.010 (Sonnet). The verbal sources stay at about 0.05. Macro-F1 of the label hardly
depends on voting: single call 0.602 vs majority of 10 0.599 (Haiku); 0.616 vs 0.614 (Sonnet).

Paired bootstrap, single-call verbal minus vote share N = 10:

| | Δ ECE10 raw | Δ acc@80 raw | Δ ECE10 recalibrated | Δ acc@80 recalibrated |
|---|---|---|---|---|
| Haiku | **−0.188 [−0.204, −0.122]** | −0.015 [−0.041, +0.014] | −0.032 [−0.076, +0.029] | −0.021 [−0.052, +0.010] |
| Sonnet | **−0.201 [−0.219, −0.167]** | **+0.050 [+0.022, +0.077]** | +0.042 [−0.005, +0.077] | **+0.045 [+0.012, +0.079]** |

**Reading.** The vote share clusters at 1.0: 72% of Haiku's and 94% of Sonnet's citations are
unanimous, yet only about 79% (Haiku) of those are correct. So the raw vote share is
overconfident (ECE 0.24–0.28), and it cannot rank most citations against each other. One call's
verbal confidence is well calibrated (ECE 0.05–0.08) and ranks at least as well: better for
Sonnet (+0.05 acc@80, CI excludes 0), tied for Haiku. The §1.4 criterion required voting to win
on both ECE and acc@80 with CIs excluding 0. **On dev it wins on neither, so sampling does not
pay off for confidence.** Recalibration repairs the vote share's ECE but not its ranking. The
plan's consequence (§6.2 E4) is to default to N = 1–3 with verbal confidence, which would cut the
verifier cost by up to 10× (Haiku: about $0.023 per draft at N = 1). That changes D9 and is the
user's decision, best confirmed on test first.

**NLI baseline** (`results/nli-check-dev`). The 0.253 macro-F1 is **genuine, not a bug**. The
label mapping (by name), the (premise, hypothesis) order and premise-only truncation all check
out against a float32 Hugging Face reference, and the stored logits reproduce exactly. Scoring
each passage separately (no truncation) gives 0.278. The model calls almost everything
"neutral": 187 of 316 citations map to IRRELEVANT (gold: 24). Only 22 of 101 errors are
contradictions, and NLI catches none of them. Its confidence carries no ranking information
(AUROC 0.50 for correct vs incorrect). Its low recalibrated ECE (0.017) is therefore an
artefact: temperature scaling flattens it to a near-constant ≈ 0.35. Calibration without
ranking is useless for abstention, so ECE should always be reported next to acc@80.

## 5. Error types (A1; `results/a1-dev`)

Catch rate = share predicted NOT_ACCURATE (95% CIs; tiny types have very wide intervals):

| gold type | n | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|---|
| CONTRADICT | 22 | 0.68 [0.50, 0.86] | 0.45 [0.23, 0.68] | 0.64 [0.41, 0.82] | 0.59 [0.36, 0.77] | 0.50 [0.27, 0.73] |
| NOT_SUBSTANTIATE | 25 | 0.60 [0.40, 0.76] | 0.56 [0.36, 0.76] | 0.32 [0.16, 0.52] | 0.62 [0.43, 0.81] | 0.52 [0.32, 0.72] |
| OVERSIMPLIFY | 8 | 0.25 [0.00, 0.62] | 0.25 [0.00, 0.62] | 0.38 [0.12, 0.75] | 0.25 [0.00, 0.62] | 0.62 [0.25, 1.00] |
| MISQUOTE | 6 | 0.83 [0.50, 1.00] | 0.67 [0.33, 1.00] | 0.67 [0.33, 1.00] | 0.67 [0.33, 1.00] | 0.83 [0.50, 1.00] |
| ETIQUETTE | 40 | 0.47 [0.33, 0.62] | 0.45 [0.30, 0.60] | 0.38 [0.23, 0.53] | 0.47 [0.31, 0.66] | 0.60 [0.45, 0.75] |
| INDIRECT (kept ACCURATE) | 6 | 0.67 | 1.00 | 0.67 | 0.17 | 0.83 |
| IRRELEVANT (recall) | 24 | 0.50 [0.29, 0.71] | 0.50 [0.29, 0.71] | 0.75 [0.58, 0.92] | 0.68 [0.47, 0.89] | 0.38 [0.17, 0.58] |

- **CONTRADICT suffers most from retrieval.** 0.68 with oracle vs 0.45 retrieved: the
  contradicting sentence has to be in the evidence. This matches the plan's expectation
  that contradictions are easiest *given* the evidence.
- **OVERSIMPLIFY is hardest for Haiku even with oracle evidence** (2/8). Sonnet catches 5/8,
  the one type where the bigger model may help (n = 8, so only a hint). This is also as the plan
  expected.
- **MISQUOTE** is caught well (4–5 of 6) in every arm, even from the abstract alone.
- **ETIQUETTE is caught by accident.** The verifier never names it: 0 of the 15–24 caught
  ETIQUETTE citations get `misattribution`; it calls them `not_addressed` or (Sonnet)
  `overstatement`.
- Counting IRRELEVANT verdicts as flags too, 0.59–0.67 of all errors are flagged in every arm
  (flag-rate table in `a1-dev`).
- In most arms the error_type names the gold type for most caught CONTRADICT,
  NOT_SUBSTANTIATE and MISQUOTE citations (e.g. Haiku oracle 10/15, 13/15, 3/5; the full-paper
  arm is the exception for NOT_SUBSTANTIATE, 3/8).

## 6. Abstention threshold τ (D10; `results/tau-dev-haiku`)

Default configuration (Haiku, retrieved, N = 10). A citation below τ is shown as NEEDS_REVIEW.
*Flag catch* = share of gold NOT_ACCURATE shown as NOT_ACCURATE or NEEDS_REVIEW; *review load*
= share of all citations not shown as ACCURATE. τ is chosen on dev and evaluated on the same
citations (in-sample).

| confidence | τ | coverage | accuracy kept | review load | flag catch |
|---|---|---|---|---|---|
| none | – | 1.000 | 0.696 | 0.358 | 0.475 |
| vote share | 1.0 | 0.725 | 0.786 [0.73, 0.84] | 0.481 | 0.693 |
| **vote share** | **0.9** | **0.832** | **0.741 [0.68, 0.79]** | **0.427** | **0.574** |
| vote share | 0.8 | 0.877 | 0.729 [0.68, 0.78] | 0.405 | 0.554 |
| mean verbal | 0.63 | 0.807 | 0.737 [0.69, 0.79] | 0.424 | 0.564 |
| mean verbal | 0.66 | 0.703 | 0.766 [0.71, 0.82] | 0.468 | 0.644 |
| vote share, verbal tie-break | 0.90 + verbal | 0.804 | 0.744 [0.69, 0.80] | 0.440 | 0.594 |

**Recommendation: τ = 0.9 on the vote share** (abstain unless at least 9 of 10 samples agree).
This is the highest threshold that keeps ≥ 80% coverage. It gives accuracy 0.741 on the kept
83%, and about a fifth more errors reach the user than with no threshold (flag catch 0.57 vs 0.48).
If the catch-rate target (≥ 0.70) matters more than coverage, τ = 1.0 (unanimous only) gets
0.69 at 72.5% coverage, but half of all citations then need a look. If the tool moves to N = 1
(section 4), the matching threshold is a verbal confidence of about 0.63. No threshold reaches
the §1.4 target of accuracy ≥ 0.80 at 80% coverage on dev; the best is about 0.75.
`configs/base.yaml` still has `tau: null`; set it once the user agrees.

## 7. Against the §1.4 targets (dev, default configuration)

| criterion | target | dev | status |
|---|---|---|---|
| macro-F1 | > 0.52 (test) | 0.599 [0.52, 0.67] | promising; lower CI bound at the target; decide on test |
| catch rate at the operating point | ≥ 0.70 | 0.57 (τ = 0.9), 0.69 (τ = 1.0) | not met |
| recall@5 | ≥ 0.80 | 0.592 | not met (E5 to recover some) |
| ECE, default configuration | ≤ 0.10 | vote share 0.237 raw / 0.079 recalibrated; verbal 0.061 | met only after recalibration or with verbal confidence |
| accuracy at 80% coverage | ≥ 0.80 | 0.753 | not met |
| RAG vs long context | within 2 points at ≤ 25% of the cost | −0.005 macro-F1; cost about equal | accuracy yes, cost no |
| abstract-only keeps ≥ 80% of full-text macro-F1 | ≥ 80% | 88% | met |
| cost per 50-citation draft (verifier only) | ≤ $0.50 | $0.231 standard | met, before the evidence-check agent |
| vote share beats single call | lower ECE and higher acc@80, CIs excl. 0 | worse ECE, acc@80 tied (Haiku) / worse (Sonnet) | not met: sampling does not pay off |

## 8. Things that look off or need a caveat

1. **Oracle is not an upper bound.** For 61 citations without gold evidence the oracle arm
   falls back to retrieved evidence. Where retrieval did find the gold, oracle (gold sentences
   only) does slightly worse than retrieved. Report oracle − retrieved as "retrieval loss on
   the 104 missed citations" rather than as a ceiling.
2. **Long context is cheap here because of the benchmark's structure.** About 30 citations per
   paper make prompt caching very effective (98% cache reads). This will not carry over to live
   drafts as is.
3. **Sonnet never thinks at medium effort**, so E3 is partly a thinking vs no-thinking
   comparison. Haiku's share of thinking calls also varies by arm (13% full paper, 45–55% short
   evidence).
4. **The abstract arm's higher catch rate is an artefact of over-flagging** (39% false alarms on
   ACCURATE). Its n is 293 (23 citations whose article has no abstract are excluded), so it is
   compared on the shared citations.
5. **ETIQUETTE** (40 of 101 dev errors) is never recognised as a citation-style problem; the
   no-ETIQUETTE rows are the cleaner view of what the verifier checks.
6. **NLI's recalibrated ECE (0.017) is meaningless**: the confidence is constant after
   scaling. A related point: bootstrap CIs of ECE can sit above a near-zero point estimate
   (e.g. Sonnet vote N = 3 recalibrated 0.005 [0.01, 0.06]), because ECE is biased upwards in
   resamples.
7. 13 of 316 NLI hypotheses keep a bracket fragment, because the corpus truncates some citing
   sentences mid-citation ("... inhibitor ["). This is harmless and left alone, since
   `strip_citations` also builds the retrieval queries.
8. The A1 cells for OVERSIMPLIFY (8), MISQUOTE (6) and INDIRECT (6) rest on a handful of
   citations; a 6/6 rate gives a degenerate [1.00, 1.00] bootstrap CI. Pool dev + test for
   the descriptive A1 table in the report, as planned.
