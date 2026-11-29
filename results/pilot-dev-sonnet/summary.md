# pilot-dev-sonnet

claude-sonnet-5-5, medium effort, evidence = retrieved, split = dev; n = 50 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.567 [0.39, 0.74] |
| catch rate (NOT_ACCURATE recall) | 0.688 [0.45, 0.90] |
| macro-F1 without ETIQUETTE | 0.502 [0.31, 0.68] |
| catch rate without ETIQUETTE | 0.500 [0.17, 0.80] |
| accuracy | 0.680 |
| ECE (10 bins), vote share | 0.300 |
| ECE (10 bins), verbal | 0.093 |
| accuracy at 80% coverage (vote share) | 0.717 |

Cost: $1.7739 actually billed in this run; nominal $3.5479 standard / $1.7739 batch; per 50-citation draft $3.548 standard / $1.774 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2817 | 2736 | 3519 |
| output | 146 | 146 | 175 |
| thinking | 0 | 0 | 0 |

Samples: 500/500 valid, 0 from cache. Attempts this run: 500 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.018.

Measured vs assumed (plan §15), per call:

| | measured mean | assumed |
|---|---|---|
| input tokens | 2817 | 2000 (heuristic 2350) |
| output tokens | 146 | 950 |
| thinking tokens | 0 | 800 |
| cost, standard | $0.00710 | $0.01350 |

Measured characters per input token: 2.85; fit: 2.48 chars/token + -80 overhead tokens.

| projected run | calls | standard | batch |
|---|---|---|---|
| E3 Sonnet, test n=300 | 3000 | $21.28 | $10.64 |

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 22 | 7 | 1 |
| NOT_ACCURATE | 5 | 11 | 0 |
| IRRELEVANT | 0 | 3 | 1 |
