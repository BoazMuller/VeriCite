# pilot-dev-haiku

claude-haiku-5-5, medium effort, evidence = retrieved, split = dev; n = 50 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.533 [0.39, 0.69] |
| catch rate (NOT_ACCURATE recall) | 0.562 [0.31, 0.80] |
| macro-F1 without ETIQUETTE | 0.594 [0.42, 0.78] |
| catch rate without ETIQUETTE | 0.800 [0.50, 1.00] |
| accuracy | 0.680 |
| ECE (10 bins), vote share | 0.276 |
| ECE (10 bins), verbal | 0.072 |
| accuracy at 80% coverage (vote share) | 0.756 |

Cost: $0.1219 actually billed in this run; nominal $0.2438 standard / $0.1219 batch; per 50-citation draft $0.244 standard / $0.122 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2817 | 2736 | 3519 |
| output | 412 | 416 | 843 |
| thinking | 249 | 250 | 684 |

Samples: 500/500 valid, 0 from cache. Attempts this run: 500 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.000.

Measured vs assumed (plan §15), per call:

| | measured mean | assumed |
|---|---|---|
| input tokens | 2817 | 2000 (heuristic 2350) |
| output tokens | 412 | 950 |
| thinking tokens | 249 | 800 |
| cost, standard | $0.00049 | $0.00068 |

Measured characters per input token: 2.85; fit: 2.48 chars/token + -80 overhead tokens.

| projected run | calls | standard | batch |
|---|---|---|---|
| E2 retrieved + oracle, test + dev | 18440 | $8.99 | $4.50 |
| E2 abstract only, test | 6060 | $2.96 | $1.48 |
| E2 full paper, test n=300 | 3000 | $4.72 | $2.36 |

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 24 | 4 | 2 |
| NOT_ACCURATE | 5 | 9 | 2 |
| IRRELEVANT | 0 | 3 | 1 |
