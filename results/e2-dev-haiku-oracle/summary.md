# e2-dev-haiku-oracle

claude-haiku-5-5, medium effort, evidence = oracle, split = dev; n = 316 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.619 [0.54, 0.69] |
| catch rate (NOT_ACCURATE recall) | 0.554 [0.46, 0.65] |
| macro-F1 without ETIQUETTE | 0.648 [0.56, 0.73] |
| catch rate without ETIQUETTE | 0.607 [0.48, 0.74] |
| accuracy | 0.706 |
| ECE (10 bins), vote share | 0.236 |
| ECE (10 bins), verbal | 0.062 |
| accuracy at 80% coverage (vote share) | 0.751 |

Cost: $0.5964 actually billed in this run; nominal $1.2377 standard / $0.6189 batch; per 50-citation draft $0.196 standard / $0.098 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2352 | 2312 | 2913 |
| output | 313 | 184 | 672 |
| thinking | 155 | 0 | 506 |

Samples: 3160/3160 valid, 100 from cache. Attempts this run: 3060 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.000.

Oracle: 61 citations fell back to retrieved evidence (no gold). Gold-evidence-only subset (n = 255): macro-F1 0.470 [0.43, 0.51], macro-F1 over the labels present 0.705.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 155 | 35 | 1 |
| NOT_ACCURATE | 33 | 56 | 12 |
| IRRELEVANT | 2 | 10 | 12 |
