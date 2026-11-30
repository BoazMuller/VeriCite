# e2-test-haiku-oracle-final

claude-haiku-5-5, medium effort, evidence = oracle, split = test; n = 606 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.625 [0.57, 0.67] |
| catch rate (NOT_ACCURATE recall) | 0.529 [0.46, 0.61] |
| macro-F1 without ETIQUETTE | 0.624 [0.57, 0.68] |
| catch rate without ETIQUETTE | 0.546 [0.44, 0.65] |
| accuracy | 0.675 |
| ECE (10 bins), vote share | 0.268 |
| ECE (10 bins), verbal | 0.057 |
| accuracy at 80% coverage (vote share) | 0.729 |

Cost: $1.2334 actually billed in this run; nominal $2.4602 standard / $1.2301 batch; per 50-citation draft $0.203 standard / $0.101 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2381 | 2286 | 3104 |
| output | 336 | 195 | 710 |
| thinking | 175 | 0 | 536 |

Samples: 6050/6060 valid, 0 from cache. Attempts this run: 6082 billed; validation-retry rate 0.005, truncation rate 0.000, refusal rate 0.005, API retries 0; invalid evidence-id rate 0.000.

Oracle: 119 citations fell back to retrieved evidence (no gold). Gold-evidence-only subset (n = 487): macro-F1 0.415 [0.38, 0.45], macro-F1 over the labels present 0.415.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 284 | 93 | 9 |
| NOT_ACCURATE | 58 | 90 | 22 |
| IRRELEVANT | 1 | 13 | 35 |
