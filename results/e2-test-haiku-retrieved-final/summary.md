# e2-test-haiku-retrieved-final

claude-haiku-5-5, medium effort, evidence = retrieved, split = test; n = 606 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.617 [0.57, 0.67] |
| catch rate (NOT_ACCURATE recall) | 0.471 [0.39, 0.54] |
| macro-F1 without ETIQUETTE | 0.610 [0.56, 0.66] |
| catch rate without ETIQUETTE | 0.443 [0.35, 0.55] |
| accuracy | 0.667 |
| ECE (10 bins), vote share | 0.264 |
| ECE (10 bins), verbal | 0.069 |
| accuracy at 80% coverage (vote share) | 0.726 |

Cost: $1.1354 actually billed in this run; nominal $2.8369 standard / $1.4185 batch; per 50-citation draft $0.234 standard / $0.117 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2792 | 2736 | 3253 |
| output | 378 | 368 | 764 |
| thinking | 213 | 206 | 590 |

Samples: 6050/6060 valid, 1180 from cache. Attempts this run: 4900 billed; validation-retry rate 0.006, truncation rate 0.000, refusal rate 0.006, API retries 0; invalid evidence-id rate 0.000.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 288 | 84 | 14 |
| NOT_ACCURATE | 74 | 80 | 16 |
| IRRELEVANT | 1 | 12 | 36 |
