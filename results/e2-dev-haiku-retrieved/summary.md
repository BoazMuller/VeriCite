# e2-dev-haiku-retrieved

claude-haiku-5-5, medium effort, evidence = retrieved, split = dev; n = 316 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.599 [0.52, 0.67] |
| catch rate (NOT_ACCURATE recall) | 0.475 [0.39, 0.57] |
| macro-F1 without ETIQUETTE | 0.625 [0.54, 0.70] |
| catch rate without ETIQUETTE | 0.492 [0.37, 0.60] |
| accuracy | 0.696 |
| ECE (10 bins), vote share | 0.237 |
| ECE (10 bins), verbal | 0.061 |
| accuracy at 80% coverage (vote share) | 0.753 |

Cost: $0.4937 actually billed in this run; nominal $1.4622 standard / $0.7311 batch; per 50-citation draft $0.231 standard / $0.116 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2797 | 2750 | 3249 |
| output | 366 | 344 | 771 |
| thinking | 204 | 184 | 598 |

Samples: 3160/3160 valid, 1010 from cache. Attempts this run: 2150 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.000.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 160 | 28 | 3 |
| NOT_ACCURATE | 41 | 48 | 12 |
| IRRELEVANT | 2 | 10 | 12 |
