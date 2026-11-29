# e3-dev-sonnet

claude-sonnet-5-5, medium effort, evidence = retrieved, split = dev; n = 316 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.614 [0.53, 0.69] |
| catch rate (NOT_ACCURATE recall) | 0.574 [0.48, 0.68] |
| macro-F1 without ETIQUETTE | 0.605 [0.52, 0.68] |
| catch rate without ETIQUETTE | 0.557 [0.43, 0.68] |
| accuracy | 0.706 |
| ECE (10 bins), vote share | 0.284 |
| ECE (10 bins), verbal | 0.091 |
| accuracy at 80% coverage (vote share) | 0.721 |

Cost: $9.3461 actually billed in this run; nominal $22.2401 standard / $11.1200 batch; per 50-citation draft $3.519 standard / $1.759 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2797 | 2750 | 3249 |
| output | 144 | 144 | 174 |
| thinking | 0 | 0 | 0 |

Samples: 3160/3160 valid, 500 from cache. Attempts this run: 2660 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.003.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 156 | 33 | 2 |
| NOT_ACCURATE | 40 | 58 | 3 |
| IRRELEVANT | 2 | 13 | 9 |
