# e3-test-sonnet-final

claude-sonnet-5-5, medium effort, evidence = retrieved, split = test; n = 606 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.653 [0.60, 0.70] |
| catch rate (NOT_ACCURATE recall) | 0.612 [0.54, 0.69] |
| macro-F1 without ETIQUETTE | 0.616 [0.56, 0.67] |
| catch rate without ETIQUETTE | 0.536 [0.44, 0.63] |
| accuracy | 0.718 |
| ECE (10 bins), vote share | 0.272 |
| ECE (10 bins), verbal | 0.064 |
| accuracy at 80% coverage (vote share) | 0.729 |

Cost: $21.3935 actually billed in this run; nominal $42.7871 standard / $21.3935 batch; per 50-citation draft $3.530 standard / $1.765 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2792 | 2736 | 3253 |
| output | 148 | 147 | 178 |
| thinking | 0 | 0 | 0 |

Samples: 6060/6060 valid, 0 from cache. Attempts this run: 6060 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.002.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 305 | 72 | 9 |
| NOT_ACCURATE | 62 | 104 | 4 |
| IRRELEVANT | 3 | 21 | 26 |
