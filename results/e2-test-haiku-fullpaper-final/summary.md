# e2-test-haiku-fullpaper-final

claude-haiku-5-5, medium effort, evidence = full_paper, split = test; n = 300 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.567 [0.50, 0.63] |
| catch rate (NOT_ACCURATE recall) | 0.452 [0.34, 0.56] |
| macro-F1 without ETIQUETTE | 0.569 [0.50, 0.64] |
| catch rate without ETIQUETTE | 0.447 [0.30, 0.58] |
| accuracy | 0.647 |
| ECE (10 bins), vote share | 0.314 |
| ECE (10 bins), verbal | 0.123 |
| accuracy at 80% coverage (vote share) | 0.690 |

Cost: $0.5195 actually billed in this run; nominal $1.0391 standard / $0.5195 batch; per 50-citation draft $0.173 standard / $0.087 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 19100 | 16134 | 40415 |
| output | 219 | 179 | 571 |
| thinking | 44 | 0 | 402 |

Samples: 3000/3000 valid, 0 from cache. Attempts this run: 3000 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.001.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 137 | 36 | 18 |
| NOT_ACCURATE | 26 | 38 | 20 |
| IRRELEVANT | 1 | 5 | 19 |
