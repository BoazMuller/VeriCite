# e2-dev-haiku-fullpaper

claude-haiku-5-5, medium effort, evidence = full_paper, split = dev; n = 316 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.593 [0.52, 0.66] |
| catch rate (NOT_ACCURATE recall) | 0.436 [0.34, 0.55] |
| macro-F1 without ETIQUETTE | 0.629 [0.56, 0.69] |
| catch rate without ETIQUETTE | 0.475 [0.36, 0.60] |
| accuracy | 0.677 |
| ECE (10 bins), vote share | 0.287 |
| ECE (10 bins), verbal | 0.114 |
| accuracy at 80% coverage (vote share) | 0.721 |

Cost: $0.4999 actually billed in this run; nominal $0.9998 standard / $0.4999 batch; per 50-citation draft $0.158 standard / $0.079 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 16860 | 17479 | 22848 |
| output | 224 | 175 | 588 |
| thinking | 52 | 0 | 410 |

Samples: 3160/3160 valid, 0 from cache. Attempts this run: 3160 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.001.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 152 | 29 | 10 |
| NOT_ACCURATE | 35 | 44 | 22 |
| IRRELEVANT | 1 | 5 | 18 |
