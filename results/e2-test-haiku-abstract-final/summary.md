# e2-test-haiku-abstract-final

claude-haiku-5-5, medium effort, evidence = abstract_only, split = test; n = 575 citations (31 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.565 [0.52, 0.61] |
| catch rate (NOT_ACCURATE recall) | 0.503 [0.42, 0.57] |
| macro-F1 without ETIQUETTE | 0.557 [0.51, 0.60] |
| catch rate without ETIQUETTE | 0.479 [0.38, 0.58] |
| accuracy | 0.621 |
| ECE (10 bins), vote share | 0.311 |
| ECE (10 bins), verbal | 0.113 |
| accuracy at 80% coverage (vote share) | 0.668 |

Cost: $1.1895 actually billed in this run; nominal $2.3740 standard / $1.1870 batch; per 50-citation draft $0.206 standard / $0.103 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2450 | 2424 | 2732 |
| output | 336 | 201 | 685 |
| thinking | 171 | 0 | 516 |

Samples: 5740/5750 valid, 0 from cache. Attempts this run: 5771 billed; validation-retry rate 0.005, truncation rate 0.000, refusal rate 0.005, API retries 0; invalid evidence-id rate 0.000.

Abstract sources: {'corpus': 535, 'pubmed': 40}; excluded (no abstract): 31.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 240 | 95 | 29 |
| NOT_ACCURATE | 52 | 82 | 29 |
| IRRELEVANT | 1 | 11 | 35 |
