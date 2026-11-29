# e2-dev-haiku-abstract

claude-haiku-5-5, medium effort, evidence = abstract_only, split = dev; n = 293 citations (23 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.532 [0.46, 0.60] |
| catch rate (NOT_ACCURATE recall) | 0.528 [0.42, 0.63] |
| macro-F1 without ETIQUETTE | 0.540 [0.46, 0.61] |
| catch rate without ETIQUETTE | 0.561 [0.45, 0.69] |
| accuracy | 0.584 |
| ECE (10 bins), vote share | 0.342 |
| ECE (10 bins), verbal | 0.154 |
| accuracy at 80% coverage (vote share) | 0.614 |

Cost: $0.6065 actually billed in this run; nominal $1.2130 standard / $0.6065 batch; per 50-citation draft $0.207 standard / $0.104 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2509 | 2474 | 3129 |
| output | 326 | 190 | 673 |
| thinking | 164 | 0 | 505 |

Samples: 2930/2930 valid, 0 from cache. Attempts this run: 2930 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.000.

Abstract sources: {'corpus': 211, 'pubmed': 82}; excluded (no abstract): 23.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 111 | 59 | 15 |
| NOT_ACCURATE | 31 | 47 | 11 |
| IRRELEVANT | 2 | 4 | 13 |
