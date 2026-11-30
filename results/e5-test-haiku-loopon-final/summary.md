# e5-test-haiku-loopon-final

claude-haiku-5-5, medium effort, evidence = retrieved + re-search loop, split = test; n = 606 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.647 [0.60, 0.69] |
| catch rate (NOT_ACCURATE recall) | 0.482 [0.40, 0.56] |
| macro-F1 without ETIQUETTE | 0.637 [0.59, 0.69] |
| catch rate without ETIQUETTE | 0.443 [0.34, 0.54] |
| accuracy | 0.700 |
| ECE (10 bins), vote share | 0.233 |
| ECE (10 bins), verbal | 0.055 |
| accuracy at 80% coverage (vote share) | 0.751 |

Cost: $0.9558 actually billed in this run; nominal $3.0887 standard / $1.5444 batch; per 50-citation draft $0.255 standard / $0.127 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 3191 | 2983 | 4306 |
| output | 381 | 370 | 778 |
| thinking | 216 | 209 | 600 |

Samples: 6050/6060 valid, 3560 from cache. Attempts this run: 3378 billed; validation-retry rate 0.010, truncation rate 0.000, refusal rate 0.010, API retries 0; invalid evidence-id rate 0.000.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 308 | 72 | 6 |
| NOT_ACCURATE | 74 | 82 | 14 |
| IRRELEVANT | 1 | 14 | 34 |

## E5 (loop_on)

Trigger rate 0.411 (first check insufficient for 249 of 606), mean extra rounds 0.67, 1.41 checks per citation; stop reasons {'sufficient': 446, 'max_rounds': 159, 'check_failed': 1}.

| retrieval (citations with gold) | estimate [95% CI] |
|---|---|
| Recall@5, first round | 0.491 [0.45, 0.53] |
| recall of the final evidence set | 0.573 [0.53, 0.61] |
| recall@10, citing sentence, no agent | 0.667 [0.63, 0.70] |

Final minus first: +0.082 [+0.060, +0.107]; the first round missed the gold for 248 of 487, re-search found it for 40. Final evidence size: mean 6.9 passages.

| subset | n | macro-F1 | catch rate | accuracy |
|---|---|---|---|---|
| first_round_missed_gold | 248 | 0.465 [0.38, 0.58] | 0.476 [0.36, 0.60] | 0.677 |
| first_round_hit_gold | 239 | 0.405 [0.35, 0.45] | 0.378 [0.23, 0.53] | 0.774 |
| triggered | 249 | 0.602 [0.54, 0.66] | 0.625 [0.54, 0.72] | 0.590 |

Agent failures (§7): A1 bad query on 114 citations (57 of 408 extra rounds added nothing new; 114 of 154 rounds with gold still missing found none, 6 of them retrieved gold that the cap dropped). A2 premature stop: 168 of 394 'sufficient' answers on citations with gold had no gold in the evidence. No query: 0; failed checks: 1; searches with gold already present: 100.

Cost, verifier + checks: nominal $3.4820 standard / $1.7410 batch; per 50-citation draft $0.287 / $0.144; billed this run $0.9558. Checks alone: $0.3933 standard.
Latency: 2.41 sequential LLM calls per citation; extra retrieval 0.319 s mean (LLM latency not measured in batch mode; use --no-batch).

Paired bootstrap, loop_on - loop_off (95% CI over citations):

| subset | n | metric | on | off | on - off [95% CI] |
|---|---|---|---|---|---|
| overall | 606 | macro_f1 | 0.647 | 0.617 | +0.029 [-0.008, +0.063] |
| overall | 606 | catch_rate | 0.482 | 0.471 | +0.012 [-0.040, +0.067] |
| overall | 606 | accuracy | 0.700 | 0.667 | +0.033 [+0.008, +0.059] * |
| first_round_missed_gold | 248 | macro_f1 | 0.465 | 0.404 | +0.061 [+0.013, +0.125] * |
| first_round_missed_gold | 248 | catch_rate | 0.476 | 0.429 | +0.048 [-0.053, +0.150] |
| first_round_missed_gold | 248 | accuracy | 0.677 | 0.605 | +0.073 [+0.028, +0.113] * |
| triggered | 249 | macro_f1 | 0.602 | 0.519 | +0.083 [+0.022, +0.141] * |
| triggered | 249 | catch_rate | 0.625 | 0.606 | +0.019 [-0.064, +0.110] |
| triggered | 249 | accuracy | 0.590 | 0.510 | +0.080 [+0.020, +0.141] * |
