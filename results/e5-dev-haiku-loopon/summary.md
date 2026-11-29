# e5-dev-haiku-loopon

claude-haiku-5-5, medium effort, evidence = retrieved + re-search loop, split = dev; n = 316 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.664 [0.59, 0.73] |
| catch rate (NOT_ACCURATE recall) | 0.475 [0.38, 0.57] |
| macro-F1 without ETIQUETTE | 0.697 [0.62, 0.76] |
| catch rate without ETIQUETTE | 0.508 [0.38, 0.63] |
| accuracy | 0.731 |
| ECE (10 bins), vote share | 0.214 |
| ECE (10 bins), verbal | 0.045 |
| accuracy at 80% coverage (vote share) | 0.777 |

Cost: $0.4887 actually billed in this run; nominal $1.5744 standard / $0.7872 batch; per 50-citation draft $0.249 standard / $0.125 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 3168 | 2967 | 4240 |
| output | 363 | 316 | 782 |
| thinking | 198 | 159 | 602 |

Samples: 3160/3160 valid, 1850 from cache. Attempts this run: 1757 billed; validation-retry rate 0.000, truncation rate 0.000, refusal rate 0.000, API retries 0; invalid evidence-id rate 0.000.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 168 | 21 | 2 |
| NOT_ACCURATE | 46 | 48 | 7 |
| IRRELEVANT | 2 | 7 | 15 |

## E5 (loop_on)

Trigger rate 0.415 (first check insufficient for 131 of 316), mean extra rounds 0.69, 1.41 checks per citation; stop reasons {'max_rounds': 87, 'sufficient': 229}.

| retrieval (citations with gold) | estimate [95% CI] |
|---|---|
| Recall@5, first round | 0.592 [0.53, 0.65] |
| recall of the final evidence set | 0.686 [0.63, 0.74] |
| recall@10, citing sentence, no agent | 0.706 [0.65, 0.76] |

Final minus first: +0.094 [+0.059, +0.129]; the first round missed the gold for 104 of 255, re-search found it for 24. Final evidence size: mean 6.9 passages.

| subset | n | macro-F1 | catch rate | accuracy |
|---|---|---|---|---|
| first_round_missed_gold | 104 | 0.440 [0.37, 0.50] | 0.500 [0.33, 0.67] | 0.702 |
| first_round_hit_gold | 151 | 0.490 [0.43, 0.54] | 0.500 [0.33, 0.68] | 0.841 |
| triggered | 131 | 0.618 [0.52, 0.71] | 0.550 [0.42, 0.68] | 0.603 |

Agent failures (§7): A1 bad query on 55 citations (27 of 218 extra rounds added nothing new; 57 of 81 rounds with gold still missing found none, 3 of them retrieved gold that the cap dropped). A2 premature stop: 60 of 200 'sufficient' answers on citations with gold had no gold in the evidence. No query: 0; failed checks: 0; searches with gold already present: 64.

Cost, verifier + checks: nominal $1.7782 standard / $0.8891 batch; per 50-citation draft $0.281 / $0.141; billed this run $0.4887. Checks alone: $0.2038 standard.
Latency: 2.41 sequential LLM calls per citation; extra retrieval 0.197 s mean (LLM latency not measured in batch mode; use --no-batch).

Paired bootstrap, loop_on - loop_off (95% CI over citations):

| subset | n | metric | on | off | on - off [95% CI] |
|---|---|---|---|---|---|
| overall | 316 | macro_f1 | 0.664 | 0.599 | +0.066 [+0.015, +0.124] * |
| overall | 316 | catch_rate | 0.475 | 0.475 | +0.000 [-0.077, +0.071] |
| overall | 316 | accuracy | 0.731 | 0.696 | +0.035 [+0.003, +0.070] * |
| first_round_missed_gold | 104 | macro_f1 | 0.440 | 0.400 | +0.040 [-0.006, +0.087] |
| first_round_missed_gold | 104 | catch_rate | 0.500 | 0.441 | +0.059 [-0.059, +0.177] |
| first_round_missed_gold | 104 | accuracy | 0.702 | 0.635 | +0.067 [+0.010, +0.125] * |
| triggered | 131 | macro_f1 | 0.618 | 0.507 | +0.111 [+0.027, +0.201] * |
| triggered | 131 | catch_rate | 0.550 | 0.550 | +0.000 [-0.121, +0.119] |
| triggered | 131 | accuracy | 0.603 | 0.519 | +0.084 [+0.008, +0.160] * |
