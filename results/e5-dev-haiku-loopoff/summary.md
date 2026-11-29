# e5-dev-haiku-loopoff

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

Cost: $0.0000 actually billed in this run; nominal $1.4622 standard / $0.7311 batch; per 50-citation draft $0.231 standard / $0.116 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2797 | 2750 | 3249 |
| output | 366 | 344 | 771 |
| thinking | 204 | 184 | 598 |

Samples: 3160/3160 valid, 3160 from cache. Attempts this run: 0 billed; validation-retry rate nan, truncation rate nan, refusal rate nan, API retries 0; invalid evidence-id rate 0.000.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 160 | 28 | 3 |
| NOT_ACCURATE | 41 | 48 | 12 |
| IRRELEVANT | 2 | 10 | 12 |

## E5 (loop_off)

Trigger rate 0.000 (first check insufficient for 0 of 0), mean extra rounds 0.00, 0.00 checks per citation; stop reasons {'loop_off': 316}.

| retrieval (citations with gold) | estimate [95% CI] |
|---|---|
| Recall@5, first round | 0.592 [0.53, 0.65] |
| recall of the final evidence set | 0.592 [0.53, 0.65] |
| recall@10, citing sentence, no agent | 0.706 [0.65, 0.76] |

Final minus first: +0.000 [+0.000, +0.000]; the first round missed the gold for 104 of 255, re-search found it for 0. Final evidence size: mean 5.0 passages.

| subset | n | macro-F1 | catch rate | accuracy |
|---|---|---|---|---|
| first_round_missed_gold | 104 | 0.400 [0.33, 0.46] | 0.441 [0.27, 0.60] | 0.635 |
| first_round_hit_gold | 151 | 0.486 [0.42, 0.54] | 0.533 [0.35, 0.70] | 0.828 |
| triggered | 0 | | | |

Agent failures (§7): A1 bad query on 0 citations (0 of 0 extra rounds added nothing new; 0 of 0 rounds with gold still missing found none, 0 of them retrieved gold that the cap dropped). A2 premature stop: 0 of 0 'sufficient' answers on citations with gold had no gold in the evidence. No query: 0; failed checks: 0; searches with gold already present: 0.

Cost, verifier + checks: nominal $1.4622 standard / $0.7311 batch; per 50-citation draft $0.231 / $0.116; billed this run $0.0000. Checks alone: $0.0000 standard.
Latency: 1.00 sequential LLM calls per citation; extra retrieval 0.000 s mean (LLM latency not measured in batch mode; use --no-batch).
