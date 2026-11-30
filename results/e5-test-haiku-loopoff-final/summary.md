# e5-test-haiku-loopoff-final

claude-haiku-5-5, medium effort, evidence = retrieved, split = test; n = 606 citations (0 excluded), 10 samples each. 95% bootstrap CIs over citations (cluster-by-article CIs in metrics.json).

| metric | estimate [95% CI] |
|---|---|
| macro-F1 | 0.617 [0.57, 0.67] |
| catch rate (NOT_ACCURATE recall) | 0.471 [0.39, 0.54] |
| macro-F1 without ETIQUETTE | 0.610 [0.56, 0.66] |
| catch rate without ETIQUETTE | 0.443 [0.35, 0.55] |
| accuracy | 0.667 |
| ECE (10 bins), vote share | 0.264 |
| ECE (10 bins), verbal | 0.069 |
| accuracy at 80% coverage (vote share) | 0.726 |

Cost: $0.0043 actually billed in this run; nominal $2.8369 standard / $1.4185 batch; per 50-citation draft $0.234 standard / $0.117 batch.

| tokens per call | mean | median | p95 |
|---|---|---|---|
| input | 2792 | 2736 | 3253 |
| output | 378 | 368 | 764 |
| thinking | 213 | 206 | 590 |

Samples: 6050/6060 valid, 6050 from cache. Attempts this run: 30 billed; validation-retry rate 1.000, truncation rate 0.000, refusal rate 1.000, API retries 0; invalid evidence-id rate 0.000.

Confusion matrix (rows gold, columns predicted):

| | ACCURATE | NOT_ACCURATE | IRRELEVANT |
|---|---|---|---|
| ACCURATE | 288 | 84 | 14 |
| NOT_ACCURATE | 74 | 80 | 16 |
| IRRELEVANT | 1 | 12 | 36 |

## E5 (loop_off)

Trigger rate 0.000 (first check insufficient for 0 of 0), mean extra rounds 0.00, 0.00 checks per citation; stop reasons {'loop_off': 606}.

| retrieval (citations with gold) | estimate [95% CI] |
|---|---|
| Recall@5, first round | 0.491 [0.45, 0.53] |
| recall of the final evidence set | 0.491 [0.45, 0.53] |
| recall@10, citing sentence, no agent | 0.667 [0.63, 0.70] |

Final minus first: +0.000 [+0.000, +0.000]; the first round missed the gold for 248 of 487, re-search found it for 0. Final evidence size: mean 5.0 passages.

| subset | n | macro-F1 | catch rate | accuracy |
|---|---|---|---|---|
| first_round_missed_gold | 248 | 0.404 [0.34, 0.48] | 0.429 [0.31, 0.55] | 0.605 |
| first_round_hit_gold | 239 | 0.415 [0.37, 0.46] | 0.459 [0.31, 0.62] | 0.766 |
| triggered | 0 | | | |

Agent failures (§7): A1 bad query on 0 citations (0 of 0 extra rounds added nothing new; 0 of 0 rounds with gold still missing found none, 0 of them retrieved gold that the cap dropped). A2 premature stop: 0 of 0 'sufficient' answers on citations with gold had no gold in the evidence. No query: 0; failed checks: 0; searches with gold already present: 0.

Cost, verifier + checks: nominal $2.8369 standard / $1.4185 batch; per 50-citation draft $0.234 / $0.117; billed this run $0.0043. Checks alone: $0.0000 standard.
Latency: 1.00 sequential LLM calls per citation; extra retrieval 0.000 s mean (LLM latency not measured in batch mode; use --no-batch).
