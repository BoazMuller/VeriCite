# e4-test-sonnet-final

Source e3-test-sonnet-final, n = 606; recalibration: fitted on all of dev (e3-dev-sonnet). NLI: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.

| source | macro-F1 | ECE10 raw | ECE10 recal | Brier raw | acc_at_80 raw | acc_at_80 recal | distinct values |
|---|---|---|---|---|---|---|---|
| verbal_single | 0.644 | 0.071 | 0.027 | 0.184 | 0.775 | 0.775 | 25 |
| vote_n1 | 0.644 | 0.285 | 0.006 | 0.285 | 0.715 | 0.715 | 1 |
| vote_n3 | 0.643 | 0.272 | 0.014 | 0.278 | 0.721 | 0.721 | 2 |
| vote_n5 | 0.645 | 0.271 | 0.006 | 0.277 | 0.723 | 0.723 | 3 |
| vote_n10 | 0.653 | 0.272 | 0.022 | 0.275 | 0.729 | 0.729 | 6 |
| verbal_mean | 0.653 | 0.064 | 0.044 | 0.181 | 0.786 | 0.784 | 49 |
| nli | 0.257 | 0.476 | 0.026 | 0.472 | 0.315 | 0.315 | 61 |

Paired bootstrap, verbal_single minus vote_n10 (95% CI):

- raw delta_ece_10: -0.201 [-0.217, -0.180] (excludes 0)
- raw delta_acc_at_80: +0.046 [+0.026, +0.067] (excludes 0)
- recalibrated delta_ece_10: +0.005 [-0.019, +0.038]
- recalibrated delta_acc_at_80: +0.046 [+0.025, +0.067] (excludes 0)
