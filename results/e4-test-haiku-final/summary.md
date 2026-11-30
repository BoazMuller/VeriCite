# e4-test-haiku-final

Source e3-test-haiku-final, n = 606; recalibration: fitted on all of dev (e3-dev-haiku). NLI: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.

| source | macro-F1 | ECE10 raw | ECE10 recal | Brier raw | acc_at_80 raw | acc_at_80 recal | distinct values |
|---|---|---|---|---|---|---|---|
| verbal_single | 0.601 | 0.071 | 0.031 | 0.205 | 0.720 | 0.722 | 27 |
| vote_n1 | 0.601 | 0.335 | 0.027 | 0.335 | 0.664 | 0.663 | 2 |
| vote_n3 | 0.603 | 0.292 | 0.041 | 0.298 | 0.703 | 0.703 | 4 |
| vote_n5 | 0.615 | 0.275 | 0.032 | 0.283 | 0.724 | 0.724 | 4 |
| vote_n10 | 0.617 | 0.264 | 0.038 | 0.278 | 0.726 | 0.723 | 8 |
| verbal_mean | 0.617 | 0.069 | 0.041 | 0.202 | 0.736 | 0.722 | 51 |
| nli | 0.257 | 0.476 | 0.026 | 0.472 | 0.315 | 0.315 | 61 |

Paired bootstrap, verbal_single minus vote_n10 (95% CI):

- raw delta_ece_10: -0.193 [-0.213, -0.168] (excludes 0)
- raw delta_acc_at_80: -0.006 [-0.025, +0.016]
- recalibrated delta_ece_10: -0.007 [-0.028, +0.040]
- recalibrated delta_acc_at_80: -0.002 [-0.020, +0.016]
