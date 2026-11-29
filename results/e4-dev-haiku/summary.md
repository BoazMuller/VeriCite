# e4-dev-haiku

Source e3-dev-haiku, n = 316; recalibration: 5-fold cross-fit on dev (e3-dev-haiku). NLI: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.

| source | macro-F1 | ECE10 raw | ECE10 recal | Brier raw | acc_at_80 raw | acc_at_80 recal | distinct values |
|---|---|---|---|---|---|---|---|
| verbal_single | 0.602 | 0.049 | 0.047 | 0.194 | 0.738 | 0.727 | 23 |
| vote_n1 | 0.602 | 0.310 | 0.052 | 0.310 | 0.690 | 0.656 | 1 |
| vote_n3 | 0.616 | 0.251 | 0.002 | 0.261 | 0.745 | 0.739 | 3 |
| vote_n5 | 0.601 | 0.242 | 0.020 | 0.257 | 0.751 | 0.746 | 3 |
| vote_n10 | 0.599 | 0.237 | 0.079 | 0.251 | 0.753 | 0.748 | 6 |
| verbal_mean | 0.599 | 0.061 | 0.054 | 0.192 | 0.738 | 0.727 | 49 |
| nli | 0.253 | 0.455 | 0.017 | 0.454 | 0.344 | 0.344 | 54 |

Paired bootstrap, verbal_single minus vote_n10 (95% CI):

- raw delta_ece_10: -0.188 [-0.204, -0.122] (excludes 0)
- raw delta_acc_at_80: -0.015 [-0.041, +0.014]
- recalibrated delta_ece_10: -0.032 [-0.076, +0.029]
- recalibrated delta_acc_at_80: -0.021 [-0.052, +0.010]
