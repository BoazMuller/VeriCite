# e4-dev-sonnet

Source e3-dev-sonnet, n = 316; recalibration: 5-fold cross-fit on dev (e3-dev-sonnet). NLI: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.

| source | macro-F1 | ECE10 raw | ECE10 recal | Brier raw | acc_at_80 raw | acc_at_80 recal | distinct values |
|---|---|---|---|---|---|---|---|
| verbal_single | 0.616 | 0.083 | 0.052 | 0.186 | 0.772 | 0.755 | 22 |
| vote_n1 | 0.616 | 0.291 | 0.045 | 0.291 | 0.709 | 0.696 | 1 |
| vote_n3 | 0.616 | 0.285 | 0.005 | 0.285 | 0.716 | 0.703 | 2 |
| vote_n5 | 0.618 | 0.286 | 0.004 | 0.283 | 0.720 | 0.707 | 3 |
| vote_n10 | 0.614 | 0.284 | 0.010 | 0.285 | 0.721 | 0.710 | 5 |
| verbal_mean | 0.614 | 0.091 | 0.069 | 0.184 | 0.773 | 0.774 | 46 |
| nli | 0.253 | 0.455 | 0.017 | 0.454 | 0.344 | 0.344 | 54 |

Paired bootstrap, verbal_single minus vote_n10 (95% CI):

- raw delta_ece_10: -0.201 [-0.219, -0.167] (excludes 0)
- raw delta_acc_at_80: +0.050 [+0.022, +0.077] (excludes 0)
- recalibrated delta_ece_10: +0.042 [-0.005, +0.077]
- recalibrated delta_acc_at_80: +0.045 [+0.012, +0.079] (excludes 0)
