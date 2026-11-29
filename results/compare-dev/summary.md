# compare-dev

Paired bootstrap of A - B on the citations both runs share (1000 resamples; CI over citations, cluster-by-article CI in brackets after it). Dev only: differences whose CI includes 0 are not distinguishable from noise at n = 316.

| comparison | n | metric | A | B | A - B [95% CI] | cluster CI |
|---|---|---|---|---|---|---|
| retrieval loss (oracle - retrieved) | 316 | macro_f1 | 0.619 | 0.599 | +0.021 [-0.016, +0.056] | [-0.031, +0.070] |
| retrieval loss (oracle - retrieved) | 316 | catch_rate | 0.554 | 0.475 | +0.079 [+0.010, +0.144] * | [+0.000, +0.171] |
| retrieval loss (oracle - retrieved) | 316 | accuracy | 0.706 | 0.696 | +0.009 [-0.028, +0.051] | [-0.032, +0.045] |
| full paper - retrieved | 316 | macro_f1 | 0.593 | 0.599 | -0.005 [-0.077, +0.073] | [-0.072, +0.083] |
| full paper - retrieved | 316 | catch_rate | 0.436 | 0.475 | -0.040 [-0.164, +0.094] | [-0.158, +0.149] |
| full paper - retrieved | 316 | accuracy | 0.677 | 0.696 | -0.019 [-0.073, +0.035] | [-0.089, +0.042] |
| paywall cost (retrieved - abstract) | 293 | macro_f1 | 0.605 | 0.532 | +0.073 [+0.006, +0.140] * | [+0.013, +0.126] |
| paywall cost (retrieved - abstract) | 293 | catch_rate | 0.483 | 0.528 | -0.045 [-0.145, +0.052] | [-0.176, +0.055] |
| paywall cost (retrieved - abstract) | 293 | accuracy | 0.710 | 0.584 | +0.126 [+0.072, +0.184] * | [+0.059, +0.194] |
| Sonnet - Haiku (retrieved) | 316 | macro_f1 | 0.614 | 0.599 | +0.015 [-0.060, +0.094] | [-0.076, +0.103] |
| Sonnet - Haiku (retrieved) | 316 | catch_rate | 0.574 | 0.475 | +0.099 [-0.011, +0.217] | [-0.045, +0.290] |
| Sonnet - Haiku (retrieved) | 316 | accuracy | 0.706 | 0.696 | +0.009 [-0.041, +0.063] | [-0.064, +0.081] |

\* CI over citations excludes 0.

## Cost (nominal = the stored samples' token usage priced at standard / batch rates)

| run | n | input tok/call | output tok/call | thinking tok/call (mean / median) | billed this run | nominal standard | nominal batch | per 50-citation draft standard / batch |
|---|---|---|---|---|---|---|---|---|
| e2-dev-haiku-oracle | 316 | 2,352 | 313 | 155 / 0 | $0.60 | $1.24 | $0.62 | $0.196 / $0.098 |
| e2-dev-haiku-retrieved | 316 | 2,797 | 366 | 204 / 184 | $0.49 | $1.46 | $0.73 | $0.231 / $0.116 |
| e2-dev-haiku-fullpaper | 316 | 16,860 | 224 | 52 / 0 | $0.50 | $1.00 | $0.50 | $0.158 / $0.079 |
| e2-dev-haiku-abstract | 293 | 2,509 | 326 | 164 / 0 | $0.61 | $1.21 | $0.61 | $0.207 / $0.104 |
| e3-dev-sonnet | 316 | 2,797 | 144 | 0 / 0 | $9.35 | $22.24 | $11.12 | $3.519 / $1.759 |

## Confidence sources, e4-dev-haiku (95% bootstrap CIs over citations)

| source | ECE10 raw | ECE10 recal | Brier raw | acc@80 raw | acc@80 recal |
|---|---|---|---|---|---|
| verbal_single | 0.049 [0.03, 0.11] | 0.047 [0.03, 0.10] | 0.194 [0.17, 0.22] | 0.738 [0.68, 0.79] | 0.727 [0.67, 0.78] |
| vote_n1 | 0.310 [0.26, 0.36] | 0.052 [0.02, 0.11] | 0.310 [0.26, 0.36] | 0.690 [0.64, 0.74] | 0.656 [0.60, 0.71] |
| vote_n3 | 0.251 [0.20, 0.30] | 0.002 [0.00, 0.06] | 0.261 [0.22, 0.31] | 0.745 [0.69, 0.80] | 0.739 [0.68, 0.79] |
| vote_n5 | 0.242 [0.19, 0.29] | 0.020 [0.01, 0.08] | 0.257 [0.22, 0.30] | 0.751 [0.69, 0.80] | 0.746 [0.69, 0.80] |
| vote_n10 | 0.237 [0.19, 0.29] | 0.079 [0.04, 0.13] | 0.251 [0.21, 0.30] | 0.753 [0.70, 0.80] | 0.748 [0.69, 0.80] |
| verbal_mean | 0.061 [0.03, 0.11] | 0.054 [0.03, 0.11] | 0.192 [0.17, 0.22] | 0.738 [0.68, 0.79] | 0.727 [0.67, 0.78] |
| nli | 0.455 [0.40, 0.51] | 0.017 [0.00, 0.07] | 0.454 [0.42, 0.49] | 0.344 [0.28, 0.40] | 0.344 [0.28, 0.40] |

## Confidence sources, e4-dev-sonnet (95% bootstrap CIs over citations)

| source | ECE10 raw | ECE10 recal | Brier raw | acc@80 raw | acc@80 recal |
|---|---|---|---|---|---|
| verbal_single | 0.083 [0.05, 0.13] | 0.052 [0.04, 0.10] | 0.186 [0.16, 0.21] | 0.772 [0.72, 0.82] | 0.755 [0.70, 0.81] |
| vote_n1 | 0.291 [0.24, 0.34] | 0.045 [0.01, 0.09] | 0.291 [0.24, 0.34] | 0.709 [0.66, 0.76] | 0.696 [0.64, 0.75] |
| vote_n3 | 0.285 [0.24, 0.33] | 0.005 [0.01, 0.06] | 0.285 [0.24, 0.33] | 0.716 [0.67, 0.76] | 0.703 [0.65, 0.76] |
| vote_n5 | 0.286 [0.24, 0.33] | 0.004 [0.01, 0.06] | 0.283 [0.24, 0.33] | 0.720 [0.67, 0.77] | 0.707 [0.65, 0.76] |
| vote_n10 | 0.284 [0.24, 0.33] | 0.010 [0.01, 0.07] | 0.285 [0.24, 0.33] | 0.721 [0.67, 0.77] | 0.710 [0.65, 0.76] |
| verbal_mean | 0.091 [0.05, 0.14] | 0.069 [0.05, 0.13] | 0.184 [0.16, 0.21] | 0.773 [0.73, 0.83] | 0.774 [0.72, 0.82] |
| nli | 0.455 [0.40, 0.51] | 0.017 [0.00, 0.07] | 0.454 [0.42, 0.49] | 0.344 [0.28, 0.40] | 0.344 [0.28, 0.40] |
