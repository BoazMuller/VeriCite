# compare-test

Paired bootstrap of A - B on the citations both runs share (1000 resamples; CI over citations, cluster-by-article CI in brackets after it). Differences whose CI includes 0 are not distinguishable from noise at this sample size.

| comparison | n | metric | A | B | A - B [95% CI] | cluster CI |
|---|---|---|---|---|---|---|
| retrieval loss (oracle - retrieved) | 606 | macro_f1 | 0.625 | 0.617 | +0.007 [-0.028, +0.041] | [-0.025, +0.041] |
| retrieval loss (oracle - retrieved) | 606 | catch_rate | 0.529 | 0.471 | +0.059 [+0.000, +0.122] | [+0.000, +0.129] |
| retrieval loss (oracle - retrieved) | 606 | accuracy | 0.675 | 0.667 | +0.008 [-0.025, +0.045] | [-0.030, +0.046] |
| full paper - retrieved | 300 | macro_f1 | 0.567 | 0.653 | -0.086 [-0.156, -0.024] * | [-0.137, -0.032] |
| full paper - retrieved | 300 | catch_rate | 0.452 | 0.512 | -0.060 [-0.195, +0.069] | [-0.228, +0.113] |
| full paper - retrieved | 300 | accuracy | 0.647 | 0.673 | -0.027 [-0.083, +0.027] | [-0.077, +0.026] |
| paywall cost (retrieved - abstract) | 575 | macro_f1 | 0.617 | 0.565 | +0.052 [-0.000, +0.101] | [+0.005, +0.104] |
| paywall cost (retrieved - abstract) | 575 | catch_rate | 0.466 | 0.503 | -0.037 [-0.130, +0.058] | [-0.134, +0.070] |
| paywall cost (retrieved - abstract) | 575 | accuracy | 0.666 | 0.621 | +0.045 [-0.002, +0.089] | [-0.007, +0.103] |
| Sonnet - Haiku (retrieved) | 606 | macro_f1 | 0.653 | 0.617 | +0.035 [-0.017, +0.083] | [-0.016, +0.085] |
| Sonnet - Haiku (retrieved) | 606 | catch_rate | 0.612 | 0.471 | +0.141 [+0.056, +0.228] * | [+0.058, +0.216] |
| Sonnet - Haiku (retrieved) | 606 | accuracy | 0.718 | 0.667 | +0.051 [+0.015, +0.087] * | [+0.017, +0.085] |
| re-search gain (loop on - loop off) | 606 | macro_f1 | 0.647 | 0.617 | +0.029 [-0.008, +0.063] | [-0.009, +0.073] |
| re-search gain (loop on - loop off) | 606 | catch_rate | 0.482 | 0.471 | +0.012 [-0.040, +0.067] | [-0.044, +0.061] |
| re-search gain (loop on - loop off) | 606 | accuracy | 0.700 | 0.667 | +0.033 [+0.008, +0.059] * | [+0.003, +0.066] |

\* CI over citations excludes 0.

## Cost (nominal = the stored samples' token usage priced at standard / batch rates)

| run | n | input tok/call | output tok/call | thinking tok/call (mean / median) | billed this run | nominal standard | nominal batch | per 50-citation draft standard / batch |
|---|---|---|---|---|---|---|---|---|
| e2-test-haiku-oracle-final | 606 | 2,381 | 336 | 175 / 0 | $1.23 | $2.46 | $1.23 | $0.203 / $0.101 |
| e2-test-haiku-retrieved-final | 606 | 2,792 | 378 | 213 / 206 | $1.14 | $2.84 | $1.42 | $0.234 / $0.117 |
| e2-test-haiku-fullpaper-final | 300 | 19,100 | 219 | 44 / 0 | $0.52 | $1.04 | $0.52 | $0.173 / $0.087 |
| e2-test-haiku-abstract-final | 575 | 2,450 | 336 | 171 / 0 | $1.19 | $2.37 | $1.19 | $0.206 / $0.103 |
| e3-test-sonnet-final | 606 | 2,792 | 148 | 0 / 0 | $21.39 | $42.79 | $21.39 | $3.530 / $1.765 |
| e5-test-haiku-loopon-final | 606 | 3,191 | 381 | 216 / 209 | $0.96 | $3.09 | $1.54 | $0.255 / $0.127 |

## Confidence sources, e4-test-haiku-final (95% bootstrap CIs over citations)

| source | ECE10 raw | ECE10 recal | Brier raw | acc@80 raw | acc@80 recal |
|---|---|---|---|---|---|
| verbal_single | 0.071 [0.04, 0.11] | 0.031 [0.02, 0.08] | 0.205 [0.19, 0.22] | 0.720 [0.68, 0.76] | 0.722 [0.68, 0.76] |
| vote_n1 | 0.335 [0.30, 0.37] | 0.027 [0.00, 0.07] | 0.335 [0.30, 0.37] | 0.664 [0.62, 0.70] | 0.663 [0.62, 0.70] |
| vote_n3 | 0.292 [0.26, 0.33] | 0.041 [0.01, 0.08] | 0.298 [0.26, 0.33] | 0.703 [0.66, 0.74] | 0.703 [0.66, 0.74] |
| vote_n5 | 0.275 [0.24, 0.31] | 0.032 [0.01, 0.07] | 0.283 [0.25, 0.32] | 0.724 [0.68, 0.76] | 0.724 [0.68, 0.76] |
| vote_n10 | 0.264 [0.23, 0.30] | 0.038 [0.01, 0.08] | 0.278 [0.25, 0.31] | 0.726 [0.68, 0.77] | 0.723 [0.68, 0.76] |
| verbal_mean | 0.069 [0.05, 0.11] | 0.041 [0.03, 0.08] | 0.202 [0.19, 0.22] | 0.736 [0.69, 0.78] | 0.722 [0.68, 0.76] |
| nli | 0.476 [0.44, 0.52] | 0.026 [0.00, 0.07] | 0.472 [0.45, 0.50] | 0.315 [0.27, 0.36] | 0.315 [0.27, 0.36] |

## Confidence sources, e4-test-sonnet-final (95% bootstrap CIs over citations)

| source | ECE10 raw | ECE10 recal | Brier raw | acc@80 raw | acc@80 recal |
|---|---|---|---|---|---|
| verbal_single | 0.071 [0.05, 0.11] | 0.027 [0.02, 0.07] | 0.184 [0.17, 0.20] | 0.775 [0.74, 0.81] | 0.775 [0.74, 0.81] |
| vote_n1 | 0.285 [0.25, 0.32] | 0.006 [0.00, 0.04] | 0.285 [0.25, 0.32] | 0.715 [0.68, 0.75] | 0.715 [0.68, 0.75] |
| vote_n3 | 0.272 [0.24, 0.31] | 0.014 [0.01, 0.05] | 0.278 [0.24, 0.31] | 0.721 [0.68, 0.76] | 0.721 [0.68, 0.76] |
| vote_n5 | 0.271 [0.24, 0.31] | 0.006 [0.00, 0.04] | 0.277 [0.25, 0.31] | 0.723 [0.68, 0.76] | 0.723 [0.68, 0.76] |
| vote_n10 | 0.272 [0.24, 0.31] | 0.022 [0.01, 0.06] | 0.275 [0.24, 0.31] | 0.729 [0.69, 0.76] | 0.729 [0.69, 0.76] |
| verbal_mean | 0.064 [0.04, 0.10] | 0.044 [0.04, 0.09] | 0.181 [0.16, 0.20] | 0.786 [0.74, 0.82] | 0.784 [0.75, 0.82] |
| nli | 0.476 [0.44, 0.52] | 0.026 [0.00, 0.07] | 0.472 [0.45, 0.50] | 0.315 [0.27, 0.36] | 0.315 [0.27, 0.36] |
