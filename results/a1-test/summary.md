# a1-test

Analysis A1 on test (plan §6.2, M10): catch rate per gold fine-grained error type, re-analysed from the saved predictions (no API calls). Haiku and Sonnet at medium effort, 10 samples, label = majority vote. 95% percentile-bootstrap CIs (1000 resamples) over the citations of each type.

n = 606 citations. Small types have wide intervals, and a bootstrap CI of a 0/n or n/n rate collapses to a point. Read the rows as a description, not as differences between types.

The abstract-only arm has fewer citations (no abstract for some articles), so its n per type is given where it differs.

## Catch rate per error type

Error-type rows: share predicted NOT_ACCURATE. Other rows: share predicted as their coarse class (INDIRECT includes INDIRECT_NOT_REVIEW).

| gold type | n | prev. | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|---|---|
| CONTRADICT | 12 | 0.020 | 0.75 [0.50, 1.00] | 0.50 [0.25, 0.75] | 0.67 [0.33, 1.00] (n=6) | 0.83 [0.58, 1.00] | 1.00 [1.00, 1.00] |
| NOT_SUBSTANTIATE | 29 | 0.048 | 0.66 [0.48, 0.83] | 0.62 [0.45, 0.79] | 0.44 [0.19, 0.69] (n=16) | 0.48 [0.30, 0.67] (n=27) | 0.66 [0.48, 0.83] |
| OVERSIMPLIFY | 47 | 0.078 | 0.38 [0.26, 0.53] | 0.30 [0.17, 0.43] | 0.36 [0.18, 0.59] (n=22) | 0.35 [0.22, 0.48] (n=46) | 0.36 [0.23, 0.49] |
| MISQUOTE | 9 | 0.015 | 0.78 [0.44, 1.00] | 0.56 [0.22, 0.89] | 0.67 [0.00, 1.00] (n=3) | 0.67 [0.33, 1.00] | 0.44 [0.11, 0.78] |
| ETIQUETTE | 73 | 0.120 | 0.51 [0.38, 0.62] | 0.51 [0.40, 0.62] | 0.46 [0.30, 0.62] (n=37) | 0.54 [0.42, 0.65] (n=69) | 0.71 [0.60, 0.81] |
| **all errors** | 170 | 0.281 | **0.53 [0.45, 0.60]** | **0.47 [0.39, 0.55]** | **0.45 [0.35, 0.56]** | **0.50 [0.42, 0.58]** | **0.61 [0.54, 0.68]** |
| **errors without ETIQUETTE** | 97 | 0.160 | **0.55 [0.45, 0.64]** | **0.44 [0.34, 0.54]** | **0.45 [0.30, 0.60]** | **0.48 [0.37, 0.57]** | **0.54 [0.44, 0.64]** |
| ACCURATE (kept ACCURATE) | 370 | 0.611 | 0.74 [0.70, 0.78] | 0.74 [0.69, 0.78] | 0.71 [0.64, 0.77] (n=180) | 0.67 [0.62, 0.72] (n=349) | 0.79 [0.74, 0.83] |
| INDIRECT (kept ACCURATE) | 16 | 0.026 | 0.62 [0.38, 0.81] | 0.94 [0.81, 1.00] | 0.82 [0.55, 1.00] (n=11) | 0.33 [0.13, 0.53] (n=15) | 0.88 [0.69, 1.00] |
| IRRELEVANT (predicted IRRELEVANT) | 50 | 0.083 | 0.70 [0.56, 0.82] | 0.72 [0.60, 0.84] | 0.76 [0.60, 0.92] (n=25) | 0.73 [0.60, 0.85] (n=48) | 0.52 [0.38, 0.66] |

## Flag rate per type (predicted NOT_ACCURATE or IRRELEVANT)

What a user would see flagged. For the error types this is the catch rate plus the errors judged IRRELEVANT; for ACCURATE and INDIRECT it is the false-alarm rate.

| gold type | n | prev. | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|---|---|
| CONTRADICT | 12 | 0.020 | 0.83 [0.58, 1.00] | 0.58 [0.33, 0.83] | 0.83 [0.50, 1.00] (n=6) | 0.92 [0.75, 1.00] | 1.00 [1.00, 1.00] |
| NOT_SUBSTANTIATE | 29 | 0.048 | 0.90 [0.79, 1.00] | 0.79 [0.66, 0.93] | 0.81 [0.62, 1.00] (n=16) | 0.81 [0.67, 0.93] (n=27) | 0.76 [0.59, 0.90] |
| OVERSIMPLIFY | 47 | 0.078 | 0.51 [0.36, 0.66] | 0.30 [0.17, 0.43] | 0.50 [0.27, 0.73] (n=22) | 0.46 [0.30, 0.61] (n=46) | 0.36 [0.23, 0.49] |
| MISQUOTE | 9 | 0.015 | 0.78 [0.44, 1.00] | 0.78 [0.56, 1.00] | 0.67 [0.00, 1.00] (n=3) | 0.67 [0.33, 1.00] | 0.44 [0.11, 0.78] |
| ETIQUETTE | 73 | 0.120 | 0.62 [0.51, 0.73] | 0.62 [0.51, 0.73] | 0.73 [0.59, 0.86] (n=37) | 0.74 [0.64, 0.84] (n=69) | 0.73 [0.62, 0.82] |
| **all errors** | 170 | 0.281 | **0.66 [0.58, 0.72]** | **0.56 [0.49, 0.64]** | **0.69 [0.60, 0.79]** | **0.68 [0.60, 0.75]** | **0.64 [0.56, 0.71]** |
| ACCURATE (false alarm) | 370 | 0.611 | 0.26 [0.22, 0.30] | 0.26 [0.22, 0.31] | 0.29 [0.23, 0.36] (n=180) | 0.33 [0.28, 0.38] (n=349) | 0.21 [0.17, 0.26] |
| INDIRECT (false alarm) | 16 | 0.026 | 0.38 [0.19, 0.62] | 0.06 [0.00, 0.19] | 0.18 [0.00, 0.45] (n=11) | 0.67 [0.47, 0.87] (n=15) | 0.12 [0.00, 0.31] |
| IRRELEVANT (flagged) | 50 | 0.083 | 0.96 [0.90, 1.00] | 0.96 [0.90, 1.00] | 0.96 [0.88, 1.00] (n=25) | 0.96 [0.90, 1.00] (n=48) | 0.94 [0.86, 1.00] |

## Verifier error_type vs gold fine label

error_type = the majority among the samples that voted for the winning label; `none` when the verdict is ACCURATE.

**Haiku oracle** (`e2-test-haiku-oracle-final`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 2 | 7 | 3 | 0 | 0 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 3 | 1 | 22 | 3 | 0 | 0 | 0 | 0 |
| OVERSIMPLIFY | 23 | 0 | 15 | 2 | 6 | 0 | 1 | 0 |
| MISQUOTE | 2 | 0 | 4 | 0 | 0 | 3 | 0 | 0 |
| ETIQUETTE | 28 | 1 | 37 | 5 | 1 | 0 | 0 | 1 |
| ACCURATE | 274 | 5 | 60 | 13 | 9 | 4 | 2 | 3 |
| INDIRECT | 10 | 0 | 2 | 3 | 0 | 1 | 0 | 0 |
| IRRELEVANT | 2 | 0 | 48 | 0 | 0 | 0 | 0 | 0 |

**Haiku retrieved** (`e2-test-haiku-retrieved-final`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 5 | 4 | 2 | 1 | 0 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 6 | 3 | 15 | 2 | 1 | 1 | 0 | 1 |
| OVERSIMPLIFY | 33 | 2 | 6 | 3 | 2 | 1 | 0 | 0 |
| MISQUOTE | 2 | 0 | 4 | 0 | 0 | 2 | 0 | 1 |
| ETIQUETTE | 28 | 1 | 37 | 5 | 1 | 0 | 0 | 1 |
| ACCURATE | 273 | 4 | 50 | 23 | 8 | 6 | 3 | 3 |
| INDIRECT | 15 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| IRRELEVANT | 2 | 0 | 48 | 0 | 0 | 0 | 0 | 0 |

**Haiku full paper** (`e2-test-haiku-fullpaper-final`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 1 | 3 | 1 | 1 | 0 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 3 | 1 | 9 | 2 | 0 | 1 | 0 | 0 |
| OVERSIMPLIFY | 11 | 1 | 4 | 2 | 0 | 2 | 2 | 0 |
| MISQUOTE | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| ETIQUETTE | 10 | 2 | 22 | 2 | 0 | 1 | 0 | 0 |
| ACCURATE | 128 | 5 | 27 | 11 | 5 | 1 | 2 | 1 |
| INDIRECT | 9 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| IRRELEVANT | 1 | 0 | 24 | 0 | 0 | 0 | 0 | 0 |

**Haiku abstract** (`e2-test-haiku-abstract-final`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | other |
|---|---|---|---|---|---|---|---|
| CONTRADICT | 1 | 5 | 4 | 1 | 0 | 0 | 1 |
| NOT_SUBSTANTIATE | 5 | 0 | 17 | 3 | 1 | 1 | 0 |
| OVERSIMPLIFY | 25 | 1 | 13 | 4 | 1 | 1 | 1 |
| MISQUOTE | 3 | 0 | 6 | 0 | 0 | 0 | 0 |
| ETIQUETTE | 18 | 1 | 41 | 7 | 2 | 0 | 0 |
| ACCURATE | 235 | 3 | 85 | 11 | 6 | 6 | 3 |
| INDIRECT | 5 | 0 | 9 | 1 | 0 | 0 | 0 |
| IRRELEVANT | 2 | 1 | 43 | 1 | 1 | 0 | 0 |

**Sonnet retrieved** (`e3-test-sonnet-final`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 0 | 7 | 2 | 2 | 1 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 7 | 3 | 12 | 1 | 5 | 1 | 0 | 0 |
| OVERSIMPLIFY | 30 | 1 | 5 | 5 | 5 | 0 | 0 | 1 |
| MISQUOTE | 5 | 0 | 0 | 2 | 0 | 1 | 0 | 1 |
| ETIQUETTE | 20 | 1 | 27 | 17 | 5 | 0 | 1 | 2 |
| ACCURATE | 291 | 2 | 28 | 28 | 8 | 5 | 5 | 3 |
| INDIRECT | 14 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| IRRELEVANT | 3 | 0 | 42 | 1 | 3 | 0 | 1 | 0 |

## Does the error_type name the gold type? (caught errors only)

Expected: CONTRADICT → contradiction; NOT_SUBSTANTIATE → not_addressed; OVERSIMPLIFY → overstatement or wrong_population; MISQUOTE → numeric; ETIQUETTE → misattribution.

| gold type | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|
| CONTRADICT | 7/9 | 4/6 | 3/4 | 5/10 | 7/12 |
| NOT_SUBSTANTIATE | 15/19 | 10/18 | 3/7 | 8/13 | 9/19 |
| OVERSIMPLIFY | 8/18 | 5/14 | 2/8 | 5/16 | 10/17 |
| MISQUOTE | 3/7 | 2/5 | 0/2 | 0/6 | 1/4 |
| ETIQUETTE | 0/37 | 0/37 | 0/17 | 0/37 | 1/52 |
