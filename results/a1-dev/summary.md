# a1-dev

Analysis A1 on dev (plan §6.2, M10): catch rate per gold fine-grained error type, re-analysed from the saved predictions (no API calls). Haiku and Sonnet at medium effort, 10 samples, label = majority vote. 95% percentile-bootstrap CIs (1000 resamples) over the citations of each type.

**Dev only** (n = 316; 101 NOT_ACCURATE): the small types (OVERSIMPLIFY n = 8, MISQUOTE n = 6, INDIRECT n = 6) have very wide intervals, and a bootstrap CI of a 0/n or n/n rate collapses to a point. Read the rows as a description, not as differences between types. Test runs come later.

Identical predictions, shown once: E3 Haiku = Haiku retrieved (`e3-dev-haiku` = `e2-dev-haiku-retrieved`).

The abstract-only arm has fewer citations (no abstract for some articles), so its n per type is given where it differs.

## Catch rate per error type

Error-type rows: share predicted NOT_ACCURATE. Other rows: share predicted as their coarse class (INDIRECT includes INDIRECT_NOT_REVIEW).

| gold type | n | prev. | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|---|---|
| CONTRADICT | 22 | 0.070 | 0.68 [0.50, 0.86] | 0.45 [0.23, 0.68] | 0.64 [0.41, 0.82] | 0.59 [0.36, 0.77] | 0.50 [0.27, 0.73] |
| NOT_SUBSTANTIATE | 25 | 0.079 | 0.60 [0.40, 0.76] | 0.56 [0.36, 0.76] | 0.32 [0.16, 0.52] | 0.62 [0.43, 0.81] (n=21) | 0.52 [0.32, 0.72] |
| OVERSIMPLIFY | 8 | 0.025 | 0.25 [0.00, 0.62] | 0.25 [0.00, 0.62] | 0.38 [0.12, 0.75] | 0.25 [0.00, 0.62] | 0.62 [0.25, 1.00] |
| MISQUOTE | 6 | 0.019 | 0.83 [0.50, 1.00] | 0.67 [0.33, 1.00] | 0.67 [0.33, 1.00] | 0.67 [0.33, 1.00] | 0.83 [0.50, 1.00] |
| ETIQUETTE | 40 | 0.127 | 0.47 [0.33, 0.62] | 0.45 [0.30, 0.60] | 0.38 [0.23, 0.53] | 0.47 [0.31, 0.66] (n=32) | 0.60 [0.45, 0.75] |
| **all errors** | 101 | 0.320 | **0.55 [0.46, 0.65]** | **0.48 [0.38, 0.57]** | **0.44 [0.35, 0.53]** | **0.53 [0.40, 0.63]** | **0.57 [0.49, 0.66]** |
| **errors without ETIQUETTE** | 61 | 0.193 | **0.61 [0.49, 0.72]** | **0.49 [0.36, 0.61]** | **0.48 [0.34, 0.59]** | **0.56 [0.42, 0.68]** | **0.56 [0.43, 0.69]** |
| ACCURATE (kept ACCURATE) | 185 | 0.585 | 0.82 [0.76, 0.87] | 0.83 [0.77, 0.89] | 0.80 [0.75, 0.86] | 0.61 [0.54, 0.68] (n=179) | 0.82 [0.76, 0.88] |
| INDIRECT (kept ACCURATE) | 6 | 0.019 | 0.67 [0.33, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.33, 1.00] | 0.17 [0.00, 0.50] | 0.83 [0.50, 1.00] |
| IRRELEVANT (predicted IRRELEVANT) | 24 | 0.076 | 0.50 [0.29, 0.71] | 0.50 [0.29, 0.71] | 0.75 [0.58, 0.92] | 0.68 [0.47, 0.89] (n=19) | 0.38 [0.17, 0.58] |

## Flag rate per type (predicted NOT_ACCURATE or IRRELEVANT)

What a user would see flagged. For the error types this is the catch rate plus the errors judged IRRELEVANT; for ACCURATE and INDIRECT it is the false-alarm rate.

| gold type | n | prev. | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|---|---|
| CONTRADICT | 22 | 0.070 | 0.73 [0.55, 0.91] | 0.45 [0.23, 0.68] | 0.73 [0.55, 0.91] | 0.64 [0.41, 0.82] | 0.50 [0.27, 0.73] |
| NOT_SUBSTANTIATE | 25 | 0.079 | 0.72 [0.56, 0.88] | 0.64 [0.44, 0.84] | 0.56 [0.36, 0.76] | 0.67 [0.48, 0.86] (n=21) | 0.56 [0.36, 0.76] |
| OVERSIMPLIFY | 8 | 0.025 | 0.25 [0.00, 0.62] | 0.25 [0.00, 0.62] | 0.38 [0.12, 0.75] | 0.50 [0.25, 0.88] | 0.62 [0.25, 1.00] |
| MISQUOTE | 6 | 0.019 | 0.83 [0.50, 1.00] | 0.83 [0.50, 1.00] | 0.83 [0.50, 1.00] | 0.83 [0.50, 1.00] | 0.83 [0.50, 1.00] |
| ETIQUETTE | 40 | 0.127 | 0.68 [0.53, 0.82] | 0.68 [0.53, 0.82] | 0.70 [0.55, 0.82] | 0.66 [0.50, 0.81] (n=32) | 0.65 [0.50, 0.80] |
| **all errors** | 101 | 0.320 | **0.67 [0.58, 0.76]** | **0.59 [0.50, 0.69]** | **0.65 [0.56, 0.75]** | **0.65 [0.54, 0.74]** | **0.60 [0.51, 0.69]** |
| ACCURATE (false alarm) | 185 | 0.585 | 0.18 [0.13, 0.24] | 0.17 [0.11, 0.23] | 0.20 [0.14, 0.25] | 0.39 [0.32, 0.46] (n=179) | 0.18 [0.12, 0.24] |
| INDIRECT (false alarm) | 6 | 0.019 | 0.33 [0.00, 0.67] | 0.00 [0.00, 0.00] | 0.33 [0.00, 0.67] | 0.83 [0.50, 1.00] | 0.17 [0.00, 0.50] |
| IRRELEVANT (flagged) | 24 | 0.076 | 0.92 [0.79, 1.00] | 0.92 [0.79, 1.00] | 0.96 [0.88, 1.00] | 0.89 [0.74, 1.00] (n=19) | 0.92 [0.79, 1.00] |

## Verifier error_type vs gold fine label

error_type = the majority among the samples that voted for the winning label; `none` when the verdict is ACCURATE.

**Haiku oracle** (`e2-dev-haiku-oracle`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric |
|---|---|---|---|---|---|---|
| CONTRADICT | 6 | 10 | 6 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 7 | 0 | 16 | 1 | 1 | 0 |
| OVERSIMPLIFY | 6 | 0 | 0 | 1 | 0 | 1 |
| MISQUOTE | 1 | 0 | 2 | 0 | 0 | 3 |
| ETIQUETTE | 13 | 2 | 22 | 3 | 0 | 0 |
| ACCURATE | 151 | 0 | 22 | 2 | 2 | 8 |
| INDIRECT | 4 | 0 | 2 | 0 | 0 | 0 |
| IRRELEVANT | 2 | 0 | 22 | 0 | 0 | 0 |

**Haiku retrieved** (`e2-dev-haiku-retrieved`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution |
|---|---|---|---|---|---|---|---|
| CONTRADICT | 12 | 6 | 1 | 0 | 1 | 0 | 2 |
| NOT_SUBSTANTIATE | 9 | 0 | 13 | 2 | 1 | 0 | 0 |
| OVERSIMPLIFY | 6 | 1 | 0 | 0 | 0 | 1 | 0 |
| MISQUOTE | 1 | 0 | 2 | 0 | 0 | 3 | 0 |
| ETIQUETTE | 13 | 2 | 21 | 3 | 0 | 1 | 0 |
| ACCURATE | 154 | 1 | 20 | 2 | 2 | 5 | 1 |
| INDIRECT | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| IRRELEVANT | 2 | 0 | 22 | 0 | 0 | 0 | 0 |

**Haiku full paper** (`e2-dev-haiku-fullpaper`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 6 | 9 | 5 | 1 | 0 | 0 | 1 | 0 |
| NOT_SUBSTANTIATE | 11 | 0 | 9 | 2 | 1 | 2 | 0 | 0 |
| OVERSIMPLIFY | 5 | 0 | 0 | 2 | 0 | 1 | 0 | 0 |
| MISQUOTE | 1 | 0 | 1 | 0 | 0 | 4 | 0 | 0 |
| ETIQUETTE | 12 | 1 | 21 | 2 | 1 | 3 | 0 | 0 |
| ACCURATE | 148 | 1 | 16 | 4 | 3 | 8 | 4 | 1 |
| INDIRECT | 4 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| IRRELEVANT | 1 | 1 | 22 | 0 | 0 | 0 | 0 | 0 |

**Haiku abstract** (`e2-dev-haiku-abstract`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 8 | 7 | 4 | 2 | 1 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 7 | 0 | 11 | 1 | 2 | 0 | 0 | 0 |
| OVERSIMPLIFY | 4 | 0 | 3 | 1 | 0 | 0 | 0 | 0 |
| MISQUOTE | 1 | 0 | 2 | 0 | 0 | 3 | 0 | 0 |
| ETIQUETTE | 11 | 1 | 16 | 2 | 0 | 1 | 0 | 1 |
| ACCURATE | 110 | 0 | 52 | 9 | 1 | 6 | 1 | 0 |
| INDIRECT | 1 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| IRRELEVANT | 2 | 0 | 17 | 0 | 0 | 0 | 0 | 0 |

**Sonnet retrieved** (`e3-dev-sonnet`)

| gold \ error_type | none | contradiction | not_addressed | overstatement | wrong_population | numeric | misattribution | other |
|---|---|---|---|---|---|---|---|---|
| CONTRADICT | 11 | 6 | 4 | 1 | 0 | 0 | 0 | 0 |
| NOT_SUBSTANTIATE | 11 | 0 | 8 | 4 | 2 | 0 | 0 | 0 |
| OVERSIMPLIFY | 3 | 0 | 0 | 3 | 0 | 1 | 1 | 0 |
| MISQUOTE | 1 | 0 | 1 | 0 | 0 | 3 | 0 | 1 |
| ETIQUETTE | 14 | 3 | 10 | 12 | 0 | 1 | 0 | 0 |
| ACCURATE | 151 | 0 | 12 | 11 | 5 | 5 | 1 | 0 |
| INDIRECT | 5 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| IRRELEVANT | 2 | 1 | 18 | 0 | 3 | 0 | 0 | 0 |

## Does the error_type name the gold type? (caught errors only)

Expected: CONTRADICT → contradiction; NOT_SUBSTANTIATE → not_addressed; OVERSIMPLIFY → overstatement or wrong_population; MISQUOTE → numeric; ETIQUETTE → misattribution.

| gold type | Haiku oracle | Haiku retrieved | Haiku full paper | Haiku abstract | Sonnet retrieved |
|---|---|---|---|---|---|
| CONTRADICT | 10/15 | 6/10 | 9/14 | 7/13 | 6/11 |
| NOT_SUBSTANTIATE | 13/15 | 11/14 | 3/8 | 10/13 | 7/13 |
| OVERSIMPLIFY | 1/2 | 0/2 | 2/3 | 1/2 | 3/5 |
| MISQUOTE | 3/5 | 3/4 | 4/4 | 3/4 | 3/5 |
| ETIQUETTE | 0/19 | 0/18 | 0/15 | 0/15 | 0/24 |
