# tau-dev-haiku

Abstention threshold tau (D10) on dev for the default configuration: source run `e3-dev-haiku` (Haiku, retrieved evidence, 10 samples), n = 316. A citation whose confidence is below tau is shown as NEEDS_REVIEW. tau is chosen and evaluated on the same dev citations (in-sample); **dev only**, test comes later.

No abstention: accuracy 0.696, macro-F1 0.599, catch rate 0.475, review load 0.358 (share not shown as ACCURATE).

Column key: *flag catch* = share of gold NOT_ACCURATE shown as NOT_ACCURATE or NEEDS_REVIEW (the §1.4 "catch rate at the operating point", target >= 0.70); *review load* = share of all citations not shown as ACCURATE.

## vote share (N = 10)

6 distinct values; 72% of citations at the maximum. Accuracy at 80% coverage (ties split evenly): 0.753.

| target coverage | tau | coverage | accuracy kept [95% CI] | macro-F1 kept | needs review | review load | flag catch |
|---|---|---|---|---|---|---|---|
| 0.95 | 0.600 | 0.972 | 0.710 [0.66, 0.76] | 0.616 | 0.028 | 0.370 | 0.505 |
| 0.90 | 0.700 | 0.927 | 0.720 [0.67, 0.77] | 0.626 | 0.073 | 0.380 | 0.525 |
| 0.85 | 0.800 | 0.877 | 0.729 [0.68, 0.78] | 0.635 | 0.123 | 0.405 | 0.554 |
| 0.80 | 0.900 | 0.832 | 0.741 [0.68, 0.79] | 0.650 | 0.168 | 0.427 | 0.574 |
| 0.75 | 0.900 | 0.832 | 0.741 [0.68, 0.79] | 0.650 | 0.168 | 0.427 | 0.574 |
| 0.70 | 1.000 | 0.725 | 0.786 [0.73, 0.84] | 0.693 | 0.275 | 0.481 | 0.693 |

Full risk-coverage curve (every distinct vote share):

| tau | coverage | accuracy |
|---|---|---|
| 1.0 | 0.725 | 0.786 |
| 0.9 | 0.832 | 0.741 |
| 0.8 | 0.877 | 0.729 |
| 0.7 | 0.927 | 0.720 |
| 0.6 | 0.972 | 0.710 |
| 0.5 | 1.000 | 0.696 |

## mean verbal confidence

250 distinct values; 0% of citations at the maximum. Accuracy at 80% coverage (ties split evenly): 0.738.

| target coverage | tau | coverage | accuracy kept [95% CI] | macro-F1 kept | needs review | review load | flag catch |
|---|---|---|---|---|---|---|---|
| 0.95 | 0.559 | 0.953 | 0.708 [0.65, 0.75] | 0.601 | 0.047 | 0.358 | 0.475 |
| 0.90 | 0.588 | 0.902 | 0.719 [0.67, 0.77] | 0.602 | 0.098 | 0.377 | 0.515 |
| 0.85 | 0.609 | 0.854 | 0.726 [0.67, 0.78] | 0.604 | 0.146 | 0.402 | 0.535 |
| 0.80 | 0.628 | 0.807 | 0.737 [0.69, 0.79] | 0.608 | 0.193 | 0.424 | 0.564 |
| 0.75 | 0.647 | 0.750 | 0.747 [0.69, 0.80] | 0.598 | 0.250 | 0.446 | 0.594 |
| 0.70 | 0.664 | 0.703 | 0.766 [0.71, 0.82] | 0.620 | 0.297 | 0.468 | 0.644 |

## vote share, ties broken by verbal

253 distinct values; 3% of citations at the maximum. Accuracy at 80% coverage (ties split evenly): 0.743.

| target coverage | tau | coverage | accuracy kept [95% CI] | macro-F1 kept | needs review | review load | flag catch |
|---|---|---|---|---|---|---|---|
| 0.95 | 0.6000 | 0.953 | 0.714 [0.66, 0.76] | 0.615 | 0.047 | 0.373 | 0.515 |
| 0.90 | 0.7000 | 0.902 | 0.726 [0.67, 0.78] | 0.629 | 0.098 | 0.389 | 0.535 |
| 0.85 | 0.7999 | 0.854 | 0.741 [0.69, 0.79] | 0.648 | 0.146 | 0.418 | 0.574 |
| 0.80 | 0.8997 | 0.804 | 0.744 [0.69, 0.80] | 0.646 | 0.196 | 0.440 | 0.594 |
| 0.75 | 0.8999 | 0.750 | 0.776 [0.72, 0.83] | 0.681 | 0.250 | 0.478 | 0.673 |
| 0.70 | 0.9996 | 0.703 | 0.793 [0.74, 0.85] | 0.690 | 0.297 | 0.481 | 0.693 |

## Recommendation

**Recommended: tau = 0.9 on the vote share** (D9 keeps the vote share as the tool's confidence): the highest threshold with coverage >= 80%, accuracy 0.741 on the kept 83%, flag catch 0.574 (no abstention: 0.475). If the tool moves to a single call (E4), use the verbal tau above instead.

- **Vote share** cannot hit 80% coverage exactly: it takes 6 values and 72% of citations are unanimous, so the choice is between tau = 1.0 and the next value down. choose_tau picks tau = 0.9 (coverage 0.832, accuracy 0.741, flag catch 0.574).
- **Mean verbal confidence** reaches the target almost exactly: tau = 0.63 (coverage 0.807, accuracy 0.737, flag catch 0.564).
- **Vote share with verbal tie-break**: coverage 0.804, accuracy 0.744, flag catch 0.594.
- None of them reaches the §1.4 target of accuracy >= 0.80 at 80% coverage on dev.

