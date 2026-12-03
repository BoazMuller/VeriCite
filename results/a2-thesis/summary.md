# A2: the thesis, scored against the author's hand labels

54 citation instances, 33 cited works. Hand labels: {'supported': 50, 'problem': 3, 'cant_tell': 1}; problem types: {'exaggeration': 1, 'out_of_context': 2}. Flagged = Not accurate, Irrelevant or Needs review. `cant_tell` / unlabelled rows are left out of the 2x2 table.

| Run | full text / abstract / none | flagged | correct flags | false alarms | misses | flag precision | recall | review load | cost |
|---|---|---|---|---|---|---|---|---|---|
| A: automatic (sealed) | 20 / 22 / 12 | 29 | 2 | 27 | 1 | 7% | 67% | 55% | $0.20 |
| B: + PDFs for no-source works | 30 / 22 / 2 | 21 | 2 | 19 | 1 | 10% | 67% | 40% | $0.26 |
| C: + PDFs for abstract-only works too | 52 / 0 / 2 | 17 | 2 | 15 | 1 | 12% | 67% | 32% | $0.31 |

## Why false alarms were raised

| Run | status counts | needs review (no source / below τ) | false alarms by reason |
|---|---|---|---|
| A: automatic (sealed) | {'NEEDS_REVIEW': 23, 'ACCURATE': 24, 'IRRELEVANT': 3, 'NOT_ACCURATE': 4} | 12 / 11 | {'needs_review_below_tau': 9, 'needs_review_no_source': 11, 'irrelevant': 3, 'not_accurate': 4} |
| B: + PDFs for no-source works | {'NEEDS_REVIEW': 14, 'ACCURATE': 32, 'IRRELEVANT': 3, 'NOT_ACCURATE': 5} | 2 / 12 | {'needs_review_below_tau': 10, 'irrelevant': 3, 'not_accurate': 5, 'needs_review_no_source': 1} |
| C: + PDFs for abstract-only works too | {'ACCURATE': 36, 'NEEDS_REVIEW': 13, 'NOT_ACCURATE': 3, 'IRRELEVANT': 2} | 2 / 11 | {'needs_review_below_tau': 9, 'not_accurate': 3, 'needs_review_no_source': 1, 'irrelevant': 2} |

## Verdicts alone (citations the model judged confidently)

| Run | n | flagged + problem | flagged + supported | accurate + problem |
|---|---|---|---|---|
| A: automatic (sealed) | 31 | 0 | 7 | 1 |
| B: + PDFs for no-source works | 40 | 0 | 8 | 1 |
| C: + PDFs for abstract-only works too | 41 | 0 | 5 | 1 |

Source: `scripts/a2_score.py`; row-level file (git-ignored): `data/thesis/a2_rows.csv`.
