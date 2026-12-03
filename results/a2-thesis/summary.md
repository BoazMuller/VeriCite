# A2: the thesis, scored against the author's hand labels

54 citation instances, 33 cited works. Hand labels: {'supported': 46, 'problem': 7, 'cant_tell': 1}; problem types: {'other': 1, 'exaggeration': 2, 'contradiction': 2, 'out_of_context': 2}. Flagged = Not accurate, Irrelevant or Needs review. `cant_tell` / unlabelled rows are left out of the 2x2 table.

Labels: the author labelled every citation before seeing any tool output; for the citations the tool flagged, the author then checked the tool's specific objections against the sources and relabelled 4 as problems after confirming them. The table uses these final labels.

| Run | full text / abstract / none | flagged | correct flags | false alarms | misses | flag precision | recall | review load | cost |
|---|---|---|---|---|---|---|---|---|---|
| A: automatic (sealed) | 20 / 22 / 12 | 29 | 6 | 23 | 1 | 21% | 86% | 55% | $0.20 |
| B: + PDFs for no-source works | 30 / 22 / 2 | 21 | 6 | 15 | 1 | 29% | 86% | 40% | $0.26 |
| C: + PDFs for abstract-only works too | 52 / 0 / 2 | 17 | 6 | 11 | 1 | 35% | 86% | 32% | $0.31 |

## Why false alarms were raised

| Run | status counts | needs review (no source / below τ) | false alarms by reason |
|---|---|---|---|
| A: automatic (sealed) | {'NEEDS_REVIEW': 23, 'ACCURATE': 24, 'IRRELEVANT': 3, 'NOT_ACCURATE': 4} | 12 / 11 | {'needs_review_below_tau': 8, 'needs_review_no_source': 10, 'irrelevant': 3, 'not_accurate': 2} |
| B: + PDFs for no-source works | {'NEEDS_REVIEW': 14, 'ACCURATE': 32, 'IRRELEVANT': 3, 'NOT_ACCURATE': 5} | 2 / 12 | {'needs_review_below_tau': 9, 'irrelevant': 3, 'needs_review_no_source': 1, 'not_accurate': 2} |
| C: + PDFs for abstract-only works too | {'ACCURATE': 36, 'NEEDS_REVIEW': 13, 'NOT_ACCURATE': 3, 'IRRELEVANT': 2} | 2 / 11 | {'needs_review_below_tau': 8, 'needs_review_no_source': 1, 'irrelevant': 2} |

## Verdicts alone (citations the model judged confidently)

| Run | n | flagged + problem | flagged + supported | accurate + problem |
|---|---|---|---|---|
| A: automatic (sealed) | 31 | 2 | 5 | 1 |
| B: + PDFs for no-source works | 40 | 3 | 5 | 1 |
| C: + PDFs for abstract-only works too | 41 | 3 | 2 | 1 |

Source: `scripts/a2_score.py`; row-level file (git-ignored): `data/thesis/a2_rows.csv`.
