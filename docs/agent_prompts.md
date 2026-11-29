# Build sessions for a coding agent

How to have a separate Claude Code window build VeriCite, one session per block of the build order (plan §13). Each session starts fresh, reads `CLAUDE.md` and the named plan sections, works on its own branch, and ends with tests passing, a commit and a short report. It stops before anything that costs money.

## Model and effort
- **Default: Claude Opus 5.5 at `high` effort** (`/model opus`, `/effort high`). This project is mostly careful plumbing with many small modules. High effort is the right balance between getting the details right (schemas, metrics, caching, the spend guard) and speed.
- **Use `xhigh`** for sessions 3 and 6, the two with the trickiest design (the Batch API and caching layer; the live fetch pipeline with messy real-world inputs).
- Sonnet 5.5 at `high` is a cheaper fallback for session 7 (plain UI) if usage limits bite.
- These are your Claude Code subscription settings for the *builder*. They are unrelated to the models VeriCite itself calls (Haiku/Sonnet 5.5, medium effort; plan D3/D4).

## How to run each session
1. Open a new Claude Code window in the repo. Start each session with `/clear` or a new window, never a long carried-over chat.
2. For sessions marked **plan first**, press Shift+Tab into plan mode, paste the prompt, review its plan, then let it build.
3. When it finishes, review the diff (or run `/code-review`), then merge the branch into `main`.
4. **Paid steps:** the agent prints a dry-run estimate and a run_id. If you agree, run this yourself in a normal terminal:
   `uv run vericite approve <run_id> --max-usd <amount>`
   Then tell the agent "approved, execute <run_id>". Check spend any time with `uv run vericite budget`.

## Common preamble (paste at the top of every session prompt)
```
You are building VeriCite. Read CLAUDE.md first and follow it exactly, including "Spending and secrets".
Read the plan sections named below in docs/VeriCite_project_plan.md before writing code; do not deviate
from decisions D1–D23 without asking me. Work on a new git branch named after this session. Write unit
tests for everything testable (no test may call the Anthropic API; mock it). Code is PEP 8: run
`uv run pytest`, `uv run ruff check` and `uv run ruff format` before finishing, and update the
README status table and commands for what you built, and add your findings and decisions to
docs/findings.md. Commit with a clear message, then report: what you built, test
results, anything you were unsure about, and what the next session needs. Never run a paid command
with --execute unless I have said the run_id is approved.
```

---

## Session 1: data, splits, metrics (free) — plan §2.4, §4.1, §6.1, App. B, §13 steps 1–2
```
Session 1 — branch s1-data-metrics. Plan: §2.4, §4.1, §6.1, §6.3, Appendix B, §13 steps 1–2.
1. src/vericite/schemas.py: the Pydantic models of §2.4 (incl. gold_fine_label, verbal_confidence).
2. data/scripts/get_citation_integrity.py: download the ScienceNLP-Lab/Citation-Integrity repo data
   (Data/*.jsonl, Data/multivers-format/*, Data/annotations.zip) into data/raw/ (git-ignored).
3. src/vericite/data/citation_integrity.py: load the official splits into Instance objects plus
   SourceDocument per cited article (full text, gold evidence sentence ids). Attach the fine-grained
   labels from annotations.zip and check that mapping them to coarse labels (Sarol et al. §2.5.3,
   INDIRECT -> ACCURATE) reproduces the jsonl labels; report mismatches. Deduplicate identical
   (sentence, article) pairs and report the count.
4. data/scripts/make_splits.py -> data/splits.json; print dataset statistics (per split: instances,
   articles, coarse and fine label counts, abstract availability). Save them to results/dataset_stats.json.
5. src/vericite/eval/{retrieval_metrics,cls_metrics,calibration,stats}.py: M1–M11 from §6.1 and
   Appendix B (recall@k, macro-F1, per-class recall, confusion matrix, ECE with discrete bins,
   reliability-diagram data, Brier, accuracy at coverage, catch rate per fine label, flag
   precision / review load), bootstrap CIs incl. cluster bootstrap by article and paired bootstrap.
   Test each metric on small hand-computed examples.
Do not touch retrieval or the LLM yet.
```

## Session 2: retrieval stack, E1, LaTeX extraction (free) — plan §2.2 steps 1 and 4, §5, App. A, E1
```
Session 2 — branch s2-retrieval-e1. Plan: §2.2 (steps 1 and 4), §5 items 2–5, §6.2 E1, Appendix A.
1. src/vericite/fetch/{segment,index}.py: sentence segmentation (pysbd), A1 cleaning, ±1-neighbour
   passages, per-document index cache under ~/.vericite/cache/ keyed by doc id + embedder.
2. src/vericite/retrieval/{bm25,dense,fusion,rerank}.py per Appendix A (A4–A14), embedders from D5,
   bge query instruction, RRF k=60, bge-reranker-base. Use Apple MPS if available, else CPU.
3. src/vericite/eval/run_experiment.py with an `e1` subcommand driven by configs/experiments/e1.yaml:
   recall@1/3/5/10 with bootstrap CIs and indexing time per paper, for every retriever variant, on
   dev (test only with --final). Write results/<run_id>/{config.yaml,predictions.jsonl,metrics.json}.
   Run E1 on dev and report the table.
4. src/vericite/latex/{extract,bib}.py (step 1 of §2.2): citing sentences with ±1 context, one
   Instance per cite key (multi-cites split), \cite \citep \citet \autocite variants, bib lookup.
   Tests on a small synthetic .tex. Then add `uv run python -m vericite.latex.extract <tex> <bib>
   --labels-csv <out>` which writes a labelling sheet (iid, cite_key, statement, context, bib title,
   empty columns: my_label, problem_type, minutes) — no verdicts. Run it on data/thesis/ and write
   data/thesis/labels_template.csv (git-ignored). Do not print thesis text in your report beyond counts.
```
After session 2: **you** fill in `data/thesis/labels_template.csv` (plan §4.2 A2, about 2–3 h) at any point before session 9. Do it before you ever see tool output on the thesis. Until then nobody runs the pipeline on the thesis: smoke tests use the planted-errors demo or another open-access paper. The thesis is run once, with the frozen final tool (session 9), and that stored run is also the one shown in the presentation demo.

## Session 3: LLM layer, verifier, NLI, dry runs (plan first, xhigh) — plan §2.3, §2.5, §2.7, §6.2, §15
```
Session 3 — branch s3-llm-verifier. Plan: §2.2 steps 6–7, §2.3, §2.5, §2.7, §6.2 (E0, E2, E3, E4),
§15, decisions D2–D4, D9, D10, D12, D16, D21. Start in plan mode and show me the design of llm.py first.
1. src/vericite/verify/llm.py — the ONLY module that imports anthropic. Structured outputs with the
   Pydantic schema (no forced tool choice), output_config effort "medium", never temperature/top_p/top_k,
   pinned model ids. Disk cache keyed by (model, effort, prompt hash, sample index). Token + cost
   logging. Message Batches API path for offline runs (submit, poll, collect, cache). Before every
   request or batch call SpendGuard.authorize(run_id, worst_case) — worst case = input tokens +
   max_tokens output for every request in the batch — and SpendGuard.record() per result with real
   usage. Retries and validation-retry rate logged. Read budget.py and tests/test_budget.py first.
2. verify/{prompts,verifier,aggregate}.py: verifier prompt per §2.5 (incl. verbal_confidence), 10
   samples, majority vote, vote share, tau abstention, evidence-id validation.
3. verify/nli.py: zero-shot DeBERTa-v3 NLI baseline (D12) with label mapping and softmax; calibration
   helpers (temperature scaling, isotonic) in eval/calibration.py fitted on dev only.
4. data/scripts/get_abstracts.py: abstracts of the 100 cited articles from PubMed/OpenAlex using
   UNPAYWALL_EMAIL from .env as the contact address -> data/abstracts.json.
5. run_experiment.py subcommands pilot, e0, e2, e3, e4 (configs/experiments/*.yaml). Every paid
   subcommand is dry-run unless --execute: print run_id, calls, expected and worst-case cost
   (standard and batch). E0 and E4 need no new paid calls. Mock-client tests for the whole path.
Finish by printing the dry-run estimate for `pilot-dev-haiku` (50 dev instances, Haiku and Sonnet,
10 samples) and stop. I will approve it and ask you to execute it in a follow-up message, then you
compare measured vs assumed tokens and update the §15 cost table with real numbers.
```

## Session 4: run the offline experiments (paid; approvals) — plan §6, §7 A1, §15
```
Session 4 — branch s4-experiments. Plan: §6.2–6.3, §7 step 0 (A1), §15 with the pilot's measured costs.
Using the code from session 3: for each of E2 (oracle, retrieved, abstract_only on dev; full_paper on
the n=300 subset), E3 (Sonnet subset) — print the dry-run estimate, run_id and approval command one
run at a time, wait for my approval, then execute with the Batch API. Tune tau and any ★ setting on
dev only. Then compute E0 and E4 (all confidence sources, raw and recalibrated) and A1 (catch rate per
fine label) from saved predictions in src/vericite/analysis/error_types.py. Produce
results/<run_id>/metrics.json and a short markdown summary per experiment. Test-split runs only when
I say "final", with --final.
```

## Session 5: evidence-check agent and E5 (plan first) — plan §2.2 step 5, §2.5, D1, D8, E5
```
Session 5 — branch s5-research-loop. Plan: §2.2 step 5, §2.5 evidence-check prompt, §2.7 (batched
rounds), §5 item 6, decisions D1 and D8, §6.2 E5, §7 categories A1/A2.
Build research/evidence_check.py and the LangGraph loop in graph.py (conditional edge, max 2 extra
rounds, evidence merged and capped at 10, SearchTrace recorded). Offline E5 runs the check rounds as
successive batches. Unit-test the loop cap and merging with a mocked LLM. Add an `e5` subcommand
(dry-run by default), print its estimate and stop for my approval.
```

## Session 6: live pipeline (plan first, xhigh) — plan §2.2 steps 1–3, D11, D15, D18, §4.2
```
Session 6 — branch s6-live-pipeline. Plan: §2.2 steps 1–3 and 2b, §2.5 resolution agent, D11, D15,
D18, §4.2. Build resolve/{deterministic,tools,agent}.py (Crossref/OpenAlex/Semantic Scholar, fuzzy
title >= 90 + year; Haiku agent fallback with max 6 tool calls, going through llm.py), and
fetch/sources.py (Unpaywall -> PMC XML -> arXiv -> OA link -> abstract -> unverifiable, coverage tags,
polite rate limiting, UNPAYWALL_EMAIL from .env, disk cache by DOI). Wire the full graph from .tex/.bib
to Verdicts. Write data/demo/planted_errors.{tex,bib} as in §4.2. Make resolution and fetching
testable offline (recorded HTTP fixtures). A dry run on data/demo and data/thesis must report
resolution routes and coverage split without any paid call; then print the paid estimate and stop.
Report only counts for the thesis, not its text.
```

## Session 7: UI round 1, simple (Sonnet 5.5 high is fine) — plan §9 "Round 1", §9.2, D19, D20, D23
```
Session 7 — branch s7-ui-round1. Plan: §9 (the "Two build rounds" part; build ROUND 1 ONLY), §9.2,
D19, D20, D23. Build store/history.py (SQLite at ~/.vericite/history.db, delete per check / all) and a
plain Streamlit app (app/Home.py, app/components.py) with default widgets and no custom CSS: sidebar
"New check" + history list; upload .tex/.bib, model select, Check citations with st.status progress;
result = st.metric summary, flagged citations first as expanders (verdict, vote share, coverage,
sentence, rationale; evidence, bib vs resolved title, search trace), then "Show all citations".
Runs that would cost money must show the estimate and require the user to have approved the run_id
(the app shows the approve command if not). Load stored checks with no API calls. No polish: stop
after round 1 and list what round 2 should add.
```

## Session 8: thesis evaluation and error analysis — plan §4.2 A2, §7
```
Session 8 — branch s8-a2-errors. Plan: §4.2 (A2 protocol), §6.2 A2, §7. Precondition: I have filled in
data/thesis/labels_template.csv. Print the estimate for the thesis run, wait for approval, run it with
the frozen final configuration and store it in history. Then src/vericite/analysis/practical_eval.py:
the 2x2 table, flag precision, false alarms, misses, review load, time saved (t from my minutes
column), coverage split, cost and wall-clock. Then analysis/error_sampling.py: stratified sample of
60–80 test errors into a coding sheet for me (§7). Output results/thesis/ (git-ignored) and a summary.
```

## Session 9: UI round 2, polish — plan §9 round 2
```
Session 9 — branch s9-ui-polish. Plan: §9 (everything marked round 2), §9.1 layout, §9.2. Starting
from the working round-1 app, add: verdict chips and coverage badges (colours from §9), the layout
sketch in §9.1, rename/delete in history, Re-run and version comparison, CSV/Markdown export, an
empty state, a privacy notice and a tidy collapsed settings panel. Keep behaviour identical; add
screenshots of before/after to the report.
```

## Session 10: figures, README, final test runs — plan §10, §12, §13 step 10
```
Session 10 — branch s10-final. Plan: §6.3, §10 figures list, §12 checklist, §13 step 10. Build
notebooks/figures.ipynb to regenerate every figure from results/. Complete the README (setup, .env,
data script, one command per experiment, app launch, approval workflow). Then, only when I say
"final", print the estimates for the --final test runs of the chosen configuration, wait for approval
and run them once. Tick off the §12 checklist and report anything missing.
```

## Order and parallelism
Sessions 1 → 2 → 3 must run in order. After session 3, sessions 5, 6 and 7 can run in parallel worktrees if you want speed, but sequential is simpler to review. Session 4 needs session 3 and December budget. Session 8 needs 6 and 7 plus your labels.
