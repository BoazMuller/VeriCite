# Build sessions for a coding agent

How to have a separate Claude Code window build VeriCite, one session per block of the build order (plan §13). **Phase A** builds the tool and smoke-tests it with its UI, **phase B** runs the experiments on the same core code, and **phase C** evaluates and writes up. Each session starts fresh, reads `CLAUDE.md` and the named plan sections, works on its own branch, and ends with tests passing, a commit and a short report. It stops before anything that costs money.

## Model and effort
- **Default: Claude Opus 5.5 at `high` effort** (`/model opus`, `/effort high`). The project is mostly careful plumbing with many small modules; high effort balances getting the details right (schemas, caching, the spend guard) with speed.
- **Use `xhigh`** for sessions 2, 3 and 7: the LLM layer with the agent loop, the live fetch pipeline with messy real-world inputs, and the Batch API experiment harness.
- Sonnet 5.5 at `high` is a cheaper fallback for session 4 (plain UI) if usage limits bite.
- These settings are for the *builder* in your Claude Code subscription. They are unrelated to the models VeriCite itself calls (Haiku/Sonnet 5.5 at medium effort; plan D3/D4).

## How to run each session
1. Open a new Claude Code window in the repo. Start each session fresh (new window or `/clear`).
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
tests for everything testable (no test may call the Anthropic API; mock it). Run `uv run pytest` and
`uv run ruff check` before finishing. Commit with a clear message, then report: what you built, test
results, anything you were unsure about, and what the next session needs. Never run a paid command
with --execute unless I have said the run_id is approved.
```

---

# Phase A: build and smoke-test the tool (no experiments)

## Session 1: schemas, LaTeX extraction, labelling sheet, retrieval (free)
```
Session 1 — branch s1-extract-retrieval. Plan: §2.2 (steps 1, 3-segmentation and 4), §2.4, §4.2 (A2
protocol), §13 phase A steps 1–2, Appendix A.
1. src/vericite/schemas.py: the Pydantic models of §2.4 (incl. gold_fine_label, verbal_confidence).
2. src/vericite/latex/{extract,bib}.py: strip markup (pylatexenc), sentences (pysbd), \cite \citep
   \citet \autocite (+ optional args, starred forms), one Instance per cite key, ±1 context, bib lookup
   (bibtexparser). Tests on a small synthetic .tex/.bib.
3. A CLI: `uv run python -m vericite.latex.extract <tex> <bib> --labels-csv <out>` writing a labelling
   sheet (iid, cite_key, statement, context, bib title, year, doi; empty columns my_label,
   problem_type, minutes). No verdicts. Run it on data/thesis/main.tex + References.bib and write
   data/thesis/labels_template.csv (git-ignored). Report counts only, no thesis text.
4. src/vericite/fetch/{segment,index}.py: cleaning (A1), segmentation (A2), ±1-neighbour passages (A3),
   per-document index cache under ~/.vericite/cache/ keyed by doc id + embedder (A15).
5. src/vericite/retrieval/{bm25,dense,fusion,rerank}.py per Appendix A (A4–A14). Provisional default
   embedder BAAI/bge-base-en-v1.5 (plan §13; E1 decides later, so keep it configurable), RRF k=60,
   bge-reranker-base, Apple MPS if available. Unit tests on synthetic documents.
```
After session 1: **you** fill in `data/thesis/labels_template.csv` whenever it suits you (plan §4.2, about 2–3 h). Do it before you see any tool output on the thesis.

## Session 2: LLM layer, verifier, evidence-check agent (plan first, xhigh)
```
Session 2 — branch s2-llm-agent. Plan: §2.2 steps 5–7, §2.3, §2.5, §2.7, §5 items 6–7, decisions D1–D4,
D8–D10, D16, D17. Start in plan mode and show me the design of llm.py and the graph first.
1. src/vericite/verify/llm.py — the ONLY module that imports anthropic. Read budget.py and
   tests/test_budget.py first. Structured outputs with the Pydantic schema (no forced tool choice),
   output_config effort "medium", never temperature/top_p/top_k, pinned model ids, disk cache keyed by
   (model, effort, prompt hash, sample index), token + cost logging, retries and validation-retry rate.
   Before every request call SpendGuard.authorize(run_id, worst_case) (input tokens + max_tokens
   output) and SpendGuard.record() with the real usage afterwards. Synchronous calls only for now;
   the Batch API comes in phase B, so design it to be added without changing callers.
2. verify/{prompts,verifier,aggregate}.py: verifier prompt per §2.5 (incl. verbal_confidence), N
   samples, majority vote, vote share, tau abstention (provisional tau = 0.7), evidence-id validation.
3. research/evidence_check.py + graph.py: evidence-check agent and the LangGraph loop (conditional
   edge, max 2 extra rounds, evidence merged and capped at 10, SearchTrace recorded) for one citation
   whose document is already indexed.
4. Tests with a mocked client for everything, incl. the loop cap and the guard being called. No paid
   call in this session.
```

## Session 3: live pipeline end to end (plan first, xhigh)
```
Session 3 — branch s3-live-pipeline. Plan: §2.1, §2.2 steps 1–3 and 2b, §2.5 resolution agent, D11,
D15, D18, §4.2 (planted errors). Start in plan mode.
1. resolve/{deterministic,tools,agent}.py: Crossref/OpenAlex/Semantic Scholar, fuzzy title >= 90 +
   year; Haiku agent fallback with max 6 tool calls, going through llm.py.
2. fetch/sources.py: Unpaywall -> PMC XML -> arXiv -> OA link (pypdf for PDFs) -> abstract ->
   unverifiable, with coverage tags; polite rate limiting; the Unpaywall contact email loaded from the
   environment via python-dotenv (UNPAYWALL_EMAIL); disk cache by DOI.
3. graph.py: the full pipeline .tex/.bib -> Instances -> resolution -> fetch+index -> retrieval ->
   evidence check -> verify -> Verdicts, with progress callbacks for the UI, and a CLI:
   `uv run python -m vericite.graph <tex> <bib> --run-id <id> [--execute]`. Without --execute it does
   everything free (extraction, resolution, fetching, indexing, retrieval) and prints the resolution
   routes, coverage split and the cost estimate of the paid steps.
4. data/demo/planted_errors.{tex,bib}: a real open-access paragraph, ~15 citations, 3 planted errors
   (overstated claim, wrong number, swapped key), one citation whose evidence is in the results.
5. Offline tests with recorded HTTP fixtures. Run the free dry run on data/demo and report the
   resolution routes, coverage split and estimate for run_id `smoke-demo-haiku`. Never run the
   pipeline on data/thesis in this session. Then stop.
```
**Smoke test, part 1:** if the estimate looks right, approve `smoke-demo-haiku` with `--max-usd 2` and ask the agent to execute it from the CLI. Check that the 3 planted errors are flagged.

## Session 4: UI round 1, simple (Sonnet 5.5 high is fine)
```
Session 4 — branch s4-ui-round1. Plan: §9 (the "Two build rounds" part; build ROUND 1 ONLY), §9.2,
D19, D20, D23. Build store/history.py (SQLite at ~/.vericite/history.db, delete per check / all) and a
plain Streamlit app (app/Home.py, app/components.py) with default widgets and no custom CSS: sidebar
"New check" + history list; upload .tex/.bib, model select, a free dry run first that shows the
resolution/coverage summary and the cost estimate with its run_id; if that run_id is not approved,
show the approve command for me to run in a terminal, plus a "Check again" button; then "Check
citations" with st.status progress. Result: st.metric summary, flagged citations first as expanders
(verdict, vote share, coverage, sentence, rationale; evidence, bib vs resolved title, search trace),
then "Show all citations". Opening a stored check makes no API calls. Store the smoke-demo-haiku run
from session 3 in history. No polish: stop after round 1 and list what round 2 should add.
```
**Smoke test, part 2:** run `uv run streamlit run app/Home.py`, open the demo check from history, then run one new check on an open-access arXiv paper with LaTeX source (not your thesis). Approve its run_id when the app asks (`--max-usd 2`). Check that the re-search trace and coverage badges appear and the cost per citation is sensible. Tell the agent what to fix.

## Session 5: UI round 2, polish
```
Session 5 — branch s5-ui-polish. Plan: §9 (everything marked round 2), §9.1 layout, §9.2. Starting
from the working round-1 app, add: verdict chips and coverage badges (colours from §9), the layout
sketch in §9.1, rename/delete in history, Re-run and version comparison, CSV/Markdown export, an
empty state, a privacy notice and a tidy collapsed settings panel (N, tau, re-search on/off). Keep
behaviour identical. Take before/after screenshots.
```
**Checkpoint:** use the tool yourself on a paper or two and sign it off before phase B. Any fixes go in a short follow-up session.

---

# Phase B: experiments (same core code)

## Session 6: dataset, metrics, E1 (free)
```
Session 6 — branch s6-data-e1. Plan: §4.1, §6.1, §6.2 E1, §6.3, Appendix B, §13 phase B steps 8–9.
1. data/scripts/get_citation_integrity.py: download the ScienceNLP-Lab/Citation-Integrity data
   (Data/*.jsonl, Data/multivers-format/*, Data/annotations.zip) into data/raw/ (git-ignored).
2. src/vericite/data/citation_integrity.py: official splits -> Instance objects + SourceDocument per
   cited article (full text, gold evidence ids). Attach fine-grained labels from annotations.zip; check
   that mapping them to coarse labels (Sarol et al. §2.5.3, INDIRECT -> ACCURATE) reproduces the jsonl
   labels and report mismatches. Deduplicate identical (sentence, article) pairs; report the count.
3. data/scripts/make_splits.py -> data/splits.json; dataset statistics -> results/dataset_stats.json.
4. src/vericite/eval/{retrieval_metrics,cls_metrics,calibration,stats}.py: M1–M11 and Appendix B,
   bootstrap CIs incl. cluster bootstrap by article and paired bootstrap; tests on hand-computed cases.
5. eval/run_experiment.py `e1` subcommand (configs/experiments/e1.yaml) reusing the session-1
   retrieval code: recall@1/3/5/10 with CIs and indexing time per paper for every variant, dev only
   (test with --final). Write results/<run_id>/... Report the table and recommend the embedder.
```

## Session 7: experiment harness and pilot (plan first, xhigh)
```
Session 7 — branch s7-harness. Plan: §2.7, §4.1 (abstracts), §6.2 (E0, E2, E3, E4), §15, D12, D21.
1. Add the Message Batches path to llm.py (submit, poll, collect, cache; authorize the whole batch's
   worst case before submitting; record each result).
2. data/scripts/get_abstracts.py -> data/abstracts.json (PubMed/OpenAlex, UNPAYWALL_EMAIL as contact).
3. verify/nli.py: zero-shot DeBERTa-v3 NLI baseline; temperature scaling / isotonic in
   eval/calibration.py fitted on dev only.
4. run_experiment.py subcommands pilot, e0, e2, e3, e4 — paid ones dry-run unless --execute, printing
   run_id, calls, expected and worst-case cost (standard and batch). Mock-client tests.
Finish by printing the dry-run estimate for `pilot-dev-haiku` (50 dev instances, Haiku and Sonnet, 10
samples) and stop. After I approve it, execute it, compare measured vs assumed tokens and update the
§15 cost table with real numbers.
```

## Session 8: run E2/E3/E4 + A1, then E5 (paid; approvals)
```
Session 8 — branch s8-experiments. Plan: §6.2–6.3, §7 step 0 (A1), §15 with the pilot's measured costs.
For each run — E2 (oracle, retrieved, abstract_only; full_paper on the n=300 subset), E3 (Sonnet
subset), E5 (loop off/on, check rounds as successive batches) — print the dry-run estimate, run_id and
approval command one run at a time, wait for my approval, then execute with the Batch API. Tune tau
and any ★ setting on dev only. Compute E0, E4 (all confidence sources, raw and recalibrated) and A1
(src/vericite/analysis/error_types.py) from saved predictions. Write results/<run_id>/metrics.json and
a short markdown summary per experiment. Finally propose the frozen configuration for configs/base.yaml
(plan §13 step 12) and wait for my OK. Test-split runs only when I say "final", with --final.
```

---

# Phase C: evaluation and write-up

## Session 9: thesis evaluation (A2) and error analysis
```
Session 9 — branch s9-a2-errors. Plan: §4.2 (A2 protocol), §6.2 A2, §7. Precondition: I have filled
in data/thesis/labels_template.csv. Print the estimate for the thesis run, wait for approval, run it
with the frozen configuration and store it in history. Then src/vericite/analysis/practical_eval.py:
the 2x2 table, flag precision, false alarms, misses, review load, time saved (t from my minutes
column), coverage split, cost and wall-clock. Then analysis/error_sampling.py: a stratified sample of
60–80 test errors in a coding sheet for me (§7). Output to results/thesis/ (git-ignored) + a summary.
```

## Session 10: figures, README, final test runs
```
Session 10 — branch s10-final. Plan: §6.3, §10 figures list, §12 checklist, §13 step 14. Build
notebooks/figures.ipynb to regenerate every figure from results/. Complete the README (setup, secrets,
data script, one command per experiment, app launch, approval workflow). Then, only when I say
"final", print the estimates for the --final test runs of the chosen configuration, wait for approval
and run them once. Tick off the §12 checklist and report anything missing.
```

## Order and parallelism
Phase A runs in order (1 → 2 → 3 → 4 → 5) and ends with your sign-off. Session 6 is free and needs only session 1, so you can run it in a parallel worktree during phase A to save time. Sessions 7 → 8 → 9 → 10 follow in order. The thesis labels (available after session 1) are needed only by session 9.
