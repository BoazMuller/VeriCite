# VeriCite

VeriCite is an agentic RAG tool that checks whether the citations in a LaTeX draft (`.tex` + `.bib`) are supported by the papers they cite. For each citing sentence it:
1. finds the cited paper and fetches a legal open-access copy, falling back to the abstract;
2. retrieves the relevant passages from that paper only;
3. lets an evidence-check agent search the paper again if the evidence is thin;
4. has Claude judge the citation as **Accurate / Not accurate / Irrelevant**, with evidence and a confidence score from 10 samples.

Low-confidence citations are flagged for human review.

MA439 (LSE) summative project. Full design: [docs/VeriCite_project_plan.md](docs/VeriCite_project_plan.md). Assistant and agent rules: [CLAUDE.md](CLAUDE.md). Build sessions: [docs/agent_prompts.md](docs/agent_prompts.md).

## Status
| Part | State |
|---|---|
| Data loader, official splits, fine-grained labels, metrics + bootstrap CIs | done (session 1) |
| Retrieval stack (BM25, bge embedders, RRF, reranker); **E1 on dev** | done (session 2); embedder = bge-base |
| LaTeX/BibTeX citation extraction; thesis labelling sheet | done (session 2) |
| LLM layer (cache, cost, spend guard, structured outputs, Batch API), verifier, aggregation, NLI baseline, recalibration; E0 | done (session 3) |
| Pilot → E2, E3, E4 on dev | done (session 3) |
| Dev analysis: A1 error types, abstention τ, paired comparisons, NLI sanity check; [results/dev_summary.md](results/dev_summary.md) | done (session 4); τ = 0.9 set in `configs/base.yaml` |
| Evidence-check agent + re-search loop (LangGraph: `research/`, `graph.py`); E5 runner (`e5`) | built (session 5); E5 on dev awaits approval of `e5-dev-haiku-loopon` |
| Live pipeline: reference resolution (code + Haiku agent fallback), fetch chain (Unpaywall → PMC XML → arXiv → OA link → abstract) with coverage tags, full LangGraph pipeline + CLI (`python -m vericite.graph`); demo with planted errors ([data/demo/README.md](data/demo/README.md)) | built (session 6); free dry runs on the demo and thesis next, then approval of `live-planted_errors-haiku` |
| Streamlit app round 1 (plain, D23): upload (.tex + .bib or Overleaf .zip) → free dry run with estimate → approval check → paid check with progress → results; local SQLite history (`store/history.py`) | built (session 7) |
| Streamlit app round 2 (polish) | to do |
| Test runs (`--final`), thesis evaluation (A2), manual error coding, figures | to do |

## How the repository is organised
The **tool** and the **experiments** share one core pipeline (plan §9), so what is evaluated is exactly what the app runs. The dependency goes one way only: experiment code imports the tool, never the reverse.

| Path | Role |
|---|---|
| `src/vericite/latex/` | Tool, step 1: extract citing sentences and bib entries |
| `src/vericite/resolve/` | Tool, step 2: match bib entries to papers (`deterministic.py`; `agent.py`, the Haiku fallback; `tools.py`, Crossref/OpenAlex/Semantic Scholar) |
| `src/vericite/fetch/` | Tool, step 3: fetch chain (`sources.py`), polite cached HTTP (`http.py`), XML/HTML/PDF/LaTeX to text (`fulltext.py`), segmentation and the per-paper index |
| `src/vericite/retrieval/` | Tool, step 4: BM25 + dense + RRF + reranker, scoped to one paper |
| `src/vericite/research/` | Tool, step 5: evidence-check agent (re-search loop) |
| `src/vericite/verify/` | Tool, steps 6–7: prompts, LLM client (`llm.py`), spend guard (`budget.py`), verifier, aggregation, NLI baseline |
| `src/vericite/graph.py`, `src/vericite/store/`, `src/vericite/app_service.py`, `app/` | Tool: the live pipeline graph and its CLI, SQLite history, the app-facing service (no Streamlit; tested), the Streamlit app (layout only) |
| `src/vericite/data/` | Experiments: Citation-Integrity loader and splits |
| `src/vericite/eval/` | Experiments: metrics, calibration, bootstrap, `run_experiment` (verifier runs in `llm_runs.py`, E5 in `research_runs.py`) |
| `src/vericite/analysis/` | Experiments: A1 error types, abstention τ, paired run comparisons; later error sampling and A2 |
| `configs/` | `base.yaml` (tool defaults, pricing, budget) and `experiments/e1–e5.yaml` |
| `data/` | Download scripts, `splits.json`, `abstracts.json`, `demo/` (planted-errors draft and its answer key; raw corpus and thesis are git-ignored) |
| `results/<run_id>/` | Per run: `config.yaml`, `predictions.jsonl`, `metrics.json`, `summary.md` (re-analyses such as `a1-dev` have no predictions); `results/dev_summary.md` brings the dev results together |
| `tests/` | Unit tests (offline; the API is always mocked) |

## Setup
Requires [uv](https://docs.astral.sh/uv/) (Python 3.12) on macOS or Linux. On Apple silicon the embedders use the GPU (MPS).
```
uv sync
cp -n .env.example .env        # then fill in ANTHROPIC_API_KEY and UNPAYWALL_EMAIL
uv run python data/scripts/get_citation_integrity.py    # corpus -> data/raw/ (git-ignored)
uv run pytest                  # offline unit tests; `-m slow` also loads the real HF models
```
If `import vericite` fails on macOS (for example in an iCloud-synced folder), run `chflags -R nohidden .venv` once.

## Spending: nothing paid runs without your approval
Every Claude call goes through `src/vericite/verify/llm.py`, which asks the spend guard (`verify/budget.py`) first. Paid commands are dry runs by default: they print the run_id with the expected and worst-case cost, then stop.
```
uv run python -m vericite.eval.run_experiment pilot              # dry run: prints estimate + run_id
uv run vericite approve pilot-dev-haiku --max-usd 0.60           # you, in your own terminal
uv run python -m vericite.eval.run_experiment pilot --execute    # now it runs
uv run vericite budget                                           # spend this month, open approvals
```
- Approvals expire after 24 h.
- The ledger (`~/.vericite/spend.jsonl`) caps spend at $90 per calendar month.
- Coding agents are blocked from approving runs or reading `.env` (`.claude/hooks/guard.sh`).

## Experiment commands
All runs use the dev split unless `--final` is given. Test-split runs are logged in `results/test_runs.jsonl`.
```
uv run python -m vericite.eval.run_experiment e0                    # majority class (free)
uv run python -m vericite.eval.run_experiment e1                    # retrieval + embedders (free, local)
uv run python -m vericite.eval.run_experiment e2 --arm all          # evidence source (paid)
uv run python -m vericite.eval.run_experiment e3 --subset 100       # Haiku vs Sonnet (paid)
uv run python -m vericite.eval.run_experiment e4 --source results/e3-dev-haiku   # confidence sources (no API; NLI local)
uv run python -m vericite.eval.run_experiment e5                    # re-search loop off vs on (paid; loop_off comes from the cache)
uv run python -m vericite.eval.run_experiment e5 --execute          # once e5-dev-haiku-loopon is approved
uv run python -m vericite.eval.run_experiment a1                    # A1: catch rate per error type (no API)
uv run python -m vericite.eval.run_experiment tau                   # abstention threshold on dev (no API)
uv run python -m vericite.eval.run_experiment compare               # paired run differences, costs, confidence CIs (adds E5 once run)
uv run python -m vericite.eval.run_experiment compare --pairs e5-dev-haiku-loopon,e5-dev-haiku-loopoff --cost-runs --e4-runs --tag e5
uv run python scripts/gen_prompts_doc.py                            # regenerate docs/prompts.md after a prompt change
uv run python scripts/nli_sanity_check.py                           # NLI baseline sanity check (local)
uv run python data/scripts/get_abstracts.py                         # abstracts for the abstract-only arm
uv run python -m vericite.latex.extract main.tex refs.bib --labels-csv labels.csv   # labelling sheet
```
Common options: `--limit N` (smoke run), `--no-batch` (standard API instead of Batch), `--top-k K`.

## Checking a draft (live pipeline)
```
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --details
uv run vericite approve live-planted_errors-haiku --max-usd <worst case from the dry run>   # you
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --execute
```
- The dry run does every free step: citation extraction, deterministic reference resolution (DOI lookup on OpenAlex/Crossref, else title search on OpenAlex/Semantic Scholar with fuzzy title ≥ 90 and the same year), the open-access fetch chain, segmentation, indexing and first-round retrieval. It prints the citation count, the resolution routes (doi / search / needs-agent / unresolved), the coverage split (full text / abstract only / unverifiable) and the expected and worst-case cost of the paid steps (Haiku resolution agent for the entries code could not resolve, evidence checks if `research.enabled`, 10 verifier samples), then the approval command.
- `--execute` runs the paid steps through the spend guard (standard API, several citations at a time) and prints the status counts (not accurate / needs review / irrelevant / accurate), coverage, cost and wall-clock time.
- Output is counts only by default; `--details` adds a per-key table (still no draft text). `--out results.jsonl` writes per-citation records (statements, resolutions, verdicts), only when asked.
- Unpaywall needs `UNPAYWALL_EMAIL` in `.env` (sent only as Unpaywall's `email` parameter); without it the chain starts at PMC. HTTP responses and fetched open-access texts are cached under `~/.vericite/cache/` (local, never redistributed), so a re-run repeats no request.

## The app (Streamlit, round 1)
```
uv run streamlit run app/Home.py      # opens http://localhost:8501
```
1. **New check**: upload a `.tex` and a `.bib`, or a zipped Overleaf project (pick the main `.tex` and the `.bib`; `\input` files are followed). Give a title and pick the model (Haiku default, or Sonnet).
2. **Dry run (free)** runs extraction, resolution, fetching and retrieval and shows the citations, resolution routes, coverage split and the cost estimate with the run_id (`live-<tex name>-<model>-<6 hex of the upload>`, so a changed draft needs a new approval).
3. If the run_id is not approved, the app shows the command to run **in your own terminal** (`uv run vericite approve <run_id> --max-usd <worst>`) and a **Check again** button. The app never approves anything.
4. **Check citations** runs the paid steps with live progress and saves the result to the history. Results: summary metrics, flagged citations first (Not accurate, then Needs review) with evidence, bib entry vs resolved paper and search trace, then **Show all citations**.
- The sidebar lists past checks (newest first); opening one reads SQLite only (no API call). Delete a check from its page, or everything via **Delete all history**.
- History lives in `~/.vericite/history.db` (`history.db` in `configs/base.yaml`; `VERICITE_HISTORY_DB` overrides). Uploaded files are written to a temporary folder for the run and deleted afterwards; only the citing sentences and the results are stored.

Saving a command-line check into the history (it then opens in the app):
```
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --execute --save-history --title "Planted errors (demo)"
uv run python -m vericite.store.history import results.jsonl --title "Planted errors (demo)" --run-id live-planted_errors-haiku   # or import a --out file afterwards
uv run python -m vericite.store.history list          # also: delete <id>, delete-all --yes
```

E5 runs the evidence-check rounds as successive Batch API batches: round 1 for every citation, local re-retrieval with the agent's queries, round 2, then one verifier batch. A run therefore waits for up to three batches in turn. Every check and verifier sample is cached, so an interrupted run resumes without paying twice, and citations whose evidence did not change reuse the loop_off (E2 retrieved) samples.

## Code style
PEP 8, enforced with ruff (`E, W, F, I, N, UP, B` rules; line length 100) and formatted with `ruff format`:
```
uv run ruff check && uv run ruff format --check
```

## Data, privacy and licences
- **Citation-Integrity** (Sarol et al., 2024, *Bioinformatics* 40(7), btae420) is downloaded at a pinned commit and not redistributed.
- **Only open-access full texts are fetched**, and they are cached locally.
- **The thesis files and the history database stay out of git.** The history (`~/.vericite/history.db`) keeps the citing sentences and results only, never the uploaded files; deleting a check also compacts the database file. Checking a draft sends its citing sentences and evidence passages to the Anthropic API, but never the whole draft.
- Course PDFs in `docs/` are kept locally and not committed.
