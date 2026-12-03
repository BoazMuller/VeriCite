# VeriCite

VeriCite is an agentic RAG tool that checks whether the citations in a LaTeX draft (`.tex` + `.bib`) are supported by the papers they cite. For each citing sentence it:
1. finds the cited paper and fetches a legal open-access copy, falling back to the abstract;
2. retrieves the relevant passages from that paper only;
3. lets an evidence-check agent search the paper again if the evidence is thin;
4. has Claude judge the citation as **Accurate / Not accurate / Irrelevant**, with evidence and a confidence score from 10 samples.

Low-confidence citations are flagged for human review. MA439 (LSE) summative project; full design in [docs/VeriCite_project_plan.md](docs/VeriCite_project_plan.md), prompts in [docs/prompts.md](docs/prompts.md).

## Setup
Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (`.python-version`) on macOS or Linux. Dependencies are pinned in `uv.lock`; the models are pinned in `configs/base.yaml` (`claude-haiku-5-5`, `claude-sonnet-5-5`, effort `medium`; `BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`). On Apple silicon the embedders use the GPU (MPS).
```
uv sync --frozen
cp -n .env.example .env        # then fill in ANTHROPIC_API_KEY and UNPAYWALL_EMAIL
```
If `import vericite` fails on macOS (for example in an iCloud-synced folder), run `chflags -R nohidden .venv` once.

## Data
[Citation-Integrity](https://github.com/ScienceNLP-Lab/Citation-Integrity) (Sarol et al., 2024, MIT licence) is downloaded by script at a pinned commit and not redistributed. Details: [data/README.md](data/README.md).
```
uv run python data/scripts/get_citation_integrity.py   # corpus -> data/raw/ (git-ignored), with sha256 hashes
uv run python data/scripts/make_splits.py              # rewrites data/splits.json (committed: instance ids only)
uv run python data/scripts/get_abstracts.py            # rewrites data/abstracts.json (abstract-only arm)
```
The demo draft `data/demo/planted_errors.{tex,bib}` cites 14 open-access papers and has three planted errors; [data/demo/README.md](data/demo/README.md) is the answer key.

## The app (Streamlit)
```
uv run streamlit run app/Home.py      # opens http://localhost:8501
```
Upload a `.tex` and a `.bib` (or a zipped Overleaf project), get a free quote, approve the run_id in your own terminal (see below), then **Check citations**. Results show one card per flagged citation with the evidence, the votes, the confidence and the source coverage. References without a readable full text can be given your own legally obtained PDF before the quote. Checks are saved in a local SQLite history (`~/.vericite/history.db`); only the citing sentences and the results are stored, never the uploaded files.

## Spending: nothing paid runs without your approval
Every Claude call goes through `src/vericite/verify/llm.py`, which asks the spend guard (`verify/budget.py`) first. Paid commands are **dry runs by default**: they print the run_id with the expected and worst-case cost, then stop. You approve that run_id in your own terminal, then rerun with `--execute`.
```
uv run vericite approve <run_id> --max-usd <X>   # interactive; you type the run_id to confirm
uv run vericite budget                           # spend this month, open approvals
```
Approvals expire after 24 h. The ledger (`~/.vericite/spend.jsonl`) caps spend at $90 per calendar month. Coding agents are blocked from approving runs or reading `.env` (`.claude/hooks/guard.sh`).

## Checking a draft from the command line
```
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --details   # free dry run
uv run vericite approve live-planted_errors-haiku --max-usd <worst case from the dry run>                                             # you
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --execute
```
The dry run does every free step (extraction, reference resolution, the open-access fetch chain Unpaywall → PMC → arXiv → OA link → abstract, indexing, first-round retrieval) and prints the coverage and the cost of the paid steps. Output is counts only; `--details` adds a per-reference table, `--out results.jsonl` writes per-citation records, `--save-history` puts the check into the app's history, and `--pdf KEY=path.pdf` adds your own PDF. HTTP responses and fetched texts are cached locally under `~/.vericite/cache/`.

## Experiments
All commands are `uv run python -m vericite.eval.run_experiment <cmd>`. Runs use the dev split; the test split is locked behind `--final`, and every test run is logged in `results/test_runs.jsonl`. Paid runs (pilot, E2, E3, E5) are dry runs until approved and rerun with `--execute`. Each run writes `results/<run_id>/`.

| Experiment | Dev command → run_id | Test command → run_id |
|---|---|---|
| E0 majority class (free) | `e0` → `e0-dev-local` | `e0 --final` → `e0-test-local-final` |
| E1 retrieval + embedders (free, local) | `e1` → `e1-dev-local`; `e1 --split train` → `e1-train-local` | `e1 --final` → `e1-test-local-final` |
| Pilot (paid) | `pilot` → `pilot-dev-{haiku,sonnet}` | – |
| E2 evidence source (paid) | `e2 --arm all` → `e2-dev-haiku-{oracle,retrieved,fullpaper,abstract}` | `e2 --arm all --final` → `e2-test-haiku-{…}-final` (full paper on a stratified n = 300) |
| E3 Haiku vs Sonnet (paid) | `e3` → `e3-dev-{haiku,sonnet}` | `e3 --final` → `e3-test-{haiku,sonnet}-final` |
| E4 confidence sources (no API; NLI local) | `e4 --source results/e3-dev-haiku` → `e4-dev-haiku` (same for sonnet) | `e4 --source results/e3-test-haiku-final --calib results/e3-dev-haiku --final` → `e4-test-haiku-final` (same for sonnet) |
| E5 re-search loop off vs on (paid) | `e5` → `e5-dev-haiku-{loopoff,loopon}` | `e5 --final` → `e5-test-haiku-{loopoff,loopon}-final` |
| A1 catch rate per error type (no API) | `a1` → `a1-dev` | see below → `a1-test` |
| Abstention threshold τ (no API, dev only) | `tau` → `tau-dev-haiku` | – |
| Paired comparisons, costs (no API) | `compare` → `compare-dev` | see below → `compare-test` |

A1 and the comparisons on test name their source runs:
```
uv run python -m vericite.eval.run_experiment a1 --final --runs \
  "e2-test-haiku-oracle-final=Haiku oracle" "e2-test-haiku-retrieved-final=Haiku retrieved" \
  "e2-test-haiku-fullpaper-final=Haiku full paper" "e2-test-haiku-abstract-final=Haiku abstract" \
  "e3-test-sonnet-final=Sonnet retrieved"
uv run python -m vericite.eval.run_experiment compare --final --pairs \
  "e2-test-haiku-oracle-final,e2-test-haiku-retrieved-final,retrieval loss (oracle - retrieved)" \
  "e2-test-haiku-fullpaper-final,e2-test-haiku-retrieved-final,full paper - retrieved" \
  "e2-test-haiku-retrieved-final,e2-test-haiku-abstract-final,paywall cost (retrieved - abstract)" \
  "e3-test-sonnet-final,e3-test-haiku-final,Sonnet - Haiku (retrieved)" \
  "e5-test-haiku-loopon-final,e5-test-haiku-loopoff-final,re-search gain (loop on - loop off)" \
  --cost-runs e2-test-haiku-oracle-final e2-test-haiku-retrieved-final e2-test-haiku-fullpaper-final \
              e2-test-haiku-abstract-final e3-test-sonnet-final e5-test-haiku-loopon-final \
  --e4-runs e4-test-haiku-final e4-test-sonnet-final
```
Other scripts (no API): `scripts/e1_paired.py results/e1-train-local` (paired R@5 of the retrieval variants, `paired_r5.*`), `scripts/nli_sanity_check.py` (`results/nli-check-dev/`), `scripts/gen_prompts_doc.py` (regenerates `docs/prompts.md`). Common options: `--limit N` (smoke run), `--no-batch` (standard API instead of Batch), `--top-k K`.

**A2 (the author's own paper)** is scored by `scripts/a2_score.py` against blind hand labels. Its inputs (the draft, the labels and the per-citation runs in `data/thesis/`) are private and not in the repository, so only the counts in `results/a2-thesis/` are included.

The LLM cache (`~/.vericite/llm_cache.sqlite`) is not shipped, so re-running a paid experiment costs money again; every sample, its token usage and cost are already in the run's `predictions.jsonl`.

## Results
`results/<run_id>/` holds, per run, `config.yaml` (the full merged config, git SHA, instance ids), `predictions.jsonl` (per citation: all 10 samples with labels, rationales and verbal confidences, the evidence passages and search trace, token usage and cost per sample), `metrics.json` (machine-readable metrics with bootstrap CIs) and `summary.md`. Re-analyses (`a1-*`, `tau-*`, `compare-*`, `a2-thesis`) have no predictions. `results/dev_summary.md` brings the dev results together, `results/logs/` keeps the console output of the runs and `results/live-planted_errors-haiku.jsonl` is the demo check.

## Figures
```
uv run python scripts/make_figures.py   # reads results/, writes report/figures/*.pdf and *.png (no API)
```

## Tests and code style
```
uv run pytest -q                                   # offline unit tests; the API is always mocked
uv run pytest -m slow                              # also loads the real Hugging Face models
uv run ruff check . && uv run ruff format --check .
```
Tests cover the metrics, bootstrap and calibration, RRF, aggregation and τ, evidence-id validation, LaTeX/BibTeX extraction, the re-search loop cap, the spend guard (including that no module other than `verify/llm.py` imports `anthropic`), the live pipeline and the app service. PEP 8 via ruff (`E, W, F, I, N, UP, B`; line length 100).

## Repository layout
The tool and the experiments share one core pipeline, so what is evaluated is what the app runs. Experiment code imports the tool, never the reverse.

| Path | Role |
|---|---|
| `src/vericite/latex/` | Step 1: citing sentences and bib entries |
| `src/vericite/resolve/` | Step 2: match bib entries to papers (code first, Haiku agent fallback) |
| `src/vericite/fetch/` | Step 3: open-access fetch chain, text extraction, segmentation, per-paper index |
| `src/vericite/retrieval/` | Step 4: BM25, dense, RRF, reranker, scoped to one paper |
| `src/vericite/research/` | Step 5: evidence-check agent (re-search loop) |
| `src/vericite/verify/` | Steps 6–7: prompts, LLM client, spend guard, verifier, aggregation, NLI baseline |
| `src/vericite/graph.py`, `store/`, `app_service.py`, `app/` | Live pipeline (LangGraph) and CLI, SQLite history, app service, Streamlit app |
| `src/vericite/data/`, `eval/`, `analysis/` | Experiments: Citation-Integrity loader and splits, runners and metrics, A1 / τ / comparisons |
| `configs/` | `base.yaml` (tool defaults, models, pricing, budget) and `experiments/` (one file per experiment) |
| `data/` | Download scripts, `splits.json`, `abstracts.json`, `demo/` |
| `scripts/` | Figures, A2 scoring, prompt record, sanity checks |
| `results/` | One folder per run (see above) |
| `tests/` | Offline unit tests |

## Data, privacy and licences
- **Citation-Integrity** (Sarol et al., 2024, *Bioinformatics* 40(7), btae420) is downloaded at a pinned commit, not redistributed. Run outputs contain its citing statements and short evidence excerpts from the cited open-access papers.
- **Only open-access full texts are fetched**; they are cached locally and never committed.
- **The author's thesis files and the history database are excluded from the repository** (`.gitignore`) for privacy. Checking a draft sends its citing sentences and evidence passages to the Anthropic API, never the whole draft.
- Secrets live only in `.env` (git-ignored); `.env.example` lists the variables. Course PDFs in `docs/` are not committed.
