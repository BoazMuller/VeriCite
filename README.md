# VeriCite

An agentic RAG system that checks whether citations in a LaTeX draft are supported by the cited sources. MA439 (LSE) summative project.

Full design: [docs/VeriCite_project_plan.md](docs/VeriCite_project_plan.md). Assistant instructions: [CLAUDE.md](CLAUDE.md).

## Status
Plan complete (v4.6) and repository scaffolded. Modules are placeholders; next is build step 1 (plan §13).

## Setup
Requires [uv](https://docs.astral.sh/uv/) (it uses Python 3.12).
```
uv sync
cp -n .env.example .env   # then add ANTHROPIC_API_KEY and UNPAYWALL_EMAIL
uv run pytest
```

## Layout
| Path | Contents |
|---|---|
| `src/vericite/` | Pipeline and evaluation code |
| `app/` | Streamlit app |
| `configs/` | Base and per-experiment settings |
| `data/` | Data scripts and demo files |
| `results/` | Per-run config, predictions and metrics |
| `tests/` | Unit tests |

Course PDFs in `docs/` are kept locally and are not committed.

## Commands (free, no API calls)
```
uv run python data/scripts/get_citation_integrity.py          # corpus -> data/raw/ (git-ignored)
uv run python -m vericite.eval.run_experiment e1              # E1 on dev -> results/e1-dev-local/
uv run python -m vericite.eval.run_experiment e1 --final      # E1 on the locked test split (logged)
uv run python -m vericite.latex.extract main.tex refs.bib --labels-csv labels.csv  # A2 labelling sheet
uv run pytest -m slow                                         # tests that load the real HF models
```
