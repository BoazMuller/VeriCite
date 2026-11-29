# VeriCite

Agentic RAG tool that checks whether citations in a LaTeX draft (`.tex` + `.bib`) are supported by the cited sources. Solo summative project for MA439 (LSE).

## Source of truth
- `docs/VeriCite_project_plan.md` (v4.6) defines scope, architecture (§2), design decisions (§3), experiments E0–E5 and analyses A1–A2 (§6), repo layout (§2.6), engineering rules (§2.7), RAG settings (Appendix A) and build order (§13). Read the relevant section before implementing anything and do not deviate from decisions D1–D23 without asking.
- `docs/Project handout.pdf` is the assignment brief; `docs/Examples of Past Group Project Proposals...pdf` are reference examples.

## Rules
- Follow the repo layout in plan §2.6 (`src/vericite/...`, `app/`, `configs/`, `results/`, `tests/`).
- Claude models: `claude-haiku-5-5` and `claude-sonnet-5-5`, effort fixed at `medium`; never set temperature/top_p/top_k; use structured outputs, not forced tool choice.
- Cache every LLM call; draw 10 samples once; log token usage and cost.
- Tune on dev only; test split behind a `--final` flag.
- Secrets only in `.env` (never commit). Thesis files and the history DB stay out of git.

## Build order
Follow plan §13. Start with step 1 (schemas, Citation-Integrity loader, splits). The UI is built in two rounds (D23): a plain working Streamlit UI first, polish only in round 2.
