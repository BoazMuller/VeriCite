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
- All prompt text lives in code (`verify/prompts.py`, later the evidence-check and resolution prompts too). Bump the prompt version on any change and regenerate `docs/prompts.md` (`uv run python scripts/gen_prompts_doc.py`), which is the prompt record for the report.
- After every experiment run or design decision, update `docs/findings.md` (findings with numbers + result paths, decisions with reasons). It is the source for the report and slides; `results/<run_id>/` holds the raw outputs.
- Secrets only in `.env` (never commit). Thesis files and the history DB stay out of git.

## Spending and secrets (hard rules)
- Every paid Anthropic call goes through `src/vericite/verify/llm.py`. Before each request or batch it calls `SpendGuard.authorize(run_id, worst_case_usd)`, and afterwards `SpendGuard.record(...)` (`src/vericite/verify/budget.py`). No other module may import `anthropic`; `tests/test_budget.py` enforces this.
- Paid commands are **dry-run by default**: print the run_id, number of calls, expected and worst-case cost, then stop. Rerun with `--execute` only after the user has approved that run_id in their own terminal (`vericite approve <run_id> --max-usd <X>`). Agents never run the approve command and never write to `~/.vericite/approvals.json` or `spend.jsonl`; a hook in `.claude/` blocks both.
- run_id format: `<experiment>-<split>-<model>[-<tag>]`, e.g. `pilot-dev-haiku`, `e2-test-haiku-final`.
- Budget: the ledger caps spend at $90 per calendar month. The Console hard limit is $100/month and resets on the 1st. Run a cheap pilot before any big run and re-estimate from measured tokens.
- Tests never call the API; mock the client. Never read or print `.env` or `ANTHROPIC_API_KEY`; code loads them with python-dotenv.
- `uv run vericite budget` shows spend and open approvals. Build sessions and prompts: `docs/agent_prompts.md`.

## Build order
Follow plan §13. Start with step 1 (schemas, Citation-Integrity loader, splits). The UI is built in two rounds (D23): a plain working Streamlit UI first, polish only in round 2.
