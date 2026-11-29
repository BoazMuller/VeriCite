"""Write docs/prompts.md from the live prompt code (exact text) plus real dev examples: two
verifier prompts (pilot subset) and an evidence-check round (and, once E5 has run, a real
round-2 check with the agent's answers, read from the LLM cache)."""

import argparse
import json
import sqlite3
from pathlib import Path

from vericite.eval import llm_runs
from vericite.eval.evidence import EvidenceBuilder, load_abstracts
from vericite.research.evidence_check import (
    ResearchSettings,
    ScopedSearcher,
    check_request,
    start,
)
from vericite.verify import prompts

deps = llm_runs.Deps()
cfg = llm_runs._cfg(argparse.Namespace(config=None), "pilot")
dev = deps.load_instances("dev", False)
insts = llm_runs.stratified_subset(dev, int(cfg.get("n_instances", 50)), int(cfg.get("seed", 0)))
builder = EvidenceBuilder(
    deps.load_documents(),
    llm_runs._default_retrievers(cfg, argparse.Namespace(cache_root=None, top_k=None)),
    abstracts=load_abstracts(cfg.get("abstracts")),
)
spec = llm_runs.RunSpec(
    "pilot",
    "pilot-dev-haiku",
    "dev",
    False,
    "haiku",
    cfg["models"]["haiku"],
    "retrieved",
    insts,
    cfg,
)

examples, seen = [], set()
for inst in insts:
    if inst.gold_label in seen or inst.gold_label == "IRRELEVANT":
        continue
    seen.add(inst.gold_label)
    spec.instances = [inst]
    req = llm_runs.prepare(spec, builder).requests[0]
    examples.append((inst, req.params()))
    if len(examples) == 2:
        break

# Evidence check, round 1: the first pilot citation whose retrieved evidence missed the gold.
settings = ResearchSettings.from_config(cfg)
check_example = None
for inst in insts:
    ev = builder.build(inst, "retrieved")
    if ev.flags.get("gold_in_evidence") is False:
        order = ScopedSearcher(builder.retriever_for(inst)).order
        state = start(inst, ev.query, ev.passages, order, settings)
        check_example = (inst, check_request(state, cfg["models"]["haiku"], settings))
        break


def e5_round2_example(results_dir: Path, cache_db: str):
    """(iid, round-2 user message, both check answers) from a finished E5 loop_on run."""
    pred = results_dir / "e5-dev-haiku-loopon" / "predictions.jsonl"
    db = Path(cache_db).expanduser()
    if not pred.exists() or not db.exists():
        return None
    con = sqlite3.connect(db)
    for line in pred.read_text().splitlines():
        row = json.loads(line)
        checks = row["research"]["checks"]
        if len(checks) == 2 and checks[1]["prompt_hash"]:
            got = con.execute(
                "SELECT request_json FROM prompts WHERE prompt_hash=?", (checks[1]["prompt_hash"],)
            ).fetchone()
            if got:
                user = json.loads(got[0])["messages"][0]["content"]
                answers = [{k: c[k] for k in ("sufficient", "missing", "query")} for c in checks]
                return row["iid"], row["gold_label"], user, answers
    return None


round2 = e5_round2_example(
    Path("results"), cfg["llm"].get("cache_db", "~/.vericite/llm_cache.sqlite")
)

params = examples[0][1]
schema = params["output_config"]["format"]["schema"]
shown = {k: v for k, v in params.items() if k not in ("system", "messages", "output_config")}

out = []
w = out.append
w("# VeriCite prompts (for the research report)\n")
w(
    f"Generated from `src/vericite/verify/prompts.py` at prompt versions **`{prompts.PROMPT_VERSION}`** "
    f"(verifier) and **`{prompts.EVIDENCE_CHECK_VERSION}`** (evidence-check agent). "
    "Do not edit by hand. To regenerate after a prompt change, run the generator script described "
    "at the end. Every run records its prompt version in `results/<run_id>/config.yaml`, so "
    "each reported number can be traced to the exact prompt text.\n"
)
w("## 1. Prompting setup\n")
w("| Aspect | Choice | Why |\n|---|---|---|")
w(
    "| Task framing | Zero-shot classification with label definitions from the Citation-Integrity "
    "annotation guidelines (Sarol et al., 2024, §2.2), mapped to 3 classes as in their §2.5.3 | "
    "Same label semantics as the gold data; no few-shot examples, so no leakage from the dev/test "
    "splits |"
)
w(
    "| Structure | Fixed **system prompt** (role, rules, markers, label definitions, output fields) + "
    "per-citation **user message** (statement, context, evidence) | The system prompt is identical "
    "for every call, so only the citation varies between experiment arms |"
)
w(
    '| Grounding | "Judge ONLY against the evidence passages"; no outside knowledge; does not '
    "judge truth in the world | The tool checks *support by the cited source*, not factual truth "
    "(plan §1.3) |"
)
w(
    "| Prompt-injection guard | Statement, context and evidence are declared untrusted data; "
    "delimiters `<<< >>>`; structured output; cited ids validated against the given evidence | "
    "Plan §8 risk: injected instructions in cited papers |"
)
w(
    "| Citation markers | `<|cit|>` (the checked citation), `<|multi_cit|>` (checked citation inside "
    "a multi-cite), `<|other_cit|>` (another work) | The corpus format; the live LaTeX extractor "
    "produces the same markers, so experiments and tool see identical inputs |"
)
w("| Context | Citing sentence ±1 sentence | Same as the live tool (plan §1.2, §4.1) |")
w(
    "| Evidence | Top-5 passages (sentence ±1 neighbour) from scoped hybrid retrieval + reranker, in "
    "document order, each as `id [section]: text` (plan Appendix A13–A14). Oracle arm: gold "
    "sentences; full-paper arm: the whole paper in a cached system block; abstract arm: the "
    "abstract | Document order reads naturally; ids allow evidence citation without quoting |"
)
w(
    "| Output | Structured outputs (JSON schema from the Pydantic model, enforced by the API): label, "
    "evidence ids, error type, ≤ 60-word rationale, verbal confidence 0–100 | Parseable, "
    "validated, no free-text parsing; verbal confidence feeds E4 |"
)
w(
    "| Reasoning | Adaptive thinking (model default) at effort `medium` for every call | Held fixed "
    "so model size is the only variable in E3 (plan D4) |"
)
w(
    "| Sampling | API default sampling; **temperature/top_p/top_k never set** (rejected on these "
    "models); the identical request is sent **N = 10** times; majority vote = label, vote share = "
    "confidence; ties broken by sample order | Self-consistency as a Monte Carlo estimate of "
    "p(label | input) (plan §5.7, D9). Evidence is fixed before sampling, so all 10 samples "
    "estimate the same distribution |"
)
w(
    "| Caching and versioning | Every sample cached by (model, effort, prompt hash, sample index); "
    "the prompt hash includes the prompt version | No result is paid for twice; prompt edits on "
    "dev invalidate the cache cleanly |"
)
w("")
w("## 2. System prompt (verbatim)\n")
w("```text\n" + prompts.VERIFIER_SYSTEM + "\n```\n")
w("## 3. User message template\n")
w(
    "```text\nStatement: <<<{statement}>>>\n\nContext: <<<{citing sentence ±1 sentence}>>>\n\n"
    + prompts.EVIDENCE_HEADER.replace("{n}", "{n}")
    + "\n{pid} [{section}]: {passage text}\n...\n\n"
    + prompts.FOOTER
    + "\n```\n"
)
w(
    "Full-paper arm: the paper goes in a second system block (`cache_control: ephemeral`) headed "
    f'"{prompts.FULL_PAPER_HEADER}", and the user message says "{prompts.EVIDENCE_IN_SYSTEM}". '
    "Passages without a section heading (short-format papers) are labelled `main text`.\n"
)
w("## 4. Request parameters (everything sent besides the messages)\n")
w("```json\n" + json.dumps(shown, indent=2) + "\n```\n")
w(
    '`output_config` = `{"effort": "medium", "format": {"type": "json_schema", "schema": '
    "<below>}}`. No `thinking`, `temperature`, `top_p`, `top_k` or `tool_choice` parameter is sent.\n"
)
w("Output schema:\n")
w("```json\n" + json.dumps(schema, indent=2) + "\n```\n")
w("## 5. Two real examples (Citation-Integrity dev split, pilot subset)\n")
for inst, p in examples:
    w(f"### `{inst.iid}`: gold {inst.gold_label} ({inst.gold_fine_label})\n")
    w("```text\n" + p["messages"][0]["content"] + "\n```\n")
w("## 6. Evidence-check agent (step 5, re-search loop; E5)\n")
w("| Aspect | Choice | Why |\n|---|---|---|")
w(
    "| Role | Decides whether the evidence gathered so far is enough to judge the citation; if "
    "not, says what is missing and writes one keyword query for the same paper. It does not "
    "judge the citation | Separating *gather* from *judge* keeps the 10 verifier samples "
    "identical, so the vote share still estimates uncertainty about one input (plan §2.2) |"
)
w(
    "| Model and reasoning | Same model and effort (`medium`) as the verifier in that run; "
    "adaptive thinking; one call per round (sample index 0), cached like every call | Plan "
    "§2.3, D8 |"
)
w(
    "| Loop | First retrieval with the citing sentence; a check before each extra search; at most "
    f"{settings.max_extra_rounds} extra searches (so at most {settings.max_extra_rounds} checks "
    "and 3 retrievals); after the last search the verifier runs without another check | "
    "Bounded cost (plan §5 item 6); a third check could not change anything |"
)
w(
    f"| Evidence | Merged and deduplicated by id, capped at {settings.max_passages} passages "
    "(earlier passages kept first, then the new round's passages by rank), shown in document "
    "order in the same `id [section]: text` format as the verifier | Plan §2.2 step 5, D8 |"
)
w(
    "| Inputs | Statement, context trimmed to ±1 sentence (as for the verifier), the searches run "
    "so far, the round number and the evidence | The earlier queries let the agent avoid "
    "repeating a failed search |"
)
w(
    "| Prompt-injection guard | Statement, context, queries and passages declared untrusted; "
    "`<<< >>>` delimiters; structured output; the query only searches the same paper | Plan §8 |"
)
w(
    "| Output | Structured outputs: `sufficient` (bool), `missing` (one sentence or null), "
    "`query` (3-10 keywords or null). Insufficient without a query, or a failed call, stops "
    "the loop | Parseable; every stop has a recorded reason |"
)
w("")
w("### 6.1 System prompt (verbatim)\n")
w("```text\n" + prompts.EVIDENCE_CHECK_SYSTEM + "\n```\n")
w("### 6.2 User message template\n")
w(
    "```text\nStatement: <<<{statement}>>>\n\nContext: <<<{citing sentence ±1 sentence}>>>\n\n"
    + prompts.CHECK_ROUND.replace("{r}", "{round}").replace("{n}", "{max rounds}")
    + "\n\n"
    + prompts.CHECK_SEARCHES
    + "\n1. <<<{citing sentence query}>>>\n2. <<<{agent query of round 1}>>>\n\n"
    + prompts.CHECK_EVIDENCE_HEADER
    + "\n{pid} [{section}]: {passage text}\n...\n\n"
    + prompts.CHECK_FOOTER
    + "\n```\n"
)
chk_schema = (
    check_example[1].params()["output_config"]["format"]["schema"] if check_example else None
)
if chk_schema:
    w("Output schema:\n")
    w("```json\n" + json.dumps(chk_schema, indent=2) + "\n```\n")
w("### 6.3 A real round (Citation-Integrity dev split, pilot subset)\n")
if check_example:
    inst, req = check_example
    w(
        f"Round 1 for `{inst.iid}` (gold {inst.gold_label}, {inst.gold_fine_label}), a citation "
        "whose first retrieval missed every gold evidence sentence:\n"
    )
    w("```text\n" + req.user + "\n```\n")
if round2:
    iid, gold, user, answers = round2
    w(f"Round 2 from the E5 run (`results/e5-dev-haiku-loopon`), `{iid}` (gold {gold}):\n")
    w("```text\n" + user + "\n```\n")
    w("The agent's answers in rounds 1 and 2:\n")
    w("```json\n" + json.dumps(answers, indent=2) + "\n```\n")
else:
    w(
        "A real round-2 prompt with the agent's answers is added here once the E5 loop_on run "
        "exists (the generator reads it from the LLM cache).\n"
    )
w("## 7. Prompts still to come\n")
w("- **Reference-resolution agent** (step 2b): added when built.\n")
w("## Regenerating this file\n")
w(
    "The generator lives at `scripts/gen_prompts_doc.py`: `uv run python scripts/gen_prompts_doc.py`. "
    "It needs the corpus (`data/scripts/get_citation_integrity.py`) and the local retrieval models.\n"
)
Path("docs/prompts.md").write_text("\n".join(out))
print("wrote docs/prompts.md")
