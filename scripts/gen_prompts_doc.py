"""Write docs/prompts.md from the live prompt code (exact text) plus two real pilot examples."""

import argparse
import json
from pathlib import Path

from vericite.eval import llm_runs
from vericite.eval.evidence import EvidenceBuilder, load_abstracts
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

params = examples[0][1]
schema = params["output_config"]["format"]["schema"]
shown = {k: v for k, v in params.items() if k not in ("system", "messages", "output_config")}

out = []
w = out.append
w("# VeriCite prompts (for the research report)\n")
w(
    f"Generated from `src/vericite/verify/prompts.py` at prompt version **`{prompts.PROMPT_VERSION}`**. "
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
w("## 6. Prompts still to come\n")
w(
    "- **Evidence-check agent** (step 5, re-search loop; E5): added when built (plan §2.5 sketch).\n"
    "- **Reference-resolution agent** (step 2b): added when built.\n"
)
w("## Regenerating this file\n")
w(
    "The generator lives at `scripts/gen_prompts_doc.py`: `uv run python scripts/gen_prompts_doc.py`. "
    "It needs the corpus (`data/scripts/get_citation_integrity.py`) and the local retrieval models.\n"
)
Path("docs/prompts.md").write_text("\n".join(out))
print("wrote docs/prompts.md")
