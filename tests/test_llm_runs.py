"""Pilot / E0 / E2 / E3 / E4 harness on a synthetic corpus with fake models and a fake client."""

import argparse
import json
from collections import Counter

import anthropic
import pytest
from fakes import FakeAnthropic, FakeEmbedder, FakeNLIModel, FakeReranker

from vericite.eval import llm_runs
from vericite.eval.evidence import EvidenceBuilder, make_retriever_factory
from vericite.fetch.index import IndexCache
from vericite.schemas import Instance, Passage, SourceDocument
from vericite.verify.budget import SpendGuard, load_config
from vericite.verify.llm import LLMCache, LLMClient
from vericite.verify.nli import NLIClassifier

A, N, IRR = "ACCURATE", "NOT_ACCURATE", "IRRELEVANT"


def _doc(doc_id: str, n: int, abstract: list[str], results: list[str]) -> SourceDocument:
    ps = [Passage(pid=f"{n}000_0", text=f"# Title {doc_id}")]
    ps += [Passage(pid=f"{n}001_{i}", text=t, section="Abstract") for i, t in enumerate(abstract)]
    ps += [Passage(pid=f"{n}002_{i}", text=t, section="Results") for i, t in enumerate(results)]
    ps += [Passage(pid=f"{n}009_0", text="Smith J. A reference.", section="References")]
    return SourceDocument(doc_id=doc_id, passages=ps, origin="dataset", coverage="full_text")


DOCS = {
    "001_PMC1": _doc(
        "001_PMC1",
        1,
        ["Drug X reduces malaria mortality.", "Children were excluded."],
        [
            "Mortality fell by a third with drug X.",
            "The hazard ratio was 0.77.",
            "Cells grew in medium.",
            "No adverse events were seen.",
        ],
    ),
    "002_PMC2": _doc(
        "002_PMC2",
        2,
        [],
        [
            "Vpx degrades SAMHD1 in macrophages.",
            "HIV-1 lacks Vpx.",
            "Mass spectrometry was used.",
            "Dendritic cells were infected.",
        ],
    ),
    "003_PMC3": _doc(
        "003_PMC3",
        3,
        ["Exercise lowers blood pressure in older adults."],
        ["Systolic pressure dropped 8 mmHg.", "Effects were larger in women.", "Dropout was 12%."],
    ),
}

SPECS = [  # (doc, statement, gold, fine, gold evidence)
    ("001_PMC1", "Drug X cut mortality by a third [<|cit|>].", A, "ACCURATE", ["1002_0"]),
    ("001_PMC1", "The hazard ratio was 0.5 [<|cit|>].", N, "MISQUOTE", ["1002_1"]),
    ("001_PMC1", "Drug X works in children [<|cit|>].", N, "OVERSIMPLIFY", ["1001_1"]),
    ("001_PMC1", "Cats prefer fish (<|cit|>).", IRR, "IRRELEVANT", []),
    ("001_PMC1", "Drug X had no adverse events [<|cit|>].", A, "ACCURATE", ["1002_3"]),
    ("002_PMC2", "Vpx degrades SAMHD1 [<|cit|>].", A, "ACCURATE", ["2002_0"]),
    ("002_PMC2", "HIV-1 encodes Vpx [<|multi_cit|>].", N, "CONTRADICT", ["2002_1"]),
    ("002_PMC2", "Many studies show this [<|cit|>, <|other_cit|>].", N, "ETIQUETTE", ["2002_3"]),
    ("002_PMC2", "Rain falls in Spain [<|cit|>].", IRR, "IRRELEVANT", []),
    ("003_PMC3", "Exercise lowers blood pressure [<|cit|>].", A, "INDIRECT", ["3001_0"]),
    ("003_PMC3", "Systolic pressure dropped 8 mmHg [<|cit|>].", A, "ACCURATE", ["3002_0"]),
    ("003_PMC3", "Dropout was negligible [<|cit|>].", N, "NOT_SUBSTANTIATE", ["3002_2"]),
]


def _instances(prefix: str) -> list[Instance]:
    return [
        Instance(
            iid=f"{doc}/{prefix}_{k}",
            statement=st,
            context=f"Intro sentence. {st} Final sentence.",
            doc_id=doc,
            gold_label=gold,
            gold_fine_label=fine,
            gold_evidence=ev or None,
        )
        for k, (doc, st, gold, fine, ev) in enumerate(SPECS)
    ]


SPLITS = {"train": _instances("tr") * 2, "dev": _instances("dev"), "test": _instances("te")}


def _load(split, allow_test):
    if split == "test" and not allow_test:
        raise PermissionError("locked")
    return SPLITS[split]


def parse(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="experiment", required=True)
    llm_runs.add_subcommands(sub)
    return parser.parse_args(argv)


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = load_config()
    guard = SpendGuard(tmp_path / "ledger", 50.0, cfg["pricing"])
    fake = FakeAnthropic(polls_before_end=0)
    lines: list[str] = []
    nli_model = FakeNLIModel()
    built = {"clients": 0}

    def client(cfg, args):
        built["clients"] += 1
        return LLMClient(
            cfg,
            guard=guard,
            cache=LLMCache(tmp_path / "llm.sqlite"),
            client=env.fake,
            sleep=lambda s: None,
            progress=lambda m: None,
        )

    class Env:
        pass

    env = Env()
    env.tmp, env.guard, env.fake, env.lines, env.nli_model = tmp_path, guard, fake, lines, nli_model
    env.results = tmp_path / "results"
    env.deps = llm_runs.Deps(
        load_instances=_load,
        load_documents=lambda: DOCS,
        retriever_factory=lambda cfg, args: make_retriever_factory(
            cfg, FakeEmbedder("fake/bge-base"), FakeReranker(), IndexCache(None)
        ),
        llm_client=client,
        nli=lambda cfg, args: NLIClassifier(
            "fake/nli",
            model=nli_model,
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        ),
        out=lines.append,
    )

    def run(*argv):
        args = parse([*argv, "--results", str(env.results)])
        return args.fn(args, env.deps)

    env.run = run
    env.text = lambda: "\n".join(lines)
    return env


def _no_sdk(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("SDK client built in a dry run")

    monkeypatch.setattr(anthropic, "Anthropic", boom)


# ------------------------------------------------------------------ subsets


def test_stratified_subset_is_deterministic_and_stratified():
    insts = [i.model_copy(update={"iid": f"{i.iid}#{k}"}) for k in range(5) for i in SPLITS["dev"]]
    sub = llm_runs.stratified_subset(insts, 20, seed=0)
    assert len(sub) == 20
    assert sub == llm_runs.stratified_subset(insts, 20, seed=0)
    assert sub != llm_runs.stratified_subset(insts, 20, seed=1)
    full = Counter(i.gold_label for i in insts)
    got = Counter(i.gold_label for i in sub)
    for lab in full:
        assert abs(got[lab] - 20 * full[lab] / 60) <= 1
    pos = {i.iid: k for k, i in enumerate(insts)}
    positions = [pos[i.iid] for i in sub]
    assert positions == sorted(positions)  # original order kept
    assert llm_runs.stratified_subset(insts[:5], 10) == insts[:5]


# ------------------------------------------------------------------ dry runs


def test_pilot_dry_run_prints_both_estimates_and_builds_nothing(env, monkeypatch):
    env.fake = None
    _no_sdk(monkeypatch)
    assert env.run("pilot") == 0
    out = env.text()
    for run_id in ("pilot-dev-haiku", "pilot-dev-sonnet"):
        assert f"== {run_id} (dry run) ==" in out
        assert f"approve: uv run vericite approve {run_id} --max-usd " in out
    assert "mode batch" in out and "| batch |" in out and "| standard |" in out
    assert "instances 12 x samples 10 = 120 calls (cached 0, to call 120)" in out
    assert not env.results.exists() and not (env.tmp / "llm.sqlite").exists()
    assert not (env.tmp / "ledger").exists()


def test_e2_dry_run_all_arms(env, monkeypatch):
    env.fake = None
    _no_sdk(monkeypatch)
    assert env.run("e2", "--no-batch") == 0
    out = env.text()
    for tag in ("oracle", "retrieved", "fullpaper", "abstract"):
        assert f"== e2-dev-haiku-{tag} (dry run) ==" in out
    assert "mode standard" in out
    assert "oracle fallback to retrieved: 2" in out  # the two IRRELEVANT citations
    assert "excluded (no evidence for this arm): 4" in out  # 002_PMC2 has no abstract
    assert "total: expected" in out and not env.results.exists()


def test_e3_and_final_dry_runs(env, monkeypatch):
    env.fake = None
    _no_sdk(monkeypatch)
    assert env.run("e3", "--model", "sonnet", "--limit", "3") == 0
    assert "== e3-dev-sonnet-smoke3 (dry run) ==" in env.text()
    assert env.run("e2", "--arm", "retrieved", "--final") == 0
    assert "== e2-test-haiku-retrieved-final (dry run) ==" in env.text()
    assert not (env.results / "test_runs.jsonl").exists()  # dry runs are not logged


def test_test_split_refused_without_final(env):
    with pytest.raises(SystemExit):
        env.run("e2", "--split", "test")
    with pytest.raises(SystemExit):
        env.run("pilot", "--final")


# ------------------------------------------------------------------ executed runs


def test_unapproved_execute_sends_nothing(env):
    assert env.run("pilot", "--model", "haiku", "--execute") == 1
    assert "NOT RUN pilot-dev-haiku" in env.text()
    assert "uv run vericite approve pilot-dev-haiku --max-usd" in env.text()
    assert env.fake.batch_requests == [] and env.fake.calls == []
    assert not (env.results / "pilot-dev-haiku").exists()


def test_execute_writes_results_and_e3_haiku_reuses_the_cache(env):
    env.guard.grant("e2-dev-haiku-retrieved", max_usd=1.0)
    assert env.run("e2", "--arm", "retrieved", "--execute") == 0
    out_dir = env.results / "e2-dev-haiku-retrieved"
    for f in ("config.yaml", "predictions.jsonl", "metrics.json", "summary.md"):
        assert (out_dir / f).exists(), f
    rows = [json.loads(x) for x in (out_dir / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and rows[0]["n_samples"] == 10
    assert len(rows[0]["verdict"]["samples"]) == rows[0]["n_valid"]
    assert {"usage", "invalid_pids", "gold_in_evidence", "gold_in_abstract"} <= set(rows[0])
    m = json.loads((out_dir / "metrics.json").read_text())
    assert m["n_instances"] == 12
    assert {
        "macro_f1",
        "catch_rate",
        "no_etiquette",
        "catch_rate_by_fine_label",
        "fine_label_x_error_type",
        "calibration",
    } <= set(m["verdicts"])
    assert m["verdicts"]["no_etiquette"]["n"] == 11
    assert m["llm"]["attempts"]["n_billed_attempts"] == 120
    assert m["llm"]["cost"]["actual_usd_this_run"] > 0
    assert len(env.fake.batch_requests) == 1
    # Same prompts in E3 for Haiku: every sample is a cache hit, no approval needed.
    assert env.run("e3", "--model", "haiku", "--execute") == 0
    assert len(env.fake.batch_requests) == 1
    m3 = json.loads((env.results / "e3-dev-haiku" / "metrics.json").read_text())
    assert m3["llm"]["cache_hits"] == 120 and m3["llm"]["cost"]["actual_usd_this_run"] == 0


def test_oracle_and_abstract_and_pilot_metrics(env):
    for run_id in ("e2-dev-haiku-oracle", "e2-dev-haiku-abstract", "pilot-dev-haiku"):
        env.guard.grant(run_id, max_usd=1.0)
    assert env.run("e2", "--arm", "oracle", "--execute") == 0
    m = json.loads((env.results / "e2-dev-haiku-oracle" / "metrics.json").read_text())
    assert m["oracle"]["n_fallback"] == 2 and m["oracle"]["gold_only"]["n"] == 10
    assert m["oracle"]["gold_only"]["labels_present"] == [A, N]
    assert env.run("e2", "--arm", "abstract_only", "--execute") == 0
    m = json.loads((env.results / "e2-dev-haiku-abstract" / "metrics.json").read_text())
    assert m["n_instances"] == 8 and m["abstract"]["n_missing"] == 4
    assert m["abstract"]["sources"] == {"corpus": 8}
    assert env.run("pilot", "--model", "haiku", "--execute") == 0
    m = json.loads((env.results / "pilot-dev-haiku" / "metrics.json").read_text())
    mva = m["pilot"]["measured_vs_assumed"]
    assert mva["output_tokens"]["measured_mean"] == pytest.approx(400)
    assert mva["thinking_tokens"]["measured_mean"] == pytest.approx(250)
    names = [p["run"] for p in m["pilot"]["projection"]]
    assert names == [r[0] for r in llm_runs.PROJECTED_RUNS["haiku"]]
    assert "Measured vs assumed" in (env.results / "pilot-dev-haiku" / "summary.md").read_text()


def test_full_paper_requests_cache_the_paper(env):
    cfg = load_config()
    builder = EvidenceBuilder(DOCS, None)
    spec = llm_runs.RunSpec(
        "e2",
        "e2-dev-haiku-fullpaper",
        "dev",
        False,
        "haiku",
        "claude-haiku-5-5",
        "full_paper",
        SPLITS["dev"],
        cfg,
    )
    prep = llm_runs.prepare(spec, builder)
    r0 = prep.items[0][2][0]
    assert r0.system[1]["cache_control"] == {"type": "ephemeral"}
    assert "References" not in r0.system[1]["text"] and "Smith J." not in r0.system[1]["text"]
    same_paper = [reqs[0] for inst, _, reqs in prep.items if inst.doc_id == "001_PMC1"]
    assert len({json.dumps(r.system[1]) for r in same_paper}) == 1


# ------------------------------------------------------------------ free experiments


def test_e0_majority_class(env):
    assert env.run("e0") == 0
    m = json.loads((env.results / "e0-dev-local" / "metrics.json").read_text())
    assert m["majority_class"]["label"] == A
    assert m["majority_class"]["classification"]["catch_rate"] == 0.0
    assert m["published"]["macro_f1"] == 0.52
    assert "majority class (ACCURATE)" in (env.results / "e0-dev-local" / "summary.md").read_text()


def test_e4_from_stored_predictions(env):
    env.guard.grant("e2-dev-haiku-retrieved", max_usd=1.0)
    assert env.run("e2", "--arm", "retrieved", "--execute") == 0
    src = env.results / "e2-dev-haiku-retrieved"
    assert env.run("e4", "--source", str(src)) == 0
    out = env.results / "e4-dev-haiku"
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["sources"]) == {
        "verbal_single",
        "vote_n1",
        "vote_n3",
        "vote_n5",
        "vote_n10",
        "verbal_mean",
        "nli",
    }
    assert m["recalibration"].startswith("5-fold")
    s = m["sources"]["vote_n10"]
    assert {"ece_10", "ece_unique", "brier", "acc_at_80", "histogram", "macro_f1"} <= set(s["raw"])
    assert m["sources"]["vote_n1"]["raw"]["histogram"]["n_distinct"] == 1  # N = 1 -> always 1.0
    p = m["paired_single_vs_vote"]
    assert p["a"] == "verbal_single" and p["b"] == "vote_n10"
    assert {"delta_ece_10", "delta_acc_at_80"} <= set(p["raw"])
    assert (src / "nli_logits.json").exists()
    calls = env.nli_model.calls
    assert env.run("e4", "--source", str(src), "--tag", "again") == 0
    assert env.nli_model.calls == calls  # NLI logits served from the run dir cache
    with pytest.raises(SystemExit):
        env.run("e4", "--source", str(src), "--final")
