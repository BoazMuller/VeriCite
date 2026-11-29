"""Verifier: evidence-id validation and end-to-end verdicts with the fake client."""

import pytest
from fakes import FakeAnthropic, make_message, sample_payload

from vericite.schemas import Instance, Passage, VerifierSample
from vericite.verify.budget import SpendGuard, Usage, cost_usd, load_config
from vericite.verify.llm import LLMCache, LLMClient
from vericite.verify.verifier import build_requests, make_verdict, parse_sample

CFG = load_config()
INST = Instance(
    iid="d1/c_1",
    statement="Drug X cut mortality by a third [<|cit|>].",
    context="Background. Drug X cut mortality by a third [<|cit|>]. More text.",
    doc_id="d1",
)
EV = [
    Passage(pid="1_0", text="Mortality fell by 33%.", section="Results"),
    Passage(pid="1_4", text="Adults only.", section="Methods"),
]


def test_parse_sample_drops_unknown_ids():
    s = VerifierSample(
        label="ACCURATE",
        evidence_pids=["1_0", "9_9", "1_0", "x"],
        error_type="none",
        rationale="r",
        verbal_confidence=70,
    )
    kept, dropped = parse_sample(s, ["1_0", "1_4"])
    assert kept.evidence_pids == ["1_0"] and dropped == ["9_9", "x"]
    assert kept.label == "ACCURATE" and s.evidence_pids == ["1_0", "9_9", "1_0", "x"]
    assert parse_sample(None, ["1_0"]) == (None, [])


def test_end_to_end_verdict(tmp_path):
    outcomes = [
        make_message(sample_payload("NOT_ACCURATE", ["1_0", "bogus"], 90, "numeric")),
        make_message(sample_payload("NOT_ACCURATE", ["1_4"], 70, "numeric")),
        make_message(sample_payload("ACCURATE", ["1_0"], 60)),
        make_message("broken"),  # sample 3 fails validation three times -> failed sample
        make_message("broken"),
        make_message("broken"),
        make_message(sample_payload("NOT_ACCURATE", [], 50, "overstatement")),
    ]
    guard = SpendGuard(tmp_path / "l", 50.0, CFG["pricing"])
    guard.grant("t-dev-haiku", max_usd=2.0)
    cfg = CFG | {"llm": CFG["llm"] | {"max_concurrency": 1}}
    client = LLMClient(
        cfg,
        guard=guard,
        cache=LLMCache(tmp_path / "c.sqlite"),
        client=FakeAnthropic(outcomes),
        sleep=lambda s: None,
        progress=lambda m: None,
    )
    reqs = build_requests(INST, EV, "claude-haiku-5-5", n=5)
    results = client.run(reqs, "t-dev-haiku", batch=False)
    verdict, info = make_verdict(
        INST, EV, results, model="claude-haiku-5-5", coverage="full_text", query="q"
    )
    assert verdict.label == "NOT_ACCURATE"
    assert verdict.confidence == pytest.approx(3 / 4)
    assert verdict.distribution["ACCURATE"] == pytest.approx(1 / 4)
    assert verdict.verbal_confidence == pytest.approx((90 + 70 + 50) / 300)
    assert len(verdict.samples) == 4 and info["n_valid"] == 4 and info["n_samples"] == 5
    assert info["sample_idx"] == [0, 1, 2, 4]
    assert info["invalid_pids"] == ["bogus"] and info["n_cited_pids"] == 4
    assert info["error_type"] == "numeric"
    assert verdict.samples[0].evidence_pids == ["1_0"]
    assert verdict.trace.rounds == [("q", ["1_0", "1_4"])]
    assert verdict.trace.final_pids == ["1_0", "1_4"]
    one = cost_usd("claude-haiku-5-5", Usage(1200, 400), CFG["pricing"])
    assert verdict.cost_usd == pytest.approx(7 * one)  # 4 valid + 3 billed invalid attempts
    assert [u["sample_idx"] for u in info["usage"]] == [0, 1, 2, 3, 4]
    assert info["usage"][3]["valid"] is False and info["usage"][3]["attempts"] == 3
