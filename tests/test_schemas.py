"""Pydantic models of plan §2.4."""

import json

import pytest
from pydantic import ValidationError

from vericite.schemas import (
    LABELS,
    Instance,
    Passage,
    SearchTrace,
    SourceDocument,
    Verdict,
    VerifierSample,
)


def sample(**kw) -> VerifierSample:
    base = {
        "label": "ACCURATE",
        "evidence_pids": ["p1"],
        "error_type": "none",
        "rationale": "ok",
        "verbal_confidence": 90,
    }
    return VerifierSample(**(base | kw))


def test_verifier_sample_validation():
    assert sample().verbal_confidence == 90
    for bad in (-1, 101):
        with pytest.raises(ValidationError):
            sample(verbal_confidence=bad)
    with pytest.raises(ValidationError):
        sample(label="SUPPORTED")
    with pytest.raises(ValidationError):
        sample(error_type="typo")


def test_verifier_sample_json_schema_has_no_numeric_range():
    # Structured outputs may reject numeric constraints; the range is checked by a validator.
    schema = json.dumps(VerifierSample.model_json_schema())
    assert "minimum" not in schema and "maximum" not in schema
    assert set(VerifierSample.model_json_schema()["properties"]["label"]["enum"]) == set(LABELS)


def test_instance_has_fine_label_and_defaults():
    inst = Instance(iid="x", statement="s")
    assert inst.gold_fine_label is None and inst.bib is None and inst.gold_evidence is None


def test_source_document_literals():
    SourceDocument(doc_id="d", passages=[], origin="dataset", coverage="full_text")
    with pytest.raises(ValidationError):
        SourceDocument(doc_id="d", passages=[], origin="web", coverage="full_text")


def test_verdict_round_trip():
    v = Verdict(
        iid="x",
        label="ACCURATE",
        confidence=0.9,
        distribution={"ACCURATE": 0.9},
        verbal_confidence=88.5,
        samples=[sample()],
        evidence=[Passage(pid="p1", text="t")],
        trace=SearchTrace(rounds=[("q", ["p1"])], final_pids=["p1"]),
        coverage="full_text",
        model="claude-haiku-5-5",
        effort="medium",
        cost_usd=0.001,
        latency_s=1.2,
    )
    again = Verdict.model_validate_json(v.model_dump_json())
    assert again == v and again.trace.rounds == [("q", ["p1"])]
