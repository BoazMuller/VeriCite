"""Majority vote, vote share, verbal confidence, subsets, status and tau (pipeline step 7)."""

import pytest

from vericite.schemas import SearchTrace, Verdict, VerifierSample
from vericite.verify import aggregate as ag

A, N, IRR = "ACCURATE", "NOT_ACCURATE", "IRRELEVANT"


def s(label, conf=80, et=None):
    return VerifierSample(
        label=label,
        evidence_pids=[],
        error_type=et or ("none" if label == A else "contradiction"),
        rationale="r",
        verbal_confidence=conf,
    )


def test_majority_share_distribution_and_verbal():
    samples = [s(A, 90), s(N, 40), s(A, 70), None, s(IRR, 10)]
    assert ag.majority_vote(samples) == A
    assert ag.vote_share(samples) == pytest.approx(2 / 4)  # the failed sample is excluded
    assert ag.vote_share(samples, N) == pytest.approx(1 / 4)
    assert ag.distribution(samples) == {A: 0.5, N: 0.25, IRR: 0.25}
    assert ag.verbal_mean(samples) == pytest.approx(0.80)
    assert ag.verbal_mean(samples, N) == pytest.approx(0.40)


def test_ties_go_to_the_first_label_in_sample_order():
    assert ag.majority_vote([s(N), s(A), s(A), s(N)]) == N
    assert ag.majority_vote([s(IRR), s(A), s(N)]) == IRR
    assert ag.majority_vote([None, s(A), s(N)]) == A


def test_all_failed():
    assert ag.majority_vote([None, None]) is None
    assert ag.vote_share([None]) == 0.0
    assert ag.distribution([]) == {}
    assert ag.verbal_mean([None]) == 0.0


def test_subsets_and_error_type():
    samples = [s(N, et="numeric"), s(A), s(N, et="overstatement"), s(N, et="numeric"), s(A)]
    assert ag.subset(samples, 1) == samples[:1]
    assert ag.majority_vote(ag.subset(samples, 3)) == N
    assert ag.vote_share(ag.subset(samples, 1)) == 1.0
    assert ag.majority_error_type(samples) == "numeric"
    with pytest.raises(ValueError):
        ag.subset(samples, 0)


def _verdict(label, conf):
    return Verdict(
        iid="x",
        label=label,
        confidence=conf,
        distribution={},
        verbal_confidence=0.0,
        samples=[],
        evidence=[],
        trace=SearchTrace(),
        coverage="full_text",
        model="m",
        effort="medium",
        cost_usd=0.0,
        latency_s=0.0,
    )


def test_status():
    assert ag.status(_verdict(N, 0.9), tau=0.7) == N
    assert ag.status(_verdict(A, 0.6), tau=0.7) == ag.NEEDS_REVIEW
    assert ag.status(_verdict(N, 0.6), tau=0.7) == ag.NEEDS_REVIEW
    assert ag.status(_verdict(A, 0.6), tau=None) == A
    assert ag.status(_verdict(None, 0.0), tau=None) == ag.NEEDS_REVIEW


def test_choose_tau():
    conf = [1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.5, 0.4, 0.3]
    correct = [1, 1, 1, 1, 0, 1, 0, 1, 0, 0]
    assert ag.choose_tau(conf, correct, 0.8) == 0.5  # keep >= 0.5: 8 of 10
    assert ag.choose_tau(conf, correct, 0.2) == 1.0
    assert ag.choose_tau(conf, correct, 1.0) == 0.3
    with pytest.raises(ValueError):
        ag.choose_tau(conf, correct, 0.0)


def test_status_with_the_verbal_confidence_source():
    def verdict(conf, verbal):
        return Verdict.model_construct(label="ACCURATE", confidence=conf, verbal_confidence=verbal)

    sure_vote_unsure_words = verdict(1.0, 0.55)
    assert ag.status(sure_vote_unsure_words, 0.9) == "ACCURATE"
    assert ag.status(sure_vote_unsure_words, 0.628, "verbal_mean") == "NEEDS_REVIEW"
    assert ag.status(verdict(0.6, 0.8), 0.628, "verbal_mean") == "ACCURATE"
    with pytest.raises(ValueError):
        ag.status(sure_vote_unsure_words, 0.9, "logprob")
