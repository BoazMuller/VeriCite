"""NLI baseline: label mapping by name, predictions with a fake model; real model is slow."""

import numpy as np
import pytest
from fakes import FakeNLIModel

from vericite.schemas import Passage
from vericite.verify.nli import (
    NLIClassifier,
    hypothesis_text,
    nli_label_map,
    premise_text,
    softmax,
)


def test_label_map_by_name_in_any_order():
    assert nli_label_map({0: "entailment", 1: "neutral", 2: "contradiction"}) == [
        "ACCURATE",
        "IRRELEVANT",
        "NOT_ACCURATE",
    ]
    assert nli_label_map({"0": "CONTRADICTION", "1": "Entailment", "2": "neutral"}) == [
        "NOT_ACCURATE",
        "ACCURATE",
        "IRRELEVANT",
    ]
    with pytest.raises(ValueError):
        nli_label_map({0: "entailment", 1: "neutral", 2: "maybe"})
    with pytest.raises(ValueError):
        nli_label_map({0: "entailment", 1: "entailment", 2: "neutral"})


def test_premise_and_hypothesis():
    ev = [
        Passage(pid="1", text="Mortality fell\nby 33%.", section="R"),
        Passage(pid="2", text="B."),
    ]
    assert premise_text(ev) == "Mortality fell by 33%. B."
    assert hypothesis_text("Drug X cut mortality [<|cit|>, <|other_cit|>].") == (
        "Drug X cut mortality."
    )


@pytest.mark.parametrize(
    "order",
    [("contradiction", "entailment", "neutral"), ("entailment", "neutral", "contradiction")],
)
def test_predict_maps_columns_whatever_the_model_order(order):
    model = FakeNLIModel(order)
    clf = NLIClassifier("fake/nli", model=model, id2label=dict(enumerate(order)))
    ev_match = [Passage(pid="1", text="drug x cut mortality by a third")]
    ev_other = [Passage(pid="2", text="unrelated sentence about cats")]
    pred = clf.predict(["Drug X cut mortality by a third [<|cit|>]."] * 2, [ev_match, ev_other])
    assert pred.labels == ["ACCURATE", "IRRELEVANT"]
    assert pred.probs.shape == (2, 3) and np.allclose(pred.probs.sum(axis=1), 1)
    assert np.allclose(pred.max_prob, pred.probs.max(axis=1))
    assert pred.columns == nli_label_map(dict(enumerate(order)))
    logits = clf.logits(["a"], ["a"])
    assert logits.shape == (1, 3)
    hot = clf.predict_logits(logits, temperature=0.5)
    assert hot.max_prob[0] > clf.predict_logits(logits).max_prob[0]


def test_softmax_and_empty():
    assert np.allclose(softmax(np.array([[0.0, 0.0]])), 0.5)
    clf = NLIClassifier(
        "fake/nli",
        model=FakeNLIModel(),
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
    )
    assert clf.logits([], []).shape == (0, 3)
    with pytest.raises(ValueError):
        clf.logits(["a"], [])


@pytest.mark.slow
def test_real_deberta_nli():
    clf = NLIClassifier()
    ev = [Passage(pid="1", text="The drug reduced mortality by 30% in adults.")]
    pred = clf.predict(
        ["The drug reduced mortality in adults.", "The drug increased mortality in adults."],
        [ev, ev],
    )
    assert pred.labels[0] == "ACCURATE" and pred.labels[1] == "NOT_ACCURATE"
