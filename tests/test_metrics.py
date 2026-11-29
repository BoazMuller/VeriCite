"""Metrics M1-M11 on small hand-computed examples (plan §6.1, Appendix B)."""

import math
import random

import numpy as np
import pytest

from vericite.data.citation_integrity import FINE_TO_COARSE
from vericite.eval.calibration import (
    accuracy_at_coverage,
    brier,
    calibration_report,
    confidence_histogram,
    ece,
    reliability_diagram,
    risk_coverage_curve,
)
from vericite.eval.cls_metrics import (
    accuracy,
    catch_rate,
    catch_rate_by_fine_label,
    classification_report,
    confusion_matrix,
    crosstab,
    flag_review_metrics,
    macro_f1,
    operational_metrics,
    per_class_prf,
    research_trigger_rate,
)
from vericite.eval.retrieval_metrics import hits_at_k, recall_at_k, recall_at_ks

A, N, IRR = "ACCURATE", "NOT_ACCURATE", "IRRELEVANT"

# ---------------------------------------------------------------------------- M1 recall@k
RETRIEVED = [["a", "b", "c"], ["x", "y", "g2"], ["p", "q"]]
GOLD = [{"b"}, {"g2", "zz"}, set()]  # the third citation has no gold evidence


def test_recall_at_k():
    assert recall_at_k(RETRIEVED, GOLD, 1) == 0.0
    assert recall_at_k(RETRIEVED, GOLD, 2) == 0.5
    assert recall_at_k(RETRIEVED, GOLD, 3) == 1.0
    assert recall_at_k(RETRIEVED, GOLD, None) == 1.0
    assert recall_at_ks(RETRIEVED, GOLD, (1, 2)) == {1: 0.0, 2: 0.5}
    h = hits_at_k(RETRIEVED, GOLD, 2)
    assert h[:2].tolist() == [1.0, 0.0] and math.isnan(h[2])


def test_recall_at_k_validation():
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, GOLD[:2], 1)
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, GOLD, 0)
    assert math.isnan(recall_at_k([["a"]], [None], 1))


# ---------------------------------------------------------------------------- M2-M4
Y_TRUE = [A, A, A, N, N, IRR]
Y_PRED = [A, A, N, N, A, IRR]


def test_confusion_matrix():
    assert confusion_matrix(Y_TRUE, Y_PRED).tolist() == [[2, 1, 0], [1, 1, 0], [0, 0, 1]]


def test_per_class_and_macro_f1():
    prf = per_class_prf(Y_TRUE, Y_PRED)
    assert prf[A]["precision"] == pytest.approx(2 / 3)
    assert prf[A]["recall"] == pytest.approx(2 / 3)
    assert prf[N]["f1"] == pytest.approx(0.5)
    assert prf[IRR] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}
    assert macro_f1(Y_TRUE, Y_PRED) == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)  # 13/18
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)
    assert catch_rate(Y_TRUE, Y_PRED) == 0.5


def test_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = random.Random(1)
    t = [rng.choice([A, N, IRR]) for _ in range(200)]
    p = [rng.choice([A, N, IRR]) for _ in range(200)]
    assert macro_f1(t, p) == pytest.approx(f1_score(t, p, average="macro"))


def test_missing_and_never_predicted_labels():
    # None counts as wrong for recall, not towards any precision.
    prf = per_class_prf([A, A, N], [A, None, A])
    assert prf[A]["recall"] == 0.5 and prf[A]["precision"] == 0.5
    assert prf[N]["precision"] == 0.0 and prf[N]["f1"] == 0.0  # never predicted
    assert prf[IRR]["support"] == 0 and prf[IRR]["f1"] == 0.0
    assert math.isnan(catch_rate([A], [A]))
    with pytest.raises(ValueError):
        confusion_matrix(["BAD"], [A])


def test_classification_report():
    r = classification_report(Y_TRUE, Y_PRED)
    assert r["n"] == 6 and r["confusion_matrix"][0] == [2, 1, 0]
    assert r["macro_f1"] == pytest.approx(13 / 18)


# ---------------------------------------------------------------------------- M10
def test_catch_rate_by_fine_label():
    fine = ["ACCURATE", "INDIRECT", "OVERSIMPLIFY", "MISQUOTE", "MISQUOTE", "IRRELEVANT"]
    pred = [A, N, N, A, N, IRR]
    r = catch_rate_by_fine_label(fine, pred, FINE_TO_COARSE)
    assert r["OVERSIMPLIFY"]["correct_rate"] == 1.0
    assert r["MISQUOTE"] == {
        "coarse": N,
        "n": 2,
        "prevalence": 2 / 6,
        "correct_rate": 0.5,
        "flag_rate": 0.5,
    }
    assert r["INDIRECT"]["correct_rate"] == 0.0 and r["INDIRECT"]["flag_rate"] == 1.0
    assert r["IRRELEVANT"]["flag_rate"] == 0.0
    assert list(r)[:2] == ["ACCURATE", "INDIRECT"]  # grouped by coarse class


def test_crosstab():
    t = crosstab(["MISQUOTE", "MISQUOTE", "CONTRADICT"], ["numeric", "numeric", "other"])
    assert t == {"CONTRADICT": {"other": 1}, "MISQUOTE": {"numeric": 2}}


# ---------------------------------------------------------------------------- M11
def test_flag_review_metrics():
    flagged = [True, True, False, False, True, False, True]
    hand = ["problem", "supported", "problem", "supported", "cant_tell", "supported", "problem"]
    m = flag_review_metrics(flagged, hand, minutes_per_check=2.0)
    assert (m["tp"], m["fp_false_alarms"], m["fn_misses"], m["tn"]) == (2, 1, 1, 2)
    assert m["n"] == 7 and m["n_cant_tell"] == 1 and m["n_flagged"] == 4
    assert m["flag_precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["review_load"] == pytest.approx(4 / 7)
    assert m["no_review_share"] == pytest.approx(3 / 7)
    assert m["time_saved_min"] == 6.0
    assert flag_review_metrics([False], ["supported"])["time_saved_min"] is None
    assert math.isnan(flag_review_metrics([False], ["supported"])["flag_precision"])
    with pytest.raises(ValueError):
        flag_review_metrics([True], ["maybe"])


# ---------------------------------------------------------------------------- M7, M8
def test_operational_and_trigger_rate():
    m = operational_metrics([0.01, 0.02, 0.03], [1.0, 5.0, 3.0])
    assert m["cost_per_citation_usd"] == pytest.approx(0.02)
    assert m["cost_per_50_citation_draft_usd"] == pytest.approx(1.0)
    assert m["total_cost_usd"] == pytest.approx(0.06)
    assert m["median_latency_s"] == 3.0
    r = research_trigger_rate([0, 1, 2, 0])
    assert r == {"n": 4, "trigger_rate": 0.5, "mean_extra_rounds": 0.75}
    assert math.isnan(research_trigger_rate([])["trigger_rate"])


# ---------------------------------------------------------------------------- M5, M6, M9
CONF = [1.0, 1.0, 0.9, 0.9, 0.6, 0.6, 0.6, 0.5]
CORRECT = [1, 1, 1, 0, 1, 0, 0, 1]


def test_reliability_diagram_unique_bins():
    bins = reliability_diagram(CONF, CORRECT, "unique")
    assert [(b["lo"], b["n"]) for b in bins] == [(0.5, 1), (0.6, 3), (0.9, 2), (1.0, 2)]
    assert bins[1]["accuracy"] == pytest.approx(1 / 3)


def test_ece():
    # unique bins: (1*0.5 + 3*|1/3-0.6| + 2*0.4 + 2*0) / 8 = 2.1/8
    assert ece(CONF, CORRECT, "unique") == pytest.approx(0.2625)
    # 10 equal bins: 0.9 and 1.0 share the last bin (conf 0.95, acc 0.75): same total here.
    assert ece(CONF, CORRECT, 10) == pytest.approx(0.2625)
    # an example where the binning matters
    assert ece([0.95, 1.0], [1, 0], 10) == pytest.approx(0.475)
    assert ece([0.95, 1.0], [1, 0], "unique") == pytest.approx(0.525)
    assert ece([0.6, 0.6], [1, 0], 10) == pytest.approx(0.1)  # 0.6 lands in [0.6, 0.7)
    assert ece([1.0, 1.0], [1, 1]) == 0.0


def test_brier():
    # (0 + 0 + 0.01 + 0.81 + 0.16 + 0.36 + 0.36 + 0.25) / 8
    assert brier(CONF, CORRECT) == pytest.approx(1.95 / 8)


def test_accuracy_at_coverage_with_ties():
    # k=4: two 1.0s (both right) + 2 places from the tied 0.9 group (mean 0.5) -> 3/4
    assert accuracy_at_coverage(CONF, CORRECT, 0.5) == pytest.approx(0.75)
    # k=6: four above 0.6 (3 right) + 2 places from the tied 0.6 group (mean 1/3)
    assert accuracy_at_coverage(CONF, CORRECT, 0.75) == pytest.approx((3 + 2 / 3) / 6)
    assert accuracy_at_coverage(CONF, CORRECT, 1.0) == pytest.approx(5 / 8)
    order = list(range(8))
    random.Random(0).shuffle(order)
    shuffled = accuracy_at_coverage([CONF[i] for i in order], [CORRECT[i] for i in order], 0.75)
    assert shuffled == pytest.approx((3 + 2 / 3) / 6)
    with pytest.raises(ValueError):
        accuracy_at_coverage(CONF, CORRECT, 0.0)


def test_risk_coverage_curve():
    curve = risk_coverage_curve(CONF, CORRECT)
    assert [c["tau"] for c in curve] == [1.0, 0.9, 0.6, 0.5]
    assert curve[1]["coverage"] == 0.5 and curve[1]["accuracy"] == 0.75
    assert curve[2]["accuracy"] == pytest.approx(4 / 7)


def test_confidence_histogram():
    h = confidence_histogram(CONF)
    assert h["n_distinct"] == 4 and h["counts"] == {0.5: 1, 0.6: 3, 0.9: 2, 1.0: 2}
    assert confidence_histogram([0.851, 0.849], decimals=2)["n_distinct"] == 1


def test_calibration_validation_and_report():
    with pytest.raises(ValueError):
        ece([1.2], [1])
    with pytest.raises(ValueError):
        ece([0.5], [2])
    with pytest.raises(ValueError):
        ece([0.5, 0.5], [1])
    r = calibration_report(CONF, CORRECT, bins="unique")
    assert r["ece"] == pytest.approx(0.2625) and r["histogram"]["n_distinct"] == 4
    assert np.isnan(brier([], []))
