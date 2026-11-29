"""Verdict-quality, error-type, practical and operational metrics (plan §6.1; Appendix B).

M2 macro-F1 · M3 catch rate (recall of NOT_ACCURATE) · M4 confusion matrix ·
M7 cost per 50-citation draft and median latency · M8 re-search trigger rate ·
M10 catch rate per fine-grained error type · M11 flag precision, false alarms, misses,
review load and time saved.

Predictions outside the label set (e.g. ``None`` for a failed call) count as wrong for recall
and do not count towards any label's precision.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Hashable, Mapping, Sequence

import numpy as np

from vericite.schemas import LABELS

NOT_ACCURATE = "NOT_ACCURATE"


def _check_lengths(*seqs: Sequence) -> None:
    if len({len(s) for s in seqs}) > 1:
        raise ValueError("inputs must have the same length")


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str | None], labels: Sequence[str] = LABELS
) -> np.ndarray:
    """counts[i, j] = number of citations with true label labels[i] predicted as labels[j]."""
    _check_lengths(y_true, y_pred)
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        if t not in idx:
            raise ValueError(f"unknown true label {t!r}")
        if p in idx:
            m[idx[t], idx[p]] += 1
    return m


def per_class_prf(
    y_true: Sequence[str], y_pred: Sequence[str | None], labels: Sequence[str] = LABELS
) -> dict[str, dict[str, float]]:
    """Precision, recall, F1 and support per label (0.0 when undefined, as in scikit-learn)."""
    _check_lengths(y_true, y_pred)
    out = {}
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred, strict=True))
        n_pred = sum(p == lab for p in y_pred)
        n_true = sum(t == lab for t in y_true)
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_true if n_true else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": n_true}
    return out


def macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str | None], labels: Sequence[str] = LABELS
) -> float:
    """mean(F1_ACC, F1_NOT, F1_IRR), each label counted equally."""
    prf = per_class_prf(y_true, y_pred, labels)
    return float(np.mean([prf[lab]["f1"] for lab in labels]))


def accuracy(y_true: Sequence[str], y_pred: Sequence[str | None]) -> float:
    _check_lengths(y_true, y_pred)
    return (
        float(np.mean([t == p for t, p in zip(y_true, y_pred, strict=True)]))
        if y_true
        else float("nan")
    )


def catch_rate(y_true: Sequence[str], y_pred: Sequence[str | None]) -> float:
    """Recall of NOT_ACCURATE (M3). NaN if there are no NOT_ACCURATE citations."""
    _check_lengths(y_true, y_pred)
    pos = [p for t, p in zip(y_true, y_pred, strict=True) if t == NOT_ACCURATE]
    return float(np.mean([p == NOT_ACCURATE for p in pos])) if pos else float("nan")


def classification_report(
    y_true: Sequence[str], y_pred: Sequence[str | None], labels: Sequence[str] = LABELS
) -> dict:
    """M2-M4 in one JSON-friendly dict."""
    return {
        "n": len(y_true),
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "accuracy": accuracy(y_true, y_pred),
        "catch_rate": catch_rate(y_true, y_pred),
        "per_class": per_class_prf(y_true, y_pred, labels),
        "labels": list(labels),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels).tolist(),
    }


# --------------------------------------------------------------------------------------------
# M10: per fine-grained error type (analysis A1)
# --------------------------------------------------------------------------------------------


def catch_rate_by_fine_label(
    fine_true: Sequence[str],
    y_pred: Sequence[str | None],
    fine_to_coarse: Mapping[str, str],
    flag_labels: Collection = (NOT_ACCURATE,),
) -> dict[str, dict[str, float]]:
    """For each gold fine label: n, prevalence, the share predicted as its gold coarse class
    (``correct_rate``) and the share predicted as a flag label (``flag_rate``).

    For the error types that map to NOT_ACCURATE (CONTRADICT, NOT_SUBSTANTIATE, OVERSIMPLIFY,
    MISQUOTE, ETIQUETTE) both equal the catch rate. For INDIRECT, ``correct_rate`` is the share
    kept as ACCURATE ("reported as their coarse class", plan §6.2 A1).
    """
    _check_lengths(fine_true, y_pred)
    n_total = len(fine_true)
    out = {}
    for fine in sorted(set(fine_true), key=lambda f: (fine_to_coarse[f], f)):
        preds = [p for f, p in zip(fine_true, y_pred, strict=True) if f == fine]
        coarse = fine_to_coarse[fine]
        out[fine] = {
            "coarse": coarse,
            "n": len(preds),
            "prevalence": len(preds) / n_total,
            "correct_rate": float(np.mean([p == coarse for p in preds])),
            "flag_rate": float(np.mean([p in flag_labels for p in preds])),
        }
    return out


def crosstab(a: Sequence[Hashable], b: Sequence[Hashable]) -> dict[Hashable, dict[Hashable, int]]:
    """Counts of (a, b) pairs as a nested dict, e.g. gold fine label x verifier error_type."""
    _check_lengths(a, b)
    out: dict[Hashable, dict[Hashable, int]] = {}
    for (x, y), n in sorted(
        Counter(zip(a, b, strict=True)).items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))
    ):
        out.setdefault(x, {})[y] = n
    return out


# --------------------------------------------------------------------------------------------
# M11: practical evaluation on a hand-labelled paper (analysis A2)
# --------------------------------------------------------------------------------------------

HAND_LABELS = ("supported", "problem", "cant_tell")


def flag_review_metrics(
    flagged: Sequence[bool],
    hand_labels: Sequence[str],
    minutes_per_check: float | None = None,
) -> dict[str, float | int | None]:
    """2x2 of tool flag (Not accurate or needs review) vs hand label (plan §4.2, M11).

    ``hand_labels`` are "supported", "problem" or "cant_tell". "cant_tell" citations are left
    out of the 2x2 (counted in ``n_cant_tell``) but stay in the review load, which is the share
    of *all* citations flagged. Time saved = unflagged citations x minutes per manual check;
    misses (FN) are reported next to it and never netted out.
    """
    _check_lengths(flagged, hand_labels)
    bad = set(hand_labels) - set(HAND_LABELS)
    if bad:
        raise ValueError(f"unknown hand labels {bad}; use {HAND_LABELS}")
    pairs = [(bool(f), h) for f, h in zip(flagged, hand_labels, strict=True) if h != "cant_tell"]
    tp = sum(f and h == "problem" for f, h in pairs)
    fp = sum(f and h == "supported" for f, h in pairs)
    fn = sum((not f) and h == "problem" for f, h in pairs)
    tn = sum((not f) and h == "supported" for f, h in pairs)
    n = len(flagged)
    n_flagged = sum(bool(f) for f in flagged)
    return {
        "n": n,
        "n_cant_tell": n - len(pairs),
        "tp": tp,
        "fp_false_alarms": fp,
        "fn_misses": fn,
        "tn": tn,
        "flag_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "n_flagged": n_flagged,
        "review_load": n_flagged / n if n else float("nan"),
        "no_review_share": 1 - n_flagged / n if n else float("nan"),
        "time_saved_min": (n - n_flagged) * minutes_per_check
        if minutes_per_check is not None
        else None,
    }


# --------------------------------------------------------------------------------------------
# M7, M8: operational and agent behaviour
# --------------------------------------------------------------------------------------------


def operational_metrics(
    cost_usd: Sequence[float], latency_s: Sequence[float], draft_size: int = 50
) -> dict[str, float]:
    """M7: mean cost per citation x draft_size, and median / p90 latency per citation."""
    _check_lengths(cost_usd, latency_s)
    c = np.asarray(cost_usd, dtype=float)
    lat = np.asarray(latency_s, dtype=float)
    return {
        "n": int(c.size),
        "total_cost_usd": float(c.sum()),
        "cost_per_citation_usd": float(c.mean()),
        f"cost_per_{draft_size}_citation_draft_usd": float(c.mean() * draft_size),
        "median_latency_s": float(np.median(lat)),
        "p90_latency_s": float(np.percentile(lat, 90)),
    }


def research_trigger_rate(extra_rounds: Sequence[int]) -> dict[str, float]:
    """M8: share of citations where the evidence check asked for at least one extra round,
    and the mean number of extra rounds (0-2)."""
    r = np.asarray(extra_rounds, dtype=float)
    if r.size == 0:
        return {"n": 0, "trigger_rate": float("nan"), "mean_extra_rounds": float("nan")}
    return {
        "n": int(r.size),
        "trigger_rate": float((r > 0).mean()),
        "mean_extra_rounds": float(r.mean()),
    }
