"""Calibration and selective prediction (plan §5 items 9-10, §6.1 M5, M6, M9; Appendix B).

Inputs everywhere: ``confidence`` in [0, 1] (vote share, verbal confidence / 100, or an NLI
softmax) of the predicted label, and ``correct`` (1 if the predicted label equals the gold
label).

Binning: ``bins="unique"`` makes one bin per distinct confidence value, which is natural for
vote shares with N = 10 (0.4, 0.5, ..., 1.0). An integer gives equal-width bins on [0, 1]
(right-open, with 1.0 in the last bin), which suits continuous confidences.

Recalibration (temperature scaling, isotonic regression; D21) is added with E4 (build step 4).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Literal

import numpy as np

Bins = int | Literal["unique"]


def _arrays(confidence: Sequence[float], correct: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(confidence, dtype=float)
    y = np.asarray(correct, dtype=float)
    if c.shape != y.shape or c.ndim != 1:
        raise ValueError("confidence and correct must be 1-D and the same length")
    if c.size and (np.nanmin(c) < 0 or np.nanmax(c) > 1):
        raise ValueError("confidence must lie in [0, 1]")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("correct must be 0/1")
    return c, y


def _bin_ids(c: np.ndarray, bins: Bins) -> tuple[np.ndarray, list[tuple[float, float]]]:
    if bins == "unique":
        values = np.unique(c)
        ids = np.searchsorted(values, c)
        return ids, [(float(v), float(v)) for v in values]
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive int or 'unique'")
    # The small epsilon keeps values such as 0.6 (= 6/10) in the [0.6, 0.7) bin.
    ids = np.clip(np.floor(c * bins + 1e-9).astype(int), 0, bins - 1)
    return ids, [(b / bins, (b + 1) / bins) for b in range(bins)]


def reliability_diagram(
    confidence: Sequence[float], correct: Sequence[float], bins: Bins = "unique"
) -> list[dict[str, float]]:
    """Per non-empty bin: edges, n, mean confidence and accuracy (the reliability-diagram data)."""
    c, y = _arrays(confidence, correct)
    ids, edges = _bin_ids(c, bins)
    out = []
    for b, (lo, hi) in enumerate(edges):
        mask = ids == b
        if mask.any():
            out.append(
                {
                    "lo": lo,
                    "hi": hi,
                    "n": int(mask.sum()),
                    "confidence": float(c[mask].mean()),
                    "accuracy": float(y[mask].mean()),
                }
            )
    return out


def ece(confidence: Sequence[float], correct: Sequence[float], bins: Bins = 10) -> float:
    """Expected calibration error: sum_b (n_b / n) * |acc_b - conf_b|."""
    c, _ = _arrays(confidence, correct)
    if c.size == 0:
        return float("nan")
    return float(
        sum(
            b["n"] / c.size * abs(b["accuracy"] - b["confidence"])
            for b in reliability_diagram(confidence, correct, bins)
        )
    )


def brier(confidence: Sequence[float], correct: Sequence[float]) -> float:
    """(1/n) sum_i (conf_i - 1[correct_i])^2 for the confidence of the predicted label."""
    c, y = _arrays(confidence, correct)
    return float(np.mean((c - y) ** 2)) if c.size else float("nan")


def confidence_histogram(
    confidence: Sequence[float], decimals: int | None = 2
) -> dict[str, object]:
    """Counts per distinct confidence value (rounded to ``decimals``) and how many distinct
    values are in use (M9, the clustering check)."""
    c = np.asarray(confidence, dtype=float)
    if decimals is not None:
        c = np.round(c, decimals)
    counts = Counter(c.tolist())
    return {"n_distinct": len(counts), "counts": dict(sorted(counts.items()))}


def accuracy_at_coverage(
    confidence: Sequence[float], correct: Sequence[float], coverage: float = 0.8
) -> float:
    """Accuracy on the most confident ``coverage`` share of citations (M6).

    Keeps k = round(coverage * n) citations, most confident first. Ties at the cut-off are broken
    at random in expectation: the tied group contributes its mean accuracy for the places it
    fills. This makes the result independent of input order, which matters for discrete
    vote shares where many citations share a value such as 1.0.
    """
    c, y = _arrays(confidence, correct)
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    n = c.size
    if n == 0:
        return float("nan")
    k = max(1, math.floor(coverage * n + 0.5))
    threshold = np.sort(c)[::-1][k - 1]
    above = c > threshold
    tied = c == threshold
    n_above = int(above.sum())
    total = y[above].sum() + (k - n_above) * y[tied].mean()
    return float(total / k)


def risk_coverage_curve(
    confidence: Sequence[float], correct: Sequence[float]
) -> list[dict[str, float]]:
    """Coverage and accuracy when abstaining below each distinct threshold tau (keep conf >= tau),
    from the highest tau to the lowest. Used to choose tau on dev (D10)."""
    c, y = _arrays(confidence, correct)
    out = []
    for tau in np.unique(c)[::-1]:
        keep = c >= tau
        out.append(
            {"tau": float(tau), "coverage": float(keep.mean()), "accuracy": float(y[keep].mean())}
        )
    return out


def calibration_report(
    confidence: Sequence[float], correct: Sequence[float], bins: Bins = 10
) -> dict:
    """M5, M6 and M9 in one JSON-friendly dict."""
    return {
        "n": len(confidence),
        "ece": ece(confidence, correct, bins),
        "brier": brier(confidence, correct),
        "accuracy_at_80_coverage": accuracy_at_coverage(confidence, correct, 0.8),
        "reliability": reliability_diagram(confidence, correct, bins),
        "histogram": confidence_histogram(confidence),
    }
