"""Majority vote, confidence and abstention (pipeline step 7; D9, D10).

Samples are passed in sample order; ``None`` marks a failed sample (no valid output after the
retries), which is excluded from every statistic. Confidences are on [0, 1]: vote share, and
verbal confidence divided by 100.

Ties in the vote go to the tied label that appears first in sample order. The samples are
exchangeable draws, so this is an unbiased, reproducible random tie-break.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from vericite.eval.calibration import risk_coverage_curve
from vericite.schemas import LABELS, Verdict, VerifierSample

NEEDS_REVIEW = "NEEDS_REVIEW"
STATUSES = ("NOT_ACCURATE", NEEDS_REVIEW, "IRRELEVANT", "ACCURATE")  # UI order: flagged first

Samples = Sequence[VerifierSample | None]


def valid(samples: Samples) -> list[VerifierSample]:
    return [s for s in samples if s is not None]


def _first_most_common(values: Sequence[str]) -> str | None:
    if not values:
        return None
    counts = Counter(values)
    top = max(counts.values())
    return next(v for v in values if counts[v] == top)


def majority_vote(samples: Samples) -> str | None:
    """Most frequent label among the valid samples (None if there are none)."""
    return _first_most_common([s.label for s in valid(samples)])


def distribution(samples: Samples) -> dict[str, float]:
    """Share of the valid samples per label (all three labels, summing to 1; empty if none)."""
    v = valid(samples)
    if not v:
        return {}
    counts = Counter(s.label for s in v)
    return {lab: counts.get(lab, 0) / len(v) for lab in LABELS}


def vote_share(samples: Samples, label: str | None = None) -> float:
    """Share of the valid samples that vote for ``label`` (default: the majority label)."""
    v = valid(samples)
    label = label if label is not None else majority_vote(samples)
    if not v or label is None:
        return 0.0
    return sum(s.label == label for s in v) / len(v)


def verbal_mean(samples: Samples, label: str | None = None) -> float:
    """Mean verbal confidence / 100 of the valid samples that agree with ``label``
    (default: the majority label); 0.0 if there are none."""
    label = label if label is not None else majority_vote(samples)
    agree = [s.verbal_confidence for s in valid(samples) if s.label == label]
    return sum(agree) / (100 * len(agree)) if agree else 0.0


def majority_error_type(samples: Samples, label: str | None = None) -> str | None:
    """Most frequent error_type among the samples that agree with the majority label."""
    label = label if label is not None else majority_vote(samples)
    return _first_most_common([s.error_type for s in valid(samples) if s.label == label])


def subset(samples: Samples, n: int) -> list[VerifierSample | None]:
    """The first ``n`` samples (E4: N = 1/3/5 are subsets of the 10 drawn once)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return list(samples[:n])


CONFIDENCE_SOURCES = ("vote_share", "verbal_mean")


def status(verdict: Verdict, tau: float | None, source: str = "vote_share") -> str:
    """NOT_ACCURATE / NEEDS_REVIEW / IRRELEVANT / ACCURATE.

    A verdict whose confidence is below ``tau`` (or that has no label) needs review, whatever
    its label; ``tau=None`` means no abstention. ``source`` picks the confidence: the vote share
    (D9) or the mean verbal confidence of the agreeing samples (the final tool, E4/F21).
    """
    if source not in CONFIDENCE_SOURCES:
        raise ValueError(f"unknown confidence source {source!r}")
    if verdict.label is None:
        return NEEDS_REVIEW
    conf = verdict.verbal_confidence if source == "verbal_mean" else verdict.confidence
    if tau is not None and (conf is None or conf < tau):
        return NEEDS_REVIEW
    return verdict.label


def choose_tau(
    confidence: Sequence[float], correct: Sequence[float], target_coverage: float = 0.8
) -> float:
    """The highest threshold whose coverage (share kept, confidence >= tau) reaches the target,
    from the dev risk-coverage curve (D10)."""
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1]")
    curve = risk_coverage_curve(confidence, correct)
    if not curve:
        raise ValueError("no data to choose tau from")
    for point in curve:  # highest tau first, coverage increasing
        if point["coverage"] >= target_coverage - 1e-12:
            return point["tau"]
    return curve[-1]["tau"]
