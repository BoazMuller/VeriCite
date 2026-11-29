"""Retrieval metrics (plan §6.1 M1; Appendix B).

Recall@k = share of citations with at least one gold evidence sentence among the top k
retrieved. Citations without gold evidence (IRRELEVANT, most ETIQUETTE) are skipped by default,
because no retrieval can succeed on them. ``k=None`` scores the whole retrieved list, e.g. the
final (unordered) evidence set after re-search in E5.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np


def hits_at_k(
    retrieved: Sequence[Sequence[str]],
    gold: Sequence[Collection[str] | None],
    k: int | None,
) -> np.ndarray:
    """Per-citation hit indicator (1.0 / 0.0), NaN where there is no gold evidence."""
    if len(retrieved) != len(gold):
        raise ValueError("retrieved and gold must have the same length")
    if k is not None and k < 1:
        raise ValueError("k must be >= 1 or None")
    out = np.full(len(gold), np.nan)
    for i, (r, g) in enumerate(zip(retrieved, gold, strict=True)):
        if g:
            gs = set(g)
            out[i] = float(any(pid in gs for pid in list(r)[:k]))  # [:None] = all
    return out


def recall_at_k(
    retrieved: Sequence[Sequence[str]],
    gold: Sequence[Collection[str] | None],
    k: int | None,
) -> float:
    """count(>= 1 gold sentence in top k) / n, over citations that have gold evidence."""
    h = hits_at_k(retrieved, gold, k)
    h = h[~np.isnan(h)]
    return float(h.mean()) if h.size else float("nan")


def recall_at_ks(
    retrieved: Sequence[Sequence[str]],
    gold: Sequence[Collection[str] | None],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[int, float]:
    return {k: recall_at_k(retrieved, gold, k) for k in ks}
