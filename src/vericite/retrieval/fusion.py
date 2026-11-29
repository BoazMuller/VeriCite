"""Reciprocal rank fusion (Appendix A11; plan §5 item 4; Cormack et al., 2009).

RRF(s) = sum_r 1 / (k + rank_r(s)), ranks starting at 1, k = 60. Rank-based, so BM25 scores
and cosine similarities never need to be put on a common scale.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """Fuse ranked lists (best first) into one list of (item, score), best first.

    Ties are broken by first appearance (earliest list, then earliest position), so the result
    is deterministic. Duplicate items within one list count only at their best rank.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, tuple[int, int]] = {}
    for li, ranking in enumerate(rankings):
        seen_here: set[Hashable] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen_here:
                continue
            seen_here.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, (li, rank))
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
