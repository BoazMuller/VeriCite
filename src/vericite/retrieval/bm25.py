"""BM25 retrieval (Appendix A8-A10; plan §5 item 2).

score(q, s) = sum_t IDF(t) * f(t, s) (k1 + 1) / [f(t, s) + k1 (1 - b + b |s| / avgdl)]

Tokenisation (A8): lower-case; numbers, decimals, percentages and hyphenated terms stay single
tokens ("0.77", "95%", "covid-19", "hazard-ratio"); English stopwords removed; no stemming.
Parameters (A9): k1 = 1.5, b = 0.75 (the rank_bm25 defaults).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS)

# Order matters: numbers (with decimals / thousands separators / percent) before words.
_TOKEN = re.compile(
    r"[<>≤≥±]?\d+(?:[.,]\d+)*%?"  # 12, 0.77, 1,000, 95%, <0.05
    r"|[^\W_]+(?:[-'’][^\W_]+)*",  # words, incl. hyphenated (covid-19, il-6) and apostrophes
    re.UNICODE,
)


def tokenize(text: str, *, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    tokens = (t.lower() for t in _TOKEN.findall(text))
    return [t for t in tokens if t not in stopwords]


class BM25Retriever:
    """BM25 over one document's sentences (the index is per cited paper, plan §5 item 1)."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        corpus = [tokenize(t) for t in texts]
        # rank_bm25 divides by the mean document length, so an all-empty corpus needs a guard.
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b) if any(corpus) else None

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        if self._bm25 is None or not q:
            return np.zeros(self.n)
        return np.asarray(self._bm25.get_scores(q), dtype=float)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        """Top-k (sentence index, score), best first; ties broken by document order.

        Sentences with score 0 (no query term at all) are not returned.
        """
        s = self.scores(query)
        order = np.lexsort((np.arange(self.n), -s))  # primary: -score; secondary: index
        return [(int(i), float(s[i])) for i in order[:k] if s[i] > 0]
