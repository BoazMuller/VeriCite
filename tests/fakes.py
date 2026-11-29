"""Offline stand-ins for the embedders and reranker (no model downloads in unit tests)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from vericite.retrieval.dense import l2_normalize


def _bow(text: str, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for tok in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    return v


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic, fast, and similar texts score high."""

    def __init__(self, name: str = "fake/bge-small-en-v1.5", dim: int = 64, prefix: str = ""):
        self.name = name
        self.dim = dim
        self.prefix = prefix
        self.passage_calls = 0
        self.query_calls = 0

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        self.passage_calls += 1
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([_bow(t, self.dim) for t in texts]))

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.query_calls += 1
        return l2_normalize(np.stack([_bow(self.prefix + t, self.dim) for t in texts]))


class FakeReranker:
    """Scores by word overlap with the query; records how many pairs it scored."""

    name = "fake/reranker"

    def __init__(self):
        self.pairs = 0

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        self.pairs += len(texts)
        q = set(re.findall(r"\w+", query.lower()))
        return np.array([len(q & set(re.findall(r"\w+", t.lower()))) for t in texts], dtype=float)
