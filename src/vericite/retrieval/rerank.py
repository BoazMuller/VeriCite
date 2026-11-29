"""Cross-encoder reranking (Appendix A12-A13; plan §5 item 5).

``BAAI/bge-reranker-base`` scores (query, sentence) pairs jointly; that costs one forward pass
per candidate, so only the fused top-20 are reranked. Anything with a ``score(query, texts)``
method works as a reranker, so unit tests use a fake one.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from vericite.retrieval.dense import best_device

DEFAULT_RERANKER = "BAAI/bge-reranker-base"


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray: ...


@functools.cache
def _load_cross_encoder(model_name: str, device: str, max_length: int):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device=device, max_length=max_length)


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
    ):
        self.name = model_name
        self.device = device or best_device()
        self.batch_size = batch_size
        self.max_length = max_length

    @property
    def model(self):
        return _load_cross_encoder(self.name, self.device, self.max_length)

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        out = self.model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return np.asarray(out, dtype=float).reshape(-1)


def rerank(
    reranker: Reranker, query: str, candidates: Sequence[tuple[int, str]], top_k: int | None = None
) -> list[tuple[int, float]]:
    """Reorder (sentence index, text) candidates by cross-encoder score, best first.

    Ties keep the incoming (fused) order.
    """
    if not candidates:
        return []
    s = reranker.score(query, [t for _, t in candidates])
    order = np.lexsort((np.arange(len(s)), -s))
    return [(candidates[i][0], float(s[i])) for i in order[:top_k]]
