"""Scoped retrieval within one cited paper (pipeline step 4; D7; Appendix A10-A14).

BM25 top-20 + dense top-20 -> RRF (k = 60) -> fused top-20 -> bge-reranker-base -> top-5,
each returned with its +-1 neighbour window, in document order (A14).

Every method returns a ranked list of indices into ``index.passages`` (best first), so E1 can
score each stage separately:

* ``bm25``          BM25 top-``candidates``
* ``dense``         dense top-``candidates``
* ``hybrid``        RRF of the two lists (up to 2 x candidates items)
* ``hybrid_rerank`` cross-encoder over the fused top-``candidates``
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vericite.fetch.index import DocumentIndex
from vericite.fetch.segment import window_text
from vericite.retrieval.dense import Embedder, dense_search
from vericite.retrieval.fusion import rrf
from vericite.retrieval.rerank import Reranker, rerank
from vericite.schemas import Passage

METHODS: tuple[str, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class RetrievalSettings:
    candidates: int = 20  # A10
    rrf_k: int = 60  # A11
    top_k: int = 5  # A13
    neighbour_window: int = 1  # A3

    @classmethod
    def from_config(cls, cfg: dict) -> RetrievalSettings:
        return cls(
            candidates=cfg.get("candidates_per_retriever", 20),
            rrf_k=cfg.get("rrf_k", 60),
            top_k=cfg.get("top_k", 5),
            neighbour_window=cfg.get("neighbour_window", 1),
        )


class ScopedRetriever:
    def __init__(
        self,
        index: DocumentIndex,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        settings: RetrievalSettings | None = None,
    ):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.s = settings or RetrievalSettings()

    # -- stages -------------------------------------------------------------------------------

    def bm25(self, query: str) -> list[int]:
        return [i for i, _ in self.index.bm25.search(query, self.s.candidates)]

    def dense(self, query: str, query_vec: np.ndarray | None = None) -> list[int]:
        if self.embedder is None:
            raise ValueError("dense retrieval needs an embedder")
        if query_vec is None:
            query_vec = self.embedder.encode_queries([query])[0]
        mat = self.index.embeddings.get(self.embedder.name)
        if mat is None:
            raise ValueError(f"index has no embeddings for {self.embedder.name}")
        return [i for i, _ in dense_search(query_vec, mat, self.s.candidates)]

    def hybrid(
        self,
        query: str,
        query_vec: np.ndarray | None = None,
        *,
        bm25_ranked: Sequence[int] | None = None,
        dense_ranked: Sequence[int] | None = None,
    ) -> list[int]:
        b = list(bm25_ranked) if bm25_ranked is not None else self.bm25(query)
        d = list(dense_ranked) if dense_ranked is not None else self.dense(query, query_vec)
        return [int(i) for i, _ in rrf([b, d], k=self.s.rrf_k)]

    def hybrid_rerank(
        self,
        query: str,
        query_vec: np.ndarray | None = None,
        *,
        fused: Sequence[int] | None = None,
    ) -> list[int]:
        if self.reranker is None:
            raise ValueError("hybrid_rerank needs a reranker")
        fused = list(fused) if fused is not None else self.hybrid(query, query_vec)
        cands = [(i, self.index.passages[i].text) for i in fused[: self.s.candidates]]
        return [i for i, _ in rerank(self.reranker, query, cands)]

    def ranked(self, query: str, method: str = "hybrid_rerank") -> list[int]:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        return getattr(self, method)(query)

    # -- evidence for the prompt (A13, A14) -----------------------------------------------------

    def evidence(self, query: str, method: str = "hybrid_rerank") -> list[Passage]:
        top = self.ranked(query, method)[: self.s.top_k]
        return evidence_passages(self.index.passages, top, self.s.neighbour_window)


def evidence_passages(
    passages: Sequence[Passage], top: Sequence[int], window: int = 1
) -> list[Passage]:
    """Top passages in document order (A14), each text widened to its +-window neighbours (A3).

    The pid stays the retrieved sentence's id, so the verifier cites retrieved sentences.
    """
    return [
        Passage(
            pid=passages[i].pid, text=window_text(passages, i, window), section=passages[i].section
        )
        for i in sorted(set(top))
    ]
