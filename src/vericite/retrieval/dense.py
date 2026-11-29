"""Dense retrieval with local embedders (Appendix A5-A7, A16; plan §5 item 3; D5).

* Embedders (D5): all-MiniLM-L6-v2, bge-small/base/large-en-v1.5, run locally through
  sentence-transformers. Apple MPS is used when available, otherwise CPU (A16).
* bge query instruction (A5): queries, not passages, are prefixed with
  "Represent this sentence for searching relevant passages: " for bge models; no prefix for MiniLM.
* L2-normalised vectors; similarity = dot product = cosine (A6).
* Max sequence length 256 for MiniLM, 512 for bge (A7). Batch size 64 (A16).

Anything with ``name``, ``encode_passages`` and ``encode_queries`` works as an embedder, so
unit tests use a tiny fake one and never download a model.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

EMBEDDERS: tuple[str, ...] = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
)


class Embedder(Protocol):
    name: str

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def is_bge(model_name: str) -> bool:
    return "bge-" in model_name.lower() and "reranker" not in model_name.lower()


def short_name(model_name: str) -> str:
    """Short embedder name, e.g. 'BAAI/bge-small-en-v1.5' -> 'bge-small'.

    'sentence-transformers/all-MiniLM-L6-v2' -> 'minilm'.
    """
    base = model_name.split("/")[-1].lower()
    m = re.match(r"bge-(small|base|large)", base)
    if m:
        return f"bge-{m.group(1)}"
    if "minilm" in base:
        return "minilm"
    return re.sub(r"[^a-z0-9]+", "-", base).strip("-")


def default_max_seq_length(model_name: str) -> int:
    return 512 if is_bge(model_name) else 256


@functools.cache
def best_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:  # pragma: no cover - torch missing
        return "cpu"
    return "cpu"


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


@functools.cache
def _load_sentence_transformer(model_name: str, device: str, max_seq_length: int):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    return model


class SentenceTransformerEmbedder:
    """A sentence-transformers bi-encoder with the A5-A7 conventions."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str | None = None,
        batch_size: int = 64,
        query_instruction: str | None = BGE_QUERY_INSTRUCTION,
        use_query_instruction: bool = True,
        max_seq_length: int | None = None,
    ):
        self.model_name = model_name
        self.name = model_name  # cache key; the instruction only affects queries
        self.device = device or best_device()
        self.batch_size = batch_size
        self.query_prefix = (
            query_instruction if (use_query_instruction and is_bge(model_name)) else ""
        ) or ""
        self.max_seq_length = max_seq_length or default_max_seq_length(model_name)

    @property
    def model(self):
        return _load_sentence_transformer(self.model_name, self.device, self.max_seq_length)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = self.model.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype=np.float32)
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize(vecs)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])


def dense_search(
    query_vec: np.ndarray, passage_matrix: np.ndarray, k: int = 20
) -> list[tuple[int, float]]:
    """Top-k (sentence index, cosine), best first; ties broken by document order."""
    if passage_matrix.shape[0] == 0:
        return []
    sims = passage_matrix @ np.asarray(query_vec, dtype=np.float32).reshape(-1)
    order = np.lexsort((np.arange(len(sims)), -sims))
    return [(int(i), float(sims[i])) for i in order[:k]]
