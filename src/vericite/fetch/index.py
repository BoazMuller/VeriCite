"""Per-document index and disk cache (Appendix A15; D6).

One small index per cited paper: its retrievable sentences, a BM25 object and, per embedder,
an L2-normalised embedding matrix held in memory as NumPy (D6). On disk::

    ~/.vericite/cache/index/<doc slug>/<content hash>/
        passages.json            retrievable passages (pid, text, section)
        bm25-k1<k1>-b<b>.pkl     pickled BM25Retriever
        emb-<embedder slug>.npy  float32 matrix, one row per passage
        timings.json             seconds spent building each part (E1 indexing time)

The cache is keyed by document id + embedder (A15: "per DOI"); the content hash of the
retrievable passages is part of the path so a re-fetched or differently cleaned text never
reuses stale embeddings.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vericite.fetch.segment import is_retrievable
from vericite.retrieval.bm25 import BM25Retriever
from vericite.retrieval.dense import Embedder
from vericite.schemas import Passage, SourceDocument

DEFAULT_CACHE_ROOT = Path("~/.vericite/cache").expanduser()


def slug(text: str, max_len: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_.")
    if len(s) > max_len:
        s = s[: max_len - 9] + "_" + hashlib.sha1(text.encode()).hexdigest()[:8]
    return s or hashlib.sha1(text.encode()).hexdigest()[:16]


def retrievable_passages(doc: SourceDocument, *, drop_backmatter: bool = True) -> list[Passage]:
    return [p for p in doc.passages if is_retrievable(p, drop_backmatter=drop_backmatter)]


def content_hash(passages: Sequence[Passage]) -> str:
    h = hashlib.sha256()
    for p in passages:
        h.update(p.pid.encode())
        h.update(b"\x00")
        h.update(p.text.encode())
        h.update(b"\x01")
    return h.hexdigest()[:16]


@dataclass
class DocumentIndex:
    doc_id: str
    passages: list[Passage]  # retrievable passages only, in document order
    content_hash: str
    bm25: BM25Retriever
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)  # embedder name -> matrix
    timings: dict[str, float] = field(default_factory=dict)  # "bm25" / embedder name -> seconds
    from_cache: dict[str, bool] = field(default_factory=dict)

    @property
    def pids(self) -> list[str]:
        return [p.pid for p in self.passages]

    @property
    def texts(self) -> list[str]:
        return [p.text for p in self.passages]


class IndexCache:
    """Builds per-document indexes and caches them on disk (``root=None`` = memory only)."""

    def __init__(self, root: Path | str | None = DEFAULT_CACHE_ROOT):
        self.root = Path(root).expanduser() / "index" if root is not None else None

    def _dir(self, doc_id: str, chash: str) -> Path | None:
        return self.root / slug(doc_id) / chash if self.root is not None else None

    def build(
        self,
        doc: SourceDocument,
        embedders: Sequence[Embedder] = (),
        *,
        k1: float = 1.5,
        b: float = 0.75,
        drop_backmatter: bool = True,
        use_cache: bool = True,
    ) -> DocumentIndex:
        """Index ``doc`` for BM25 and every embedder. ``use_cache=False`` recomputes everything
        (and refreshes the cache), which is how E1 measures indexing time."""
        passages = retrievable_passages(doc, drop_backmatter=drop_backmatter)
        chash = content_hash(passages)
        d = self._dir(doc.doc_id, chash)
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
            pj = d / "passages.json"
            if not pj.exists():
                pj.write_text(json.dumps([p.model_dump() for p in passages]))
        timings = self._read_timings(d)
        from_cache: dict[str, bool] = {}

        bm25_path = d / f"bm25-k1{k1:g}-b{b:g}.pkl" if d is not None else None
        bm25 = None
        if use_cache and bm25_path is not None and bm25_path.exists():
            try:
                bm25 = pickle.loads(bm25_path.read_bytes())
                from_cache["bm25"] = True
            except (pickle.UnpicklingError, EOFError, AttributeError, ImportError):
                bm25 = None
        if bm25 is None:
            t0 = time.perf_counter()
            bm25 = BM25Retriever([p.text for p in passages], k1=k1, b=b)
            timings["bm25"] = time.perf_counter() - t0
            from_cache["bm25"] = False
            if bm25_path is not None:
                bm25_path.write_bytes(pickle.dumps(bm25))
                self._write_timings(d, timings)

        index = DocumentIndex(doc.doc_id, passages, chash, bm25, {}, timings, from_cache)
        for emb in embedders:
            self.add_embeddings(index, emb, use_cache=use_cache)
        return index

    def add_embeddings(
        self, index: DocumentIndex, embedder: Embedder, *, use_cache: bool = True
    ) -> np.ndarray:
        d = self._dir(index.doc_id, index.content_hash)
        path = d / f"emb-{slug(embedder.name)}.npy" if d is not None else None
        mat = None
        if use_cache and path is not None and path.exists():
            mat = np.load(path)
            if mat.shape[0] != len(index.passages):
                mat = None
            else:
                index.from_cache[embedder.name] = True
        if mat is None:
            t0 = time.perf_counter()
            mat = np.asarray(embedder.encode_passages(index.texts), dtype=np.float32)
            index.timings[embedder.name] = time.perf_counter() - t0
            index.from_cache[embedder.name] = False
            if path is not None:
                np.save(path, mat)
                self._write_timings(d, index.timings)
        index.embeddings[embedder.name] = mat
        return mat

    @staticmethod
    def _read_timings(d: Path | None) -> dict[str, float]:
        if d is None or not (d / "timings.json").exists():
            return {}
        try:
            return json.loads((d / "timings.json").read_text())
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _write_timings(d: Path | None, timings: dict[str, float]) -> None:
        if d is not None:
            (d / "timings.json").write_text(json.dumps(timings, indent=1))
