"""Evidence arms for the verifier experiments (E2 and friends; plan §6.2).

* ``retrieved``     ScopedRetriever(bge-base, bge-reranker-base).evidence(build_query(...)):
                    hybrid + rerank top-k, each sentence widened to +-1 neighbour, document order.
* ``oracle``        the gold evidence sentences widened to +-1 (``evidence_passages`` over
                    ``doc.passages``). Citations without usable gold evidence (all IRRELEVANT ones
                    and a few others) fall back to the retrieved evidence, flagged
                    ``oracle_fallback``.
* ``full_paper``    every retrievable passage of the paper (headings and back matter dropped),
                    one sentence per line, for the long-context arm.
* ``abstract_only`` the corpus Abstract passages, else ``data/abstracts.json``, else the citation
                    is excluded and counted as missing.

Every arm also reports whether a gold evidence sentence is among the evidence pids and whether
one lies in the (corpus-marked) abstract.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vericite.data.citation_integrity import ABSTRACT, abstract_pids
from vericite.fetch.index import IndexCache, retrievable_passages
from vericite.retrieval.pipeline import RetrievalSettings, ScopedRetriever, evidence_passages
from vericite.retrieval.query import build_query
from vericite.schemas import Instance, Passage, SourceDocument

ARMS: tuple[str, ...] = ("oracle", "retrieved", "full_paper", "abstract_only")
ARM_TAGS = {
    "oracle": "oracle",
    "retrieved": "retrieved",
    "full_paper": "fullpaper",
    "abstract_only": "abstract",
}

RetrieverFactory = Callable[[SourceDocument], ScopedRetriever]


@dataclass
class Evidence:
    passages: list[Passage] | None  # None = no evidence for this arm (citation excluded)
    query: str = ""
    flags: dict[str, Any] = field(default_factory=dict)


def load_abstracts(path: Path | str | None) -> dict[str, dict]:
    """``data/abstracts.json`` -> {doc_id: entry}; empty if the file does not exist yet."""
    if path is None or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text()).get("abstracts", {})


def default_retriever_factory(cfg: Mapping[str, Any], *, cache_root: str | None = None):
    """bge-base + bge-reranker-base on the best device (models load on first use)."""
    from vericite.retrieval.dense import BGE_QUERY_INSTRUCTION, SentenceTransformerEmbedder
    from vericite.retrieval.rerank import CrossEncoderReranker

    rcfg = cfg.get("retrieval", {})
    embedder = SentenceTransformerEmbedder(
        rcfg.get("embedder", "BAAI/bge-base-en-v1.5"),
        query_instruction=rcfg.get("bge_query_instruction", BGE_QUERY_INSTRUCTION),
    )
    reranker = CrossEncoderReranker(rcfg.get("reranker", "BAAI/bge-reranker-base"))
    return make_retriever_factory(
        cfg, embedder, reranker, IndexCache(cache_root or "~/.vericite/cache")
    )


def make_retriever_factory(
    cfg: Mapping[str, Any], embedder: Any, reranker: Any, cache: IndexCache
) -> RetrieverFactory:
    """Factory building one ScopedRetriever per document (indexes are reused across calls)."""
    rcfg = cfg.get("retrieval", {})
    settings = RetrievalSettings.from_config(rcfg)
    bm25 = rcfg.get("bm25", {})
    built: dict[str, ScopedRetriever] = {}

    def factory(doc: SourceDocument) -> ScopedRetriever:
        if doc.doc_id not in built:
            index = cache.build(
                doc,
                [embedder],
                k1=bm25.get("k1", 1.5),
                b=bm25.get("b", 0.75),
                drop_backmatter=True,
                use_cache=True,
            )
            built[doc.doc_id] = ScopedRetriever(index, embedder, reranker, settings)
        return built[doc.doc_id]

    return factory


class EvidenceBuilder:
    def __init__(
        self,
        docs: Mapping[str, SourceDocument],
        retriever_factory: RetrieverFactory | None = None,
        *,
        abstracts: Mapping[str, dict] | None = None,
        top_k: int | None = None,
        window: int = 1,
    ):
        self.docs = docs
        self._factory = retriever_factory
        self.abstracts = dict(abstracts or {})
        self.top_k = top_k
        self.window = window
        self._memo: dict[tuple[str, str], Evidence] = {}

    def _retriever(self, doc: SourceDocument) -> ScopedRetriever:
        if self._factory is None:
            raise ValueError("this arm needs a retriever factory")
        r = self._factory(doc)
        if self.top_k is not None:
            r.s.top_k = self.top_k
        return r

    def retriever_for(self, inst: Instance) -> ScopedRetriever:
        """The scoped retriever of the citation's paper (the one the retrieved arm uses)."""
        return self._retriever(self.docs[inst.doc_id])

    @staticmethod
    def query(inst: Instance) -> str:
        return build_query(inst.statement, inst.context)

    def retrieved(self, inst: Instance) -> list[Passage]:
        doc = self.docs[inst.doc_id]
        return self._retriever(doc).evidence(self.query(inst))

    def oracle(self, inst: Instance) -> tuple[list[Passage], bool]:
        """(evidence, fell back to retrieved)."""
        doc = self.docs[inst.doc_id]
        pos = {p.pid: i for i, p in enumerate(doc.passages)}
        idx = [pos[g] for g in (inst.gold_evidence or []) if g in pos]
        if not idx:
            return self.retrieved(inst), True
        return evidence_passages(doc.passages, idx, self.window), False

    def full_paper(self, inst: Instance) -> list[Passage]:
        return retrievable_passages(self.docs[inst.doc_id], drop_backmatter=True)

    def abstract_only(self, inst: Instance) -> tuple[list[Passage] | None, str | None]:
        """(abstract passages or None, source: "corpus" / the abstracts.json source / None)."""
        doc = self.docs[inst.doc_id]
        corpus = [
            p for p in retrievable_passages(doc, drop_backmatter=True) if p.section == ABSTRACT
        ]
        if corpus:
            return corpus, "corpus"
        entry = self.abstracts.get(inst.doc_id)
        if entry and entry.get("sentences"):
            ps = [
                Passage(pid=s["pid"], text=s["text"], section=ABSTRACT) for s in entry["sentences"]
            ]
            return ps, entry.get("source", "abstracts.json")
        return None, None

    def build(self, inst: Instance, arm: str) -> Evidence:
        """Evidence for one citation and arm (memoised: arms and models share it)."""
        key = (inst.iid, arm)
        if key not in self._memo:
            self._memo[key] = self._build(inst, arm)
        return self._memo[key]

    def _build(self, inst: Instance, arm: str) -> Evidence:
        if arm not in ARMS:
            raise ValueError(f"unknown evidence arm {arm!r}; choose from {ARMS}")
        doc = self.docs[inst.doc_id]
        flags: dict[str, Any] = {}
        query = ""
        if arm == "retrieved":
            query = self.query(inst)
            passages: list[Passage] | None = self.retrieved(inst)
        elif arm == "oracle":
            passages, fallback = self.oracle(inst)
            flags["oracle_fallback"] = fallback
            query = self.query(inst) if fallback else "gold evidence"
        elif arm == "full_paper":
            passages = self.full_paper(inst)
            query = "full paper"
        else:
            passages, source = self.abstract_only(inst)
            flags["abstract_source"] = source
            flags["abstract_missing"] = passages is None
            query = "abstract"
        flags.update(gold_flags(inst, doc, [p.pid for p in passages or []]))
        return Evidence(passages, query, flags)


def gold_flags(inst: Instance, doc: SourceDocument, pids: Sequence[str]) -> dict[str, Any]:
    """has_gold, gold_in_evidence (a gold sentence among ``pids``) and gold_in_abstract."""
    gold = set(inst.gold_evidence or [])
    abs_pids = abstract_pids(doc)
    return {
        "has_gold": bool(gold),
        "gold_in_evidence": bool(gold & set(pids)) if gold else None,
        # Only known where the corpus marks the abstract (85 of 100 articles).
        "gold_in_abstract": bool(gold & abs_pids) if gold and abs_pids else None,
    }
