"""BM25, dense search, RRF, reranking and the scoped retriever (offline)."""

import numpy as np
import pytest
from fakes import FakeEmbedder, FakeReranker

from vericite.fetch.index import IndexCache
from vericite.retrieval.bm25 import BM25Retriever, tokenize
from vericite.retrieval.dense import (
    BGE_QUERY_INSTRUCTION,
    SentenceTransformerEmbedder,
    default_max_seq_length,
    dense_search,
    is_bge,
    l2_normalize,
    short_name,
)
from vericite.retrieval.fusion import rrf
from vericite.retrieval.pipeline import (
    METHODS,
    RetrievalSettings,
    ScopedRetriever,
    evidence_passages,
)
from vericite.retrieval.rerank import rerank
from vericite.schemas import Passage, SourceDocument

# --- BM25 ---------------------------------------------------------------------------------------


def test_tokenize_keeps_numbers_percentages_and_hyphenated_terms():
    toks = tokenize("The HR was 0.77 (95% CI) for COVID-19 and IL-6, p<0.05; 1,000 mice.")
    assert "0.77" in toks and "95%" in toks and "covid-19" in toks and "il-6" in toks
    assert "<0.05" in toks and "1,000" in toks and "mice" in toks
    assert "the" not in toks and "for" not in toks and "and" not in toks  # stopwords
    assert all(t == t.lower() for t in toks)


def test_bm25_ranks_matching_sentence_first_and_skips_zero_scores():
    texts = [
        "Mortality fell with treatment.",
        "The hazard ratio for death was 0.77 in older patients.",
        "Cells were cultured overnight.",
    ]
    r = BM25Retriever(texts)
    hits = r.search("hazard ratio 0.77 death", k=5)
    assert hits[0][0] == 1
    assert all(score > 0 for _, score in hits)
    assert 2 not in [i for i, _ in hits]  # no shared term


def test_bm25_defaults_and_degenerate_inputs():
    r = BM25Retriever(["a b"])
    assert (r.k1, r.b) == (1.5, 0.75)
    assert r.search("the of and") == []  # only stopwords
    empty = BM25Retriever(["the", "of"])  # every sentence tokenises to nothing
    assert empty.search("anything") == []
    assert BM25Retriever([]).search("x") == []


# --- dense --------------------------------------------------------------------------------------


def test_embedder_names_and_settings():
    assert short_name("BAAI/bge-small-en-v1.5") == "bge-small"
    assert short_name("BAAI/bge-large-en-v1.5") == "bge-large"
    assert short_name("sentence-transformers/all-MiniLM-L6-v2") == "minilm"
    assert is_bge("BAAI/bge-base-en-v1.5") and not is_bge("BAAI/bge-reranker-base")
    assert not is_bge("sentence-transformers/all-MiniLM-L6-v2")
    assert default_max_seq_length("BAAI/bge-base-en-v1.5") == 512
    assert default_max_seq_length("sentence-transformers/all-MiniLM-L6-v2") == 256


def test_bge_query_instruction_only_for_bge_queries():
    # Constructing the wrapper does not load the model.
    bge = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", device="cpu")
    mini = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    off = SentenceTransformerEmbedder(
        "BAAI/bge-small-en-v1.5", device="cpu", use_query_instruction=False
    )
    assert bge.query_prefix == BGE_QUERY_INSTRUCTION
    assert mini.query_prefix == "" and off.query_prefix == ""
    assert bge.name == off.name  # same passage embeddings / cache key


def test_l2_normalize_and_dense_search_order():
    m = l2_normalize(np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(m[:3], axis=1), 1.0)
    assert np.allclose(m[3], 0.0)  # zero vector stays zero, no NaN
    hits = dense_search(np.array([1.0, 0.0]), m, k=2)
    assert [i for i, _ in hits] == [0, 1]
    assert hits[0][1] == pytest.approx(1.0)
    assert dense_search(np.array([1.0, 0.0]), np.zeros((0, 2)), k=3) == []


def test_dense_search_ties_keep_document_order():
    m = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert [i for i, _ in dense_search(np.array([1.0, 0.0]), m, k=3)] == [0, 1, 2]


# --- RRF ----------------------------------------------------------------------------------------


def test_rrf_matches_hand_computation():
    fused = dict(rrf([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 63)
    assert [x for x, _ in rrf([["a", "b", "c"], ["b", "d"]])] == ["b", "a", "d", "c"]


def test_rrf_ties_by_first_appearance_and_duplicates_once():
    assert [x for x, _ in rrf([["x", "y"], ["y", "x"]])] == ["x", "y"]
    assert dict(rrf([["a", "a"]], k=0))["a"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        rrf([["a"]], k=-1)


# --- rerank -------------------------------------------------------------------------------------


def test_rerank_orders_by_score_and_keeps_ties_stable():
    rr = FakeReranker()
    cands = [(5, "unrelated text"), (7, "hazard ratio death"), (9, "another unrelated")]
    out = rerank(rr, "hazard ratio for death", cands)
    assert [i for i, _ in out] == [7, 5, 9]
    assert rr.pairs == 3
    assert rerank(rr, "q", []) == []
    assert len(rerank(rr, "hazard", cands, top_k=1)) == 1


# --- scoped retriever ---------------------------------------------------------------------------


def _doc() -> SourceDocument:
    texts = [
        ("1_0", "# Results", "Results"),
        ("2_0", "Treatment reduced all-cause mortality.", "Results"),
        ("2_1", "The hazard ratio for death was 0.77.", "Results"),
        ("2_2", "Older patients benefited most.", "Results"),
        ("3_0", "Cells were cultured in standard medium.", "Methods"),
        ("4_0", "Smith J. Some cited paper. 2001.", "References"),
    ]
    return SourceDocument(
        doc_id="d1",
        passages=[Passage(pid=p, text=t, section=s) for p, t, s in texts],
        origin="dataset",
        coverage="full_text",
    )


def test_scoped_retriever_all_methods():
    emb, rr = FakeEmbedder(), FakeReranker()
    index = IndexCache(None).build(_doc(), [emb])
    assert index.pids == ["2_0", "2_1", "2_2", "3_0"]  # heading and references filtered
    ret = ScopedRetriever(index, emb, rr, RetrievalSettings(candidates=3, top_k=2))
    q = "hazard ratio for death 0.77"
    for m in METHODS:
        ranked = ret.ranked(q, m)
        assert ranked and index.pids[ranked[0]] == "2_1", m
        assert len(ranked) == len(set(ranked))
    assert len(ret.hybrid_rerank(q)) <= 3  # reranks only the fused top-candidates
    with pytest.raises(ValueError):
        ret.ranked(q, "nope")


def test_scoped_retriever_requires_components():
    index = IndexCache(None).build(_doc())
    ret = ScopedRetriever(index)
    assert ret.bm25("hazard")
    with pytest.raises(ValueError):
        ret.dense("hazard")
    with pytest.raises(ValueError):
        ScopedRetriever(index, FakeEmbedder()).hybrid_rerank("hazard", fused=[0])
    with pytest.raises(ValueError):  # embedder whose vectors are not in the index
        ScopedRetriever(index, FakeEmbedder(name="other")).dense("hazard")


def test_evidence_is_top_k_in_document_order_with_neighbour_window():
    emb = FakeEmbedder()
    index = IndexCache(None).build(_doc(), [emb])
    ev = ScopedRetriever(index, emb, FakeReranker(), RetrievalSettings(top_k=2)).evidence(
        "hazard ratio death 0.77 mortality"
    )
    assert [p.pid for p in ev] == sorted([p.pid for p in ev], key=index.pids.index)
    by_pid = {p.pid: p for p in ev}
    assert by_pid["2_1"].text == (
        "Treatment reduced all-cause mortality. The hazard ratio for death was 0.77. "
        "Older patients benefited most."
    )


def test_evidence_passages_window_stops_at_section_boundary():
    ps = [
        Passage(pid="1_0", text="A1.", section="A"),
        Passage(pid="2_0", text="B1.", section="B"),
        Passage(pid="2_1", text="B2.", section="B"),
    ]
    ev = evidence_passages(ps, [1, 1], window=1)
    assert len(ev) == 1 and ev[0].text == "B1. B2." and ev[0].pid == "2_0"
