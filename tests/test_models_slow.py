"""Real embedder / reranker checks. Slow and need the Hugging Face models: skipped by default.

uv run pytest -m slow
"""

import numpy as np
import pytest

pytestmark = pytest.mark.slow


def test_bge_small_embeds_normalised_and_ranks_relevant_first():
    from vericite.retrieval.dense import SentenceTransformerEmbedder, dense_search

    emb = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    p = emb.encode_passages(["The hazard ratio for death was 0.77.", "Cells grew overnight."])
    assert p.shape == (2, 384)
    assert np.allclose(np.linalg.norm(p, axis=1), 1.0, atol=1e-4)
    q = emb.encode_queries(["mortality risk reduced"])[0]
    assert dense_search(q, p, k=1)[0][0] == 0


def test_bge_reranker_prefers_relevant_passage():
    from vericite.retrieval.rerank import CrossEncoderReranker

    s = CrossEncoderReranker().score(
        "treatment lowered mortality",
        ["The hazard ratio for death was 0.77 with treatment.", "Cells grew overnight."],
    )
    assert s[0] > s[1]
