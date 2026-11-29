"""E1 runner on a tiny synthetic corpus with fake models (offline, no downloads)."""

import json

import numpy as np
import pytest
import yaml
from fakes import FakeEmbedder, FakeReranker

from vericite.eval import run_experiment as rx
from vericite.fetch.index import IndexCache
from vericite.schemas import Instance, Passage, SourceDocument


def _docs() -> dict[str, SourceDocument]:
    def doc(doc_id, texts):
        ps = [Passage(pid=f"{doc_id[-1]}000_0", text="# Title")]
        ps += [
            Passage(pid=f"{doc_id[-1]}001_{i}", text=t, section="Results")
            for i, t in enumerate(texts)
        ]
        return SourceDocument(doc_id=doc_id, passages=ps, origin="dataset", coverage="full_text")

    return {
        "d1": doc(
            "d1",
            [
                "Treatment cut mortality by a third.",
                "The hazard ratio was 0.77.",
                "Cells grew in medium.",
            ],
        ),
        "d2": doc(
            "d2",
            [
                "Vpx degrades SAMHD1 in macrophages.",
                "HIV-1 lacks Vpx entirely.",
                "We used mass spectrometry.",
            ],
        ),
    }


def _instances() -> list[Instance]:
    return [
        Instance(
            iid="a",
            statement="Mortality hazard ratio 0.77 with treatment [<|cit|>]",
            context=None,
            doc_id="d1",
            gold_label="ACCURATE",
            gold_evidence=["1001_1"],
        ),
        Instance(
            iid="b",
            statement="Vpx degrades SAMHD1 in macrophages (<|cit|>)",
            context=None,
            doc_id="d2",
            gold_label="NOT_ACCURATE",
            gold_evidence=["2001_0"],
        ),
        Instance(
            iid="c",
            statement="Unrelated claim about cats [<|cit|>]",
            context=None,
            doc_id="d2",
            gold_label="IRRELEVANT",
            gold_evidence=None,
        ),
        Instance(
            iid="d",
            statement="Title words only (<|cit|>)",
            context=None,
            doc_id="d1",
            gold_label="ACCURATE",
            gold_evidence=["1000_0"],
        ),  # gold on a heading line
    ]


CFG = {
    "methods": ["bm25", "dense", "hybrid", "hybrid_rerank"],
    "retrieval": {"candidates_per_retriever": 20, "rrf_k": 60, "bm25": {"k1": 1.5, "b": 0.75}},
    "drop_backmatter": True,
    "use_index_cache": False,
}


def _run(tmp_path, ablate=True):
    emb = FakeEmbedder(name="BAAI/bge-small-en-v1.5")
    ni = {emb.name: FakeEmbedder(name=emb.name, prefix="")} if ablate else {}
    rr = FakeReranker()
    rows, timing = rx.run_e1_retrieval(
        _instances(), _docs(), [emb], rr, CFG, cache=IndexCache(tmp_path), noinstr_embedders=ni
    )
    return rows, timing, rr


def test_run_e1_retrieval_rows_and_timing(tmp_path):
    rows, timing, rr = _run(tmp_path)
    assert [r["iid"] for r in rows] == ["a", "b", "c", "d"]
    expected = {
        "bm25",
        "dense:bge-small",
        "hybrid:bge-small",
        "hybrid_rerank:bge-small",
        "dense:bge-small:noinstr",
    }
    assert set(rows[0]["retrieved"]) == expected
    a = rows[0]
    assert a["query"] == "Mortality hazard ratio 0.77 with treatment"
    for v in expected:
        assert a["retrieved"][v][0] == "1001_1", v
        assert "1000_0" not in a["retrieved"][v]  # headings are not retrievable
    assert rows[3]["gold_reachable"] == []
    assert set(timing["index_seconds"]) == {"bm25", "BAAI/bge-small-en-v1.5"}
    assert timing["n_sentences"] == {"d1": 3, "d2": 3}
    assert timing["rerank_pairs"] == rr.pairs  # memo: each (query, text) pair scored once
    assert rr.pairs <= 3 * 4


def test_e1_metrics_and_summary(tmp_path):
    rows, timing, _ = _run(tmp_path)
    variants = rx.variant_names(["BAAI/bge-small-en-v1.5"], CFG["methods"], ablate=True)
    m = rx.e1_metrics(rows, variants, ks=(1, 3), n_resamples=50)
    assert set(m) == set(variants)
    r1 = m["bm25"]["recall@1"]
    # 3 citations with gold; "d" can never be hit -> recall@1 = 2/3
    assert r1["estimate"] == pytest.approx(2 / 3)
    assert r1["ci"][0] <= r1["estimate"] <= r1["ci"][1]
    assert len(r1["cluster_ci"]) == 2
    ts = rx.timing_summary(timing, ["BAAI/bge-small-en-v1.5"])
    assert ts["BAAI/bge-small-en-v1.5"]["papers"] == 2
    metrics = {
        "n_instances": 4,
        "n_with_gold": 3,
        "n_gold_unreachable": 1,
        "n_articles": 2,
        "device": "cpu",
        "recall": m,
        "indexing_time": ts,
    }
    md = rx.e1_summary("e1-dev-local", metrics, (1, 3))
    assert "| bm25 |" in md and "| dense:bge-small:noinstr |" in md and "bge-small" in md


def test_variant_names():
    names = rx.variant_names(
        ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"],
        ["bm25", "dense", "hybrid", "hybrid_rerank"],
        ablate=True,
    )
    assert names == [
        "bm25",
        "dense:minilm",
        "hybrid:minilm",
        "hybrid_rerank:minilm",
        "dense:bge-base",
        "hybrid:bge-base",
        "hybrid_rerank:bge-base",
        "dense:bge-base:noinstr",
    ]


def test_memo_reranker_scores_each_pair_once():
    inner = FakeReranker()
    memo = rx.MemoReranker(inner)
    a = memo.score("q x", ["x", "y", "x"])
    b = memo.score("q x", ["y", "z"])
    assert inner.pairs == 3 and memo.pairs_scored == 3
    assert list(a) == [1.0, 0.0, 1.0] and isinstance(b, np.ndarray)


def test_split_guard_and_run_id():
    assert rx.resolve_split("dev", final=False) == "dev"
    assert rx.resolve_split("dev", final=True) == "test"
    with pytest.raises(SystemExit):
        rx.resolve_split("test", final=False)
    assert rx.make_run_id("e1", "dev", "local") == "e1-dev-local"
    assert rx.make_run_id("e1", "test", "local", "final") == "e1-test-local-final"


def test_cli_refuses_test_without_final():
    with pytest.raises(SystemExit):
        rx.main(["e1", "--split", "test"])


def test_config_merge_and_write_run(tmp_path):
    base = tmp_path / "base.yaml"
    exp = tmp_path / "e.yaml"
    base.write_text(yaml.safe_dump({"retrieval": {"rrf_k": 60, "top_k": 5}, "x": 1}))
    exp.write_text(yaml.safe_dump({"retrieval": {"top_k": 3}, "methods": ["bm25"]}))
    cfg = rx.load_config(exp, base)
    assert cfg == {"retrieval": {"rrf_k": 60, "top_k": 3}, "x": 1, "methods": ["bm25"]}
    rx.write_run(tmp_path / "run", cfg, [{"iid": "a"}, {"iid": "b"}], {"m": 1}, "# s\n")
    assert yaml.safe_load((tmp_path / "run" / "config.yaml").read_text()) == cfg
    lines = (tmp_path / "run" / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(x)["iid"] for x in lines] == ["a", "b"]
    assert json.loads((tmp_path / "run" / "metrics.json").read_text()) == {"m": 1}


def test_e1_config_file_is_complete():
    cfg = rx.load_config(rx.CONFIGS / "experiments" / "e1.yaml")
    assert cfg["methods"] == ["bm25", "dense", "hybrid", "hybrid_rerank"]
    assert len(cfg["embedders"]) == 4
    assert cfg["retrieval"]["rrf_k"] == 60 and cfg["retrieval"]["candidates_per_retriever"] == 20
    assert cfg["retrieval"]["reranker"] == "BAAI/bge-reranker-base"
    assert cfg["ks"] == [1, 3, 5, 10]
