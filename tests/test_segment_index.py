"""Cleaning, sentence segmentation, query building and the per-document index cache."""

import numpy as np
import pytest
from fakes import FakeEmbedder

from vericite.fetch.index import IndexCache, content_hash, retrievable_passages, slug
from vericite.fetch.segment import (
    clean_blocks,
    heading_name,
    is_backmatter,
    is_retrievable,
    segment_document,
    split_sentences,
    strip_page_artifacts,
    window_indices,
    window_text,
)
from vericite.retrieval.query import build_query, preceding_text, strip_citations
from vericite.schemas import Passage, SourceDocument

# --- sentence splitting (A2) ---------------------------------------------------------------------


def test_split_sentences_handles_scientific_abbreviations():
    text = (
        "Smith et al. reported a 5.2% increase (Fig. 2). We used e.g. mice, i.e. C57 mice. "
        "Values were 0.5 vs. 1.2 in Table 3. Done."
    )
    assert split_sentences(text) == [
        "Smith et al. reported a 5.2% increase (Fig. 2).",
        "We used e.g. mice, i.e. C57 mice.",
        "Values were 0.5 vs. 1.2 in Table 3.",
        "Done.",
    ]
    assert split_sentences("   ") == []


def test_split_sentences_keeps_inline_math_intact():
    out = split_sentences(r"The variance is $\sigma^2. x$ here. Next sentence.")
    assert out == [r"The variance is $\sigma^2. x$ here.", "Next sentence."]


# --- cleaning (A1) -------------------------------------------------------------------------------

PAPER = """# A Study of Things

John Smith, Jane Doe
Department of Biology, University of Somewhere, jsmith@uni.edu

## Abstract

We studied things. They worked.

12

## Results

Treatment reduced mortality (HR 0.77). Figure 1. Survival by arm.

Journal of Things 2020

## Acknowledgements

We thank our funders.

Journal of Things 2020

## References

1. Doe J. Prior work. 2019.

Journal of Things 2020
"""


def test_heading_detection():
    assert heading_name("## Methods") == "Methods"
    assert heading_name("2. Results") == "Results"
    assert heading_name("REFERENCES") == "REFERENCES"
    assert heading_name("References to prior work were checked in every case here.") is None
    assert heading_name("Treatment reduced mortality.") is None
    assert is_backmatter("Acknowledgments") and is_backmatter("Referenes")
    assert is_backmatter("Funding Statement") and is_backmatter("Competing interests")
    assert not is_backmatter("Results") and not is_backmatter(None)


def test_strip_page_artifacts():
    lines = ["Header", "text one", "3", "Header", "text two", "Page 4 of 9", "Header"]
    kept, dropped = strip_page_artifacts(lines)
    assert kept == ["text one", "text two"] and dropped == 5


def test_clean_blocks_drops_front_and_back_matter_keeps_captions():
    blocks, report = clean_blocks(PAPER)
    texts = [b.text for b in blocks if not b.is_heading]
    assert "We studied things. They worked." in texts
    assert any("Figure 1. Survival by arm." in t for t in texts)
    joined = " ".join(texts)
    assert "University" not in joined and "thank" not in joined and "Prior work" not in joined
    assert "Journal of Things" not in joined and "12" not in texts
    assert report.dropped_front_matter == 1  # the author + affiliation lines form one block
    assert report.dropped_backmatter == 2
    assert {"Acknowledgements", "References"} <= set(report.dropped_sections)


def test_segment_document_pids_sections_and_retrievable():
    doc, _ = segment_document(PAPER, "10.1/x", origin="pmc")
    assert doc.title == "A Study of Things"
    assert doc.origin == "pmc" and doc.coverage == "full_text"
    by_text = {p.text: p for p in doc.passages}
    p = by_text["Treatment reduced mortality (HR 0.77)."]
    assert p.section == "Results" and p.pid.endswith("_0")
    assert by_text["Figure 1."].pid.split("_")[0] == p.pid.split("_")[0]
    heads = [p for p in doc.passages if p.text.startswith("#")]
    assert heads and not any(is_retrievable(h) for h in heads)
    assert len({p.pid for p in doc.passages}) == len(doc.passages)


def test_is_retrievable_filters_headings_and_backmatter():
    assert not is_retrievable(Passage(pid="1_0", text="# Title"))
    assert not is_retrievable(Passage(pid="1_0", text="Thanks.", section="Acknowledgments"))
    assert is_retrievable(
        Passage(pid="1_0", text="Thanks.", section="Acknowledgments"), drop_backmatter=False
    )
    assert is_retrievable(Passage(pid="1_0", text="Data.", section="Results"))


def test_window_does_not_cross_sections_or_headings():
    ps = [
        Passage(pid="0_0", text="# Results", section="Results"),
        Passage(pid="1_0", text="R1.", section="Results"),
        Passage(pid="1_1", text="R2.", section="Results"),
        Passage(pid="2_0", text="D1.", section="Discussion"),
    ]
    assert window_indices(ps, 1) == [1, 2]
    assert window_text(ps, 2) == "R1. R2."
    assert window_text(ps, 3) == "D1."
    assert window_indices(ps, 2, window=0) == [2]


# --- query (A4) ----------------------------------------------------------------------------------


def test_strip_citations_markers_and_reference_groups():
    assert strip_citations("SAMHD1 restricts HIV [<|cit|>].") == "SAMHD1 restricts HIV."
    assert strip_citations("FGF21 resistance (12,<|multi_cit|>).") == "FGF21 resistance."
    assert strip_citations("high (<|cit|>; <|other_cit|>) here") == "high here"
    assert strip_citations("shown [29<|multi_cit|>], and more") == "shown, and more"
    assert strip_citations(r"As \citet{smith} and \citep[p.~2]{a,b} show.") == "As and show."
    # Bracket groups with real words survive; only the marker goes.
    assert strip_citations("mice (in vivo, <|cit|>)") == "mice (in vivo)"
    assert strip_citations("mice (<|cit|>, in vivo)") == "mice (in vivo)"


def test_build_query_adds_previous_sentence_only_when_short():
    ctx = "Background on Vpx is long. It degrades a factor. SAMHD1 [<|cit|>] matters."
    stmt = "SAMHD1 [<|cit|>]"
    assert build_query(stmt, ctx) == "It degrades a factor. SAMHD1"
    long_stmt = (
        "Hrecka and colleagues identified SAMHD1 from HEK 293T cells in a large screen [<|cit|>]"
    )
    assert build_query(long_stmt, ctx) == long_stmt.replace(" [<|cit|>]", "")
    assert build_query(stmt, None) == "SAMHD1"


def test_preceding_text_mid_sentence_takes_previous_full_sentence_too():
    ctx = "First sentence here. The second one says that SAMHD1 [<|cit|>] is key."
    assert (
        preceding_text("SAMHD1 [<|cit|>]", ctx) == "First sentence here. The second one says that"
    )
    assert preceding_text("not in context", ctx) == ""
    assert preceding_text("First sentence here.", ctx) == ""


# --- index cache (A15) ---------------------------------------------------------------------------


def _doc(texts=("Alpha beta.", "Gamma delta 0.5.", "Epsilon.")) -> SourceDocument:
    ps = [Passage(pid="0_0", text="# Title")] + [
        Passage(pid=f"1_{i}", text=t, section="Results") for i, t in enumerate(texts)
    ]
    ps.append(Passage(pid="9_0", text="Ref list item.", section="References"))
    return SourceDocument(doc_id="10.1000/xyz", passages=ps, origin="dataset", coverage="full_text")


def test_index_cache_roundtrip(tmp_path):
    emb = FakeEmbedder()
    cache = IndexCache(tmp_path)
    idx = cache.build(_doc(), [emb])
    assert idx.pids == ["1_0", "1_1", "1_2"]
    assert idx.from_cache == {"bm25": False, emb.name: False}
    assert idx.embeddings[emb.name].shape == (3, emb.dim)
    assert "bm25" in idx.timings and emb.name in idx.timings
    d = tmp_path / "index" / slug("10.1000/xyz") / idx.content_hash
    assert (d / "passages.json").exists() and (d / "timings.json").exists()
    assert list(d.glob("emb-*.npy")) and list(d.glob("bm25-*.pkl"))

    emb2 = FakeEmbedder()
    again = cache.build(_doc(), [emb2])
    assert again.from_cache == {"bm25": True, emb.name: True}
    assert emb2.passage_calls == 0
    np.testing.assert_array_equal(again.embeddings[emb.name], idx.embeddings[emb.name])
    assert again.bm25.search("gamma")[0][0] == 1

    fresh = cache.build(_doc(), [emb2], use_cache=False)  # E1 timing: recompute
    assert fresh.from_cache[emb.name] is False and emb2.passage_calls == 1


def test_index_cache_keys_on_content_and_embedder(tmp_path):
    cache = IndexCache(tmp_path)
    a = cache.build(_doc(), [FakeEmbedder()])
    b = cache.build(_doc(("Changed text.",)), [FakeEmbedder()])
    assert a.content_hash != b.content_hash
    other = FakeEmbedder(name="fake/other")
    c = cache.build(_doc(), [other])
    assert c.from_cache[other.name] is False
    assert content_hash(retrievable_passages(_doc())) == a.content_hash


def test_memory_only_cache_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    idx = IndexCache(None).build(_doc(), [FakeEmbedder()])
    assert idx.pids and not any(tmp_path.iterdir())


def test_slug_is_filesystem_safe_and_bounded():
    assert slug("10.1000/abc(def)") == "10.1000_abc_def"
    long = slug("x" * 200)
    assert len(long) <= 80


@pytest.mark.parametrize("drop", [True, False])
def test_retrievable_passages_backmatter_option(drop):
    pids = [p.pid for p in retrievable_passages(_doc(), drop_backmatter=drop)]
    assert ("9_0" in pids) is (not drop)
    assert "0_0" not in pids
