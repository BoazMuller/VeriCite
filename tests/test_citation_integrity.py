"""Citation-Integrity loader on a tiny synthetic corpus laid out like the real download."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from vericite.data import citation_integrity as ci_mod
from vericite.data.citation_integrity import (
    DEFAULT_RAW,
    FINE_TO_COARSE,
    PAPER_TABLE1,
    abstract_pids,
    coarse_label,
    dataset_stats,
    deduplicate,
    implied_jsonl_label,
    load_citation_integrity,
    load_instances,
    paragraph_sections,
)
from vericite.schemas import Instance

ROOT = Path(__file__).resolve().parents[1]

TXT = """# Title A

## Abstract

S1 abs. S2 abs.

## Results

R1 sentence. R2 sentence.

#### Abbreviations

AB one
CD two
"""
PARAGRAPHS = [
    (1000, ["# Title A"]),  # the "## Abstract" heading is not a paragraph, as in the corpus
    (1001, ["S1 abs.", "S2 abs."]),
    (1002, ["## Results"]),
    (1003, ["R1 sentence.", "R2 sentence."]),
    (1004, ["#### Abbreviations"]),
    (1005, ["AB one"]),
    (1006, ["CD two"]),
]
PARA = "Intro text (<|other_cit|>). Claim one (<|cit|>). More text."


def _citation(statement_start: int, statement_end: int, label: str) -> dict:
    return {
        "citing_paragraph": PARA,
        "citation_context": [{"text": "...", "start": statement_start, "end": statement_end}],
        "evidence_segments": [],
        "marker_span": {"text": "X", "start": 0, "end": 1},
        "label": label,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    ann = raw / "annotations"
    for folder in ("Train", "Dev", "Test"):
        (ann / folder / "citations").mkdir(parents=True)
        (ann / folder / "references_sentence").mkdir(parents=True)
        (ann / folder / "references").mkdir(parents=True)
    for split in ("train", "test"):
        _write_jsonl(raw / "multivers-format" / f"claims-{split}.jsonl", [])

    ref = "001_PMC111"
    _write_jsonl(
        ann / "Dev" / "references_sentence" / f"{ref}.json",
        [{"par_id": p, "sentences": s} for p, s in PARAGRAPHS],
    )
    (ann / "Dev" / "references" / f"{ref}.txt").write_text(TXT)

    start = PARA.index("Claim one")
    end = PARA.index("More text") - 1
    cits = ann / "Dev" / "citations" / ref
    cits.mkdir()
    files = {
        "PMCX_1.json": _citation(start, end, "ACCURATE"),
        "PMCX_2.json": _citation(0, start - 1, "ETIQUETTE"),
        "PMCX_10.json": {**_citation(0, len(PARA), "INDIRECT_NOT_REVIEW")},
        "PMCY_1.json": _citation(start, end, "NOT_SUBSTANTIATE"),  # duplicate statement
    }
    for name, d in files.items():
        (cits / name).write_text(json.dumps(d))

    claim_one = PARA[start:end]
    claims = [  # deliberately in a different order from the annotation files
        {
            "id": 0,
            "claim": PARA.strip(),
            "cited_doc_ids": [1000, 1001],
            "evidence": {"1003": [{"sentences": [1], "label": "INDIRECT_NOT_REVIEW"}]},
        },
        {
            "id": 1,
            "claim": claim_one,
            "cited_doc_ids": [1000, 1001],
            "evidence": {"1003": [{"sentences": [0], "label": "NOT_SUBSTANTIATE"}]},
        },
        {"id": 2, "claim": PARA[: start - 1].strip(), "cited_doc_ids": [1000], "evidence": {}},
        {
            "id": 3,
            "claim": claim_one,
            "cited_doc_ids": [1000, 1001],
            "evidence": {"1001": [{"sentences": [1, 0], "label": "ACCURATE"}]},
        },
    ]
    _write_jsonl(raw / "multivers-format" / "claims-dev.jsonl", claims)
    return raw


def test_fine_to_coarse_follows_sarol_2_5_3():
    assert coarse_label("INDIRECT") == "ACCURATE"
    assert coarse_label("INDIRECT_NOT_REVIEW") == "ACCURATE"
    for f in ("CONTRADICT", "NOT_SUBSTANTIATE", "OVERSIMPLIFY", "MISQUOTE", "ETIQUETTE"):
        assert coarse_label(f) == "NOT_ACCURATE"
    assert coarse_label("IRRELEVANT") == "IRRELEVANT"
    assert set(FINE_TO_COARSE.values()) == {"ACCURATE", "NOT_ACCURATE", "IRRELEVANT"}
    with pytest.raises(ValueError):
        coarse_label("WRONG")


def test_implied_jsonl_label():
    assert implied_jsonl_label({"id": 0, "evidence": {}}) == "IRRELEVANT"
    ev = {"5": [{"sentences": [0], "label": "MISQUOTE"}]}
    assert implied_jsonl_label({"id": 0, "evidence": ev}) == "NOT_ACCURATE"


def test_sections_and_abstract(raw):
    ci = load_citation_integrity(raw)
    doc = ci.documents["001_PMC111"]
    assert doc.title == "Title A"
    assert doc.origin == "dataset" and doc.coverage == "full_text"
    assert doc.oa_url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC111/"
    sec = {p.pid: p.section for p in doc.passages}
    assert len(doc.passages) == 9
    assert sec["1000_0"] is None
    assert sec["1001_0"] == sec["1001_1"] == "Abstract"
    assert sec["1003_1"] == "Results"
    assert sec["1005_0"] == sec["1006_0"] == "Abbreviations"  # one block, two paragraphs
    assert abstract_pids(doc) == {"1001_0", "1001_1"}


def test_paragraph_sections_unmatched_gets_none():
    assert paragraph_sections("## A\n\nfoo", [["foo"], ["not in txt"]]) == ["A", None]


def test_instances_labels_evidence_and_order(raw):
    ci = load_citation_integrity(raw)
    raw_insts = ci.raw_instances["dev"]
    # natural sort of citing files: _1, _2, _10
    assert [i.iid for i in raw_insts] == [
        "001_PMC111/PMCX_1",
        "001_PMC111/PMCX_2",
        "001_PMC111/PMCX_10",
        "001_PMC111/PMCY_1",
    ]
    by = {i.iid: i for i in raw_insts}
    x1 = by["001_PMC111/PMCX_1"]
    assert x1.statement == "Claim one (<|cit|>)."
    assert x1.context == PARA
    assert x1.gold_label == "ACCURATE" and x1.gold_fine_label == "ACCURATE"
    assert x1.gold_evidence == ["1001_1", "1001_0"]  # joined to the claim with agreeing label
    assert by["001_PMC111/PMCY_1"].gold_evidence == ["1003_0"]
    assert by["001_PMC111/PMCX_10"].gold_label == "ACCURATE"
    et = by["001_PMC111/PMCX_2"]
    assert et.gold_label == "NOT_ACCURATE" and et.gold_evidence == []
    assert ci.ambiguous_joins["dev"] == 1  # the second copy has only one candidate left
    assert ci.missing_evidence_pids == []


def test_label_check_reports_etiquette_without_evidence(raw):
    check = load_citation_integrity(raw).label_checks["dev"].as_dict()
    assert check["n_checked"] == 4
    assert check["coarse_mismatches"] == {"ETIQUETTE -> IRRELEVANT": 1}
    assert check["n_fine_mismatches"] == 0


def test_deduplication(raw):
    ci = load_citation_integrity(raw)
    assert len(ci.instances["dev"]) == 3
    (dup,) = ci.duplicates["dev"]
    assert dup["dropped"] == "001_PMC111/PMCY_1" and dup["kept"] == "001_PMC111/PMCX_1"
    assert dup["same_label"] is False


def test_deduplicate_normalises_whitespace_only():
    a = Instance(iid="a", statement="x  y", doc_id="d", gold_label="ACCURATE")
    b = Instance(iid="b", statement="x y", doc_id="d", gold_label="ACCURATE")
    c = Instance(iid="c", statement="X y", doc_id="d", gold_label="ACCURATE")
    d = Instance(iid="d", statement="x y", doc_id="other", gold_label="ACCURATE")
    kept, dropped = deduplicate([a, b, c, d])
    assert [i.iid for i in kept] == ["a", "c", "d"]
    assert dropped[0]["dropped"] == "b" and dropped[0]["same_label"]


def test_unmatched_claim_raises(raw):
    path = raw / "multivers-format" / "claims-dev.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows.append({"id": 9, "claim": "orphan", "cited_doc_ids": [1000], "evidence": {}})
    _write_jsonl(path, rows)
    with pytest.raises(ValueError, match="matched no annotation"):
        load_citation_integrity(raw)


def test_stats(raw):
    st = dataset_stats(load_citation_integrity(raw))
    dev = st["splits"]["dev"]
    assert dev["instances_raw"] == 4 and dev["instances"] == 3 and dev["duplicates_dropped"] == 1
    assert dev["articles"] == 1 and dev["articles_with_marked_abstract"] == 1
    assert dev["coarse_labels"] == {"ACCURATE": 2, "NOT_ACCURATE": 1, "IRRELEVANT": 0}
    assert dev["fine_labels"]["ETIQUETTE"] == 1
    assert dev["instances_with_gold_evidence"] == 2
    assert dev["gold_evidence_in_abstract_any"] == 1
    assert dev["gold_evidence_in_abstract_all"] == 1
    assert st["splits"]["test"]["instances"] == 0
    assert st["paper_table1"]["matches"] is False


def test_load_instances_order_and_test_lock(raw, tmp_path):
    splits = tmp_path / "splits.json"
    ids = ["001_PMC111/PMCX_10", "001_PMC111/PMCX_1"]
    splits.write_text(json.dumps({"splits": {"dev": ids, "test": []}}))
    got = load_instances("dev", raw_dir=raw, splits_path=splits)
    assert [i.iid for i in got] == ids
    with pytest.raises(PermissionError):
        load_instances("test", raw_dir=raw, splits_path=splits)
    assert load_instances("test", raw_dir=raw, splits_path=splits, allow_test=True) == []


def test_missing_download_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="get_citation_integrity"):
        load_citation_integrity(tmp_path)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "data" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_make_splits_writes_files(raw, tmp_path, capsys):
    mod = _load_script("make_splits")
    out, stats = tmp_path / "splits.json", tmp_path / "stats.json"
    assert mod.main(["--raw-dir", str(raw), "--out", str(out), "--stats-out", str(stats)]) == 0
    s = json.loads(out.read_text())
    assert s["splits"]["dev"] == ["001_PMC111/PMCX_1", "001_PMC111/PMCX_2", "001_PMC111/PMCX_10"]
    assert s["dropped_duplicates"]["dev"] == ["001_PMC111/PMCY_1"]
    assert s["articles"]["dev"] == ["001_PMC111"]
    assert json.loads(stats.read_text())["splits"]["dev"]["instances"] == 3
    assert "Table 1" in capsys.readouterr().out


def test_safe_extract_skips_macos_junk_and_blocks_traversal(tmp_path):
    mod = _load_script("get_citation_integrity")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("annotations/Dev/a.json", "{}")
        zf.writestr("__MACOSX/annotations/._a.json", "x")
        zf.writestr("annotations/.DS_Store", "x")
    out = tmp_path / "out"
    assert mod.safe_extract(good, out) == 1
    assert (out / "annotations" / "Dev" / "a.json").exists()
    assert not (out / "__MACOSX").exists()

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        mod.safe_extract(bad, out)


@pytest.mark.skipif(not (DEFAULT_RAW / "annotations").is_dir(), reason="corpus not downloaded")
def test_real_corpus_reproduces_paper_counts():
    ci = load_citation_integrity()
    st = dataset_stats(ci)
    assert st["paper_table1"]["reproduced"] == PAPER_TABLE1
    assert {s: v["instances_raw"] for s, v in st["splits"].items()} == {
        "train": 2141,
        "dev": 316,
        "test": 606,
    }
    assert {s: v["articles"] for s, v in st["splits"].items()} == {
        "train": 70,
        "dev": 10,
        "test": 20,
    }
    assert st["missing_evidence_pids"] == 0
    assert all(c["n_fine_mismatches"] == 0 for c in st["label_check"].values())
    # The only coarse disagreement with the jsonl files: ETIQUETTE without evidence (-> NEI).
    for c in st["label_check"].values():
        assert set(c["coarse_mismatches"]) <= {"ETIQUETTE -> IRRELEVANT"}
    assert ci_mod.SPLITS.keys() == st["splits"].keys()
