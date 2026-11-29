"""Citation-Integrity loader (plan §4.1; Sarol et al., 2024).

Representation (one ``Instance`` per citing statement x cited article):

* **Instances** come from ``annotations/{Train,Dev,Test}/citations/<ref_id>/<citing>_<n>.json``.
  There is one file per annotated citation (2,141 / 316 / 606 = 3,063, matching the paper's
  Table 1). Each holds the citing paragraph, the citation-context spans and the fine label.
  ``statement`` is the citation context exactly as the authors built it for MultiVerS
  (``bm25t5.ipynb``: paragraph[min start : max end], newlines replaced by spaces), and it equals
  the ``claim`` text in ``multivers-format/claims-*.jsonl``. ``context`` is the full citing
  paragraph. Citation markers stay in the text: ``<|cit|>`` is the target citation,
  ``<|multi_cit|>`` the target inside a multi-citation, ``<|other_cit|>`` any other citation.
* **Gold evidence** comes from the SciFact-format claims, which give (paragraph id, sentence
  index) pairs into the cited article. Claims are joined to annotation files on
  (claim text, cited article), because their order differs. Evidence ids are passage ids
  ``"<par_id>_<sentence index>"`` of the article's ``SourceDocument``.
* **Documents** come from ``annotations/<Split>/references_sentence/<ref_id>.json`` (one line per
  paragraph, already split into sentences; identical to ``multivers-format/corpus.jsonl``).
  Each sentence becomes one ``Passage``. Sections come from the Markdown headings in
  ``references/<ref_id>.txt``. Sentences under an ``## Abstract`` heading get section
  ``"Abstract"``, so the abstract is available wherever the corpus marks it.
* The top-level ``Data/{train,dev,test}.jsonl`` files (2,143 / 317 / 606 rows of
  ``sentences`` + 0/1 ``labels``) belong to the citation-context identification task. They
  carry no accuracy labels and are not used here.

Fine-to-coarse mapping (Sarol et al. §2.5.3): ACCURATE and INDIRECT -> ACCURATE (Support);
CONTRADICT, NOT_SUBSTANTIATE, OVERSIMPLIFY, MISQUOTE and ETIQUETTE -> NOT_ACCURATE (Refute);
IRRELEVANT -> IRRELEVANT (NEI). ``INDIRECT_NOT_REVIEW`` is not named in the paper. It is
counted under INDIRECT in the paper's Table 1 (48 INDIRECT + 34 INDIRECT_NOT_REVIEW = 82), so
it maps to ACCURATE like INDIRECT.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from vericite.schemas import LABELS, Instance, Passage, SourceDocument

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW = ROOT / "data" / "raw" / "citation_integrity"
DEFAULT_SPLITS = ROOT / "data" / "splits.json"

SPLITS: dict[str, str] = {"train": "Train", "dev": "Dev", "test": "Test"}

FINE_TO_COARSE: dict[str, str] = {
    "ACCURATE": "ACCURATE",
    "INDIRECT": "ACCURATE",
    "INDIRECT_NOT_REVIEW": "ACCURATE",
    "CONTRADICT": "NOT_ACCURATE",
    "NOT_SUBSTANTIATE": "NOT_ACCURATE",
    "OVERSIMPLIFY": "NOT_ACCURATE",
    "MISQUOTE": "NOT_ACCURATE",
    "ETIQUETTE": "NOT_ACCURATE",
    "IRRELEVANT": "IRRELEVANT",
}
FINE_LABELS: tuple[str, ...] = tuple(FINE_TO_COARSE)

# Sarol et al. (2024), Table 1 (INDIRECT includes INDIRECT_NOT_REVIEW).
PAPER_TABLE1: dict[str, int] = {
    "ACCURATE": 1863,
    "CONTRADICT": 92,
    "NOT_SUBSTANTIATE": 243,
    "IRRELEVANT": 217,
    "MISQUOTE": 38,
    "OVERSIMPLIFY": 111,
    "INDIRECT": 82,
    "ETIQUETTE": 417,
    "TOTAL": 3063,
}

ABSTRACT = "Abstract"
_HEADING = re.compile(r"^(#+)\s*(.*?)\s*#*\s*$")


def coarse_label(fine: str) -> str:
    try:
        return FINE_TO_COARSE[fine]
    except KeyError as e:
        raise ValueError(f"unknown fine-grained label: {fine!r}") from e


def pmcid_of(ref_id: str) -> str | None:
    m = re.search(r"PMC\d+", ref_id)
    return m.group(0) if m else None


def article_number(ref_id: str) -> int:
    """'001_PMC2811155' -> 1. Paragraph ids of that article are 1000 * number + index."""
    return int(ref_id.split("_", 1)[0])


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------------------------


def paragraph_sections(txt: str, paragraphs: list[list[str]]) -> list[str | None]:
    """Section name for each sentence-file paragraph, using the headings in the .txt full text.

    Walks the blank-line-separated blocks of ``txt`` in order, tracking the heading stack,
    and assigns the current section to each paragraph when its text matches the next block.
    Paragraphs under a level-2 ``## Abstract`` heading (including its sub-headings) get
    ``"Abstract"``. Otherwise the deepest non-empty heading below the title is used (``None``
    if there is none). Unmatched paragraphs get ``None``.
    """
    keys = [_squash(" ".join(p)) for p in paragraphs]
    out: list[str | None] = [None] * len(paragraphs)
    stack: dict[int, str] = {}
    j = 0
    for block in _blocks(txt):
        m = _HEADING.match(block) if "\n" not in block else None
        if m:
            level, name = len(m.group(1)), m.group(2)
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = name
        # A block can hold several paragraphs (e.g. abbreviation lists split on single newlines).
        squashed, pos = _squash(block), 0
        while j < len(keys) and (not keys[j] or squashed.startswith(keys[j], pos)):
            out[j] = _current_section(stack)
            pos += len(keys[j])
            j += 1
    return out


def _blocks(txt: str) -> list[str]:
    return [b.strip() for b in re.split(r"\n\s*\n", txt) if b.strip()]


def _current_section(stack: dict[int, str]) -> str | None:
    if re.fullmatch(r"abstract", stack.get(2, ""), re.IGNORECASE):
        return ABSTRACT
    for level in sorted(stack, reverse=True):
        if level >= 2 and stack[level]:
            return stack[level]
    return None


def load_document(ann_dir: Path, split: str, ref_id: str) -> SourceDocument:
    split_dir = ann_dir / SPLITS[split]
    pars = _read_jsonl(split_dir / "references_sentence" / f"{ref_id}.json")
    txt_path = split_dir / "references" / f"{ref_id}.txt"
    txt = txt_path.read_text() if txt_path.exists() else ""
    sections = paragraph_sections(txt, [p["sentences"] for p in pars])
    passages = [
        Passage(pid=f"{p['par_id']}_{i}", text=s, section=sec)
        for p, sec in zip(pars, sections, strict=True)
        for i, s in enumerate(p["sentences"])
    ]
    blocks = _blocks(txt)
    title = blocks[0].lstrip("#").strip() if blocks else None
    pmcid = pmcid_of(ref_id)
    return SourceDocument(
        doc_id=ref_id,
        title=title,
        passages=passages,
        origin="dataset",
        coverage="full_text",
        oa_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None,
    )


def abstract_pids(doc: SourceDocument) -> set[str]:
    return {p.pid for p in doc.passages if p.section == ABSTRACT}


# --------------------------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------------------------


def citation_context(ann: dict) -> str:
    """The citation context as built in the authors' bm25t5.ipynb (= the multivers claim)."""
    spans = ann["citation_context"]
    start = min(s["start"] for s in spans)
    end = max(s["end"] for s in spans)
    return ann["citing_paragraph"][start:end].strip().replace("\n", " ")


def implied_jsonl_label(claim: dict) -> str:
    """Coarse label implied by a SciFact-format claim: its evidence label mapped to coarse, or
    IRRELEVANT (= NEI) when it has no evidence, which is how MultiVerS reads such a claim."""
    labels = {e["label"] for items in claim["evidence"].values() for e in items}
    if not labels:
        return "IRRELEVANT"
    coarse = {coarse_label(lab) for lab in labels}
    if len(coarse) != 1:
        raise ValueError(f"claim {claim['id']} has conflicting evidence labels {labels}")
    return coarse.pop()


@dataclass
class LabelCheck:
    n: int = 0
    coarse_mismatches: Counter = field(default_factory=Counter)  # (fine, implied) -> count
    fine_mismatches: Counter = field(default_factory=Counter)  # (fine, jsonl fine) -> count
    mismatch_iids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_checked": self.n,
            "n_coarse_mismatches": sum(self.coarse_mismatches.values()),
            "coarse_mismatches": {f"{a} -> {b}": c for (a, b), c in self.coarse_mismatches.items()},
            "n_fine_mismatches": sum(self.fine_mismatches.values()),
            "fine_mismatches": {f"{a} vs {b}": c for (a, b), c in self.fine_mismatches.items()},
        }


@dataclass
class SplitLoad:
    instances: list[Instance]
    label_check: LabelCheck
    ambiguous_joins: int
    missing_evidence_pids: list[str]


def load_split_raw(raw_dir: Path, split: str, docs: dict[str, SourceDocument]) -> SplitLoad:
    """All annotated citations of one official split (before deduplication)."""
    ann_dir = raw_dir / "annotations" / SPLITS[split] / "citations"
    claims = _read_jsonl(raw_dir / "multivers-format" / f"claims-{split}.jsonl")
    by_key: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for c in claims:
        by_key[(c["claim"], c["cited_doc_ids"][0] // 1000)].append(c)

    check = LabelCheck()
    ambiguous = 0
    missing: list[str] = []
    instances: list[Instance] = []
    for folder in sorted(p for p in ann_dir.iterdir() if p.is_dir()):
        ref_id = folder.name
        doc = docs[ref_id]
        pids = {p.pid for p in doc.passages}
        for path in sorted(folder.glob("*.json"), key=_citation_sort_key):
            ann = json.loads(path.read_text())
            fine = ann["label"]
            statement = citation_context(ann)
            iid = f"{ref_id}/{path.stem}"
            candidates = by_key.get((statement, article_number(ref_id)), [])
            if not candidates:
                raise ValueError(f"no multivers claim matches {iid}")
            if len(candidates) > 1:
                ambiguous += 1
                # Prefer a claim whose evidence labels agree with this file's fine label.
                agree = [c for c in candidates if _evidence_fine(c) <= {fine}]
                claim = (agree or candidates)[0]
            else:
                claim = candidates[0]
            candidates.remove(claim)

            evidence = [
                f"{doc_id}_{s}"
                for doc_id in sorted(claim["evidence"], key=int)
                for item in claim["evidence"][doc_id]
                for s in item["sentences"]
            ]
            evidence = list(dict.fromkeys(evidence))
            missing += [f"{iid}:{pid}" for pid in evidence if pid not in pids]

            gold = coarse_label(fine)
            implied = implied_jsonl_label(claim)
            check.n += 1
            if gold != implied:
                check.coarse_mismatches[(fine, implied)] += 1
                check.mismatch_iids.append(iid)
            for jf in _evidence_fine(claim) - {fine}:
                check.fine_mismatches[(fine, jf)] += 1

            instances.append(
                Instance(
                    iid=iid,
                    statement=statement,
                    context=ann["citing_paragraph"].strip(),
                    doc_id=ref_id,
                    gold_label=gold,
                    gold_evidence=evidence,
                    gold_fine_label=fine,
                )
            )
    leftover = sum(len(v) for v in by_key.values())
    if leftover:
        raise ValueError(f"{leftover} multivers claims in {split} matched no annotation file")
    return SplitLoad(instances, check, ambiguous, missing)


def _evidence_fine(claim: dict) -> set[str]:
    return {e["label"] for items in claim["evidence"].values() for e in items}


def _citation_sort_key(path: Path) -> tuple[str, int]:
    stem, _, n = path.stem.rpartition("_")
    return (stem, int(n)) if n.isdigit() else (path.stem, 0)


def deduplicate(instances: list[Instance]) -> tuple[list[Instance], list[dict]]:
    """Drop later copies of an identical (statement, cited article) pair; keep the first.

    The statement is compared after whitespace normalisation. Returns the kept instances and
    one record per dropped copy (with whether its gold label agrees with the kept copy).
    """
    seen: dict[tuple[str, str | None], Instance] = {}
    kept: list[Instance] = []
    dropped: list[dict] = []
    for inst in instances:
        key = (normalize_ws(inst.statement), inst.doc_id)
        first = seen.get(key)
        if first is None:
            seen[key] = inst
            kept.append(inst)
        else:
            dropped.append(
                {
                    "dropped": inst.iid,
                    "kept": first.iid,
                    "same_label": inst.gold_label == first.gold_label,
                    "same_fine_label": inst.gold_fine_label == first.gold_fine_label,
                    "labels": [first.gold_fine_label, inst.gold_fine_label],
                }
            )
    return kept, dropped


# --------------------------------------------------------------------------------------------
# Whole corpus
# --------------------------------------------------------------------------------------------


@dataclass
class CitationIntegrity:
    instances: dict[str, list[Instance]]  # deduplicated, by split
    raw_instances: dict[str, list[Instance]]  # before deduplication
    documents: dict[str, SourceDocument]
    article_split: dict[str, str]  # doc_id -> split
    duplicates: dict[str, list[dict]]
    label_checks: dict[str, LabelCheck]
    ambiguous_joins: dict[str, int]
    missing_evidence_pids: list[str]

    def instance_index(self) -> dict[str, Instance]:
        return {i.iid: i for split in self.instances.values() for i in split}


def load_citation_integrity(raw_dir: Path | str = DEFAULT_RAW) -> CitationIntegrity:
    raw_dir = Path(raw_dir)
    ann = raw_dir / "annotations"
    if not ann.is_dir():
        raise FileNotFoundError(
            f"{ann} not found; run `uv run python data/scripts/get_citation_integrity.py`"
        )
    article_split = _article_splits(raw_dir)
    docs = {ref: load_document(ann, split, ref) for ref, split in article_split.items()}
    out = CitationIntegrity({}, {}, docs, article_split, {}, {}, {}, [])
    for split in SPLITS:
        loaded = load_split_raw(raw_dir, split, docs)
        kept, dropped = deduplicate(loaded.instances)
        out.raw_instances[split] = loaded.instances
        out.instances[split] = kept
        out.duplicates[split] = dropped
        out.label_checks[split] = loaded.label_check
        out.ambiguous_joins[split] = loaded.ambiguous_joins
        out.missing_evidence_pids += loaded.missing_evidence_pids
    return out


def load_instances(
    split: str,
    *,
    raw_dir: Path | str = DEFAULT_RAW,
    splits_path: Path | str = DEFAULT_SPLITS,
    allow_test: bool = False,
) -> list[Instance]:
    """Instances of one split, in the order of ``data/splits.json`` (deduplicated).

    The test split is locked (plan §6.3): pass ``allow_test=True`` only from a ``--final`` run.
    """
    if split == "test" and not allow_test:
        raise PermissionError("the test split is locked; pass allow_test=True from a --final run")
    ids = json.loads(Path(splits_path).read_text())["splits"][split]
    index = {i.iid: i for i in load_citation_integrity(raw_dir).instances[split]}
    missing = [i for i in ids if i not in index]
    if missing:
        raise ValueError(f"{len(missing)} ids in splits.json not in the corpus, e.g. {missing[0]}")
    return [index[i] for i in ids]


def load_documents(raw_dir: Path | str = DEFAULT_RAW) -> dict[str, SourceDocument]:
    raw_dir = Path(raw_dir)
    return {
        ref: load_document(raw_dir / "annotations", split, ref)
        for ref, split in _article_splits(raw_dir).items()
    }


def _article_splits(raw_dir: Path) -> dict[str, str]:
    """ref_id -> split, from the per-split references_sentence folders."""
    return {
        p.stem: split
        for split, folder in SPLITS.items()
        for p in sorted((raw_dir / "annotations" / folder / "references_sentence").glob("*.json"))
    }


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------


def _count(values, order) -> dict[str, int]:
    c = Counter(values)
    return {k: c.get(k, 0) for k in order} | {k: v for k, v in c.items() if k not in order}


def dataset_stats(ci: CitationIntegrity) -> dict:
    per_split = {}
    for split in SPLITS:
        insts = ci.instances[split]
        doc_ids = sorted({i.doc_id for i in insts})
        docs = [ci.documents[d] for d in doc_ids]
        with_ev = [i for i in insts if i.gold_evidence]
        in_abs_any = in_abs_all = 0
        for i in with_ev:
            abs_ids = abstract_pids(ci.documents[i.doc_id])
            hits = [p in abs_ids for p in i.gold_evidence]
            in_abs_any += any(hits)
            in_abs_all += all(hits)
        per_split[split] = {
            "instances_raw": len(ci.raw_instances[split]),
            "duplicates_dropped": len(ci.duplicates[split]),
            "instances": len(insts),
            "articles": len(doc_ids),
            "coarse_labels": _count((i.gold_label for i in insts), LABELS),
            "fine_labels": _count((i.gold_fine_label for i in insts), FINE_LABELS),
            "articles_with_marked_abstract": sum(bool(abstract_pids(d)) for d in docs),
            "instances_with_gold_evidence": len(with_ev),
            "gold_evidence_in_abstract_any": in_abs_any,
            "gold_evidence_in_abstract_all": in_abs_all,
            "mean_gold_evidence_sentences": round(
                sum(len(i.gold_evidence) for i in with_ev) / max(len(with_ev), 1), 2
            ),
            "mean_sentences_per_article": round(
                sum(len(d.passages) for d in docs) / max(len(docs), 1), 1
            ),
        }

    raw_fine = Counter(i.gold_fine_label for s in ci.raw_instances.values() for i in s)
    reproduced = {
        k: raw_fine.get(k, 0) + (raw_fine.get("INDIRECT_NOT_REVIEW", 0) if k == "INDIRECT" else 0)
        for k in PAPER_TABLE1
        if k != "TOTAL"
    }
    reproduced["TOTAL"] = sum(raw_fine.values())
    return {
        "source": "Citation-Integrity (Sarol et al., 2024), official splits",
        "fine_to_coarse": FINE_TO_COARSE,
        "splits": per_split,
        "totals": {
            "instances_raw": sum(len(s) for s in ci.raw_instances.values()),
            "instances": sum(len(s) for s in ci.instances.values()),
            "articles": len(ci.documents),
        },
        "paper_table1": {
            "paper": PAPER_TABLE1,
            "reproduced": reproduced,
            "matches": reproduced == PAPER_TABLE1,
        },
        "label_check": {s: c.as_dict() for s, c in ci.label_checks.items()},
        "ambiguous_joins": ci.ambiguous_joins,
        "missing_evidence_pids": len(ci.missing_evidence_pids),
        "duplicates": ci.duplicates,
    }
