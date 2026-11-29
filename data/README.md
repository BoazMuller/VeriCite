# Data

- **Citation-Integrity** (Sarol et al., 2024, MIT licence): https://github.com/ScienceNLP-Lab/Citation-Integrity
  - `uv run python data/scripts/get_citation_integrity.py` downloads it into
    `raw/citation_integrity/` at a pinned commit (`e982395`, checked 29 Nov 2026). It also unzips
    `annotations.zip` (skipping `__MACOSX`) and writes `SOURCE.json` with URLs, sha256 hashes and
    line counts. `raw/` is not committed.
  - `uv run python data/scripts/make_splits.py` writes `splits.json` (instance ids only, committed)
    and `../results/dataset_stats.json`, and prints the statistics.
  - Loader: `vericite.data.citation_integrity` (`load_instances("dev")`, `load_documents()`).
    The test split is locked unless you pass `allow_test=True` (only from a `--final` run).
  - `uv run python data/scripts/get_abstracts.py` writes `abstracts.json` for the E2
    abstract-only arm: the corpus Abstract section where it exists (85 articles, passage ids
    kept), otherwise the PubMed abstract (NCBI idconv -> efetch) with an OpenAlex fallback. It
    needs `UNPAYWALL_EMAIL` in the env file (sent as the contact address, never printed). Until it
    has been run, the abstract arm excludes the citations of the 15 articles without one.
- `demo/`: `planted_errors.{tex,bib}`, a short review citing 14 open-access biomedical papers (16 citations) with three planted errors; `demo/README.md` is the answer key. Thesis files stay local and are never committed.

## What the corpus files are, and which we use

| File | Content | Used? |
|---|---|---|
| `annotations/<Split>/citations/<ref_id>/<citing>_<n>.json` | One file per annotated citation: citing paragraph, citation-context spans, evidence spans, **fine label**. 2,141 / 316 / 606 = **3,063** | **Instances** |
| `multivers-format/claims-<split>.jsonl` | SciFact format, one row per citation: `claim` (= citation context), gold evidence as `{paragraph id: [{sentences, label}]}` | **Gold evidence** (joined on claim text + cited article) |
| `annotations/<Split>/references_sentence/<ref_id>.json` | Cited article, one line per paragraph, sentence-split (identical to `multivers-format/corpus.jsonl`) | **Passages** |
| `annotations/<Split>/references/<ref_id>.txt` | Same article as Markdown, with headings | **Sections**, abstract |
| `Data/{train,dev,test}.jsonl` | 2,143 / 317 / 606 citing paragraphs as `sentences` + 0/1 `labels`: the citation-context identification task | No (no accuracy labels) |

- One `Instance` = one citing statement x one cited article. `iid = "<ref_id>/<citing file stem>"`,
  `doc_id = ref_id` (e.g. `001_PMC2811155`).
- `statement` = the citation context as the authors built it (`bm25t5.ipynb`). It keeps the
  markers: `<|cit|>` is the target citation, `<|multi_cit|>` the target inside a multi-citation, and
  `<|other_cit|>` any other citation. `context` = the full citing paragraph.
- `gold_evidence` = passage ids `"<par_id>_<sentence index>"`. It is empty for IRRELEVANT and for
  most ETIQUETTE citations.
- Passage `section` comes from the Markdown headings. Sentences under `## Abstract` get
  `"Abstract"`; 85 of 100 articles mark an abstract this way. The other 15 need real abstracts from
  PubMed/OpenAlex for the E2 abstract-only arm (plan §4.1).

## Labels

Fine to coarse, following Sarol et al. §2.5.3:

| Coarse | Fine |
|---|---|
| ACCURATE | ACCURATE, INDIRECT, INDIRECT_NOT_REVIEW |
| NOT_ACCURATE | CONTRADICT, NOT_SUBSTANTIATE, OVERSIMPLIFY, MISQUOTE, ETIQUETTE |
| IRRELEVANT | IRRELEVANT |

- The paper does not name `INDIRECT_NOT_REVIEW`. Its Table 1 counts it under INDIRECT
  (48 + 34 = 82), so it maps to ACCURATE.
- With that merge, the fine-label counts reproduce Table 1 exactly (total 3,063).
- **Check against the jsonl files.** The SciFact files hold only *fine* labels, and only inside
  evidence. Under the SciFact convention a claim with no evidence is NEI (IRRELEVANT).
  - The fine labels agree with the annotation files everywhere (0 mismatches).
  - The only coarse disagreement is **ETIQUETTE without evidence** (300 / 37 / 70 in
    train / dev / test). The paper maps ETIQUETTE to NOT_ACCURATE, while the jsonl structure reads
    these as NEI.
  - We follow the paper, so the published scores stay comparable.

## Deduplication

Identical (statement, cited article) pairs are compared after whitespace normalisation, and the
first copy is kept. Two pairs were dropped, both in train and both with the same label. Final
counts: 2,139 / 316 / 606 instances over 70 / 10 / 20 articles.
