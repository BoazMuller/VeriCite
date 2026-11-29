"""Abstracts of the 100 cited articles for the E2 abstract-only arm (plan §4.1).

    uv run python data/scripts/get_abstracts.py [--out data/abstracts.json]

* Articles whose corpus text marks an ``## Abstract`` section (85 of 100): source "corpus",
  the corpus sentences and their passage ids are kept, so gold evidence ids still match.
* The others (15): by PMC id, NCBI idconv -> PMID -> PubMed efetch XML (labelled AbstractText
  parts joined as "LABEL: text"), falling back to OpenAlex ``works/pmcid:...``, whose abstract
  is rebuilt from ``abstract_inverted_index``. Fetched abstracts are split into sentences with
  pysbd and get pids ``abs_<i>``.

The contact address for the NCBI ``email`` and OpenAlex ``mailto`` parameters comes from
``UNPAYWALL_EMAIL`` in the env file (loaded with python-dotenv); the script stops with a clear
message if it is missing and never prints it. Requests carry a generic tool name and are
rate-limited to at most 3 per second (NCBI's limit without an API key).

Output ``data/abstracts.json``::

    {"meta": {...}, "abstracts": {doc_id: {source, pmcid, pmid, text, sentences: [{pid, text}]}}}
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "abstracts.json"
TOOL = "citation-abstract-fetch"  # generic tool name for NCBI's `tool` parameter
IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OPENALEX = "https://api.openalex.org/works/pmcid:{pmcid}"


class RateLimiter:
    """At most ``per_second`` calls per second."""

    def __init__(
        self,
        per_second: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.interval = 1.0 / per_second
        self.clock = clock
        self.sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        now = self.clock()
        if self._last is not None and now - self._last < self.interval:
            self.sleep(self.interval - (now - self._last))
            now = self.clock()
        self._last = now


class Fetcher:
    def __init__(self, client: httpx.Client, email: str, limiter: RateLimiter | None = None):
        self.client = client
        self.email = email
        self.limiter = limiter or RateLimiter()

    def _get(self, url: str, params: dict[str, Any]) -> httpx.Response:
        self.limiter.wait()
        r = self.client.get(url, params=params)
        r.raise_for_status()
        return r

    def pmid_for(self, pmcid: str) -> str | None:
        r = self._get(IDCONV, {"ids": pmcid, "format": "json", "tool": TOOL, "email": self.email})
        for rec in r.json().get("records", []):
            if rec.get("pmid"):
                return str(rec["pmid"])
        return None

    def pubmed_abstract(self, pmid: str) -> str | None:
        r = self._get(
            EFETCH,
            {"db": "pubmed", "id": pmid, "retmode": "xml", "tool": TOOL, "email": self.email},
        )
        return parse_pubmed_abstract(r.text)

    def openalex_abstract(self, pmcid: str) -> str | None:
        r = self._get(OPENALEX.format(pmcid=pmcid), {"mailto": self.email})
        return rebuild_inverted_index(r.json().get("abstract_inverted_index"))

    def fetch(self, pmcid: str) -> dict[str, Any]:
        """{source, pmid, text} for one article; source None if nothing was found."""
        pmid = text = None
        source = None
        try:
            pmid = self.pmid_for(pmcid)
            if pmid:
                text = self.pubmed_abstract(pmid)
                source = "pubmed" if text else None
        except httpx.HTTPError as e:
            print(f"  {pmcid}: NCBI failed ({type(e).__name__}); trying OpenAlex", file=sys.stderr)
        if not text:
            try:
                text = self.openalex_abstract(pmcid)
                source = "openalex" if text else None
            except httpx.HTTPError as e:
                print(f"  {pmcid}: OpenAlex failed ({type(e).__name__})", file=sys.stderr)
        return {"source": source, "pmid": pmid, "text": text}


def parse_pubmed_abstract(xml_text: str) -> str | None:
    """Join the AbstractText parts of a PubMed efetch record; labelled parts as "LABEL: text"."""
    root = ET.fromstring(xml_text)
    parts = []
    for node in root.iter("AbstractText"):
        text = " ".join("".join(node.itertext()).split())
        if not text:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts) or None


def rebuild_inverted_index(index: dict[str, list[int]] | None) -> str | None:
    """OpenAlex abstract_inverted_index {word: [positions]} -> text."""
    if not index:
        return None
    words: dict[int, str] = {}
    for word, positions in index.items():
        for p in positions:
            words[p] = word
    return " ".join(words[i] for i in sorted(words)) or None


def corpus_entry(doc) -> dict[str, Any] | None:
    from vericite.data.citation_integrity import ABSTRACT, pmcid_of
    from vericite.fetch.index import retrievable_passages

    ps = [p for p in retrievable_passages(doc) if p.section == ABSTRACT]
    if not ps:
        return None
    return {
        "source": "corpus",
        "pmcid": pmcid_of(doc.doc_id),
        "pmid": None,
        "text": " ".join(p.text for p in ps),
        "sentences": [{"pid": p.pid, "text": p.text} for p in ps],
    }


def fetched_entry(pmcid: str | None, got: dict[str, Any]) -> dict[str, Any]:
    from vericite.fetch.segment import split_sentences

    text = got.get("text")
    return {
        "source": got.get("source"),
        "pmcid": pmcid,
        "pmid": got.get("pmid"),
        "text": text,
        "sentences": [
            {"pid": f"abs_{i}", "text": s} for i, s in enumerate(split_sentences(text or ""))
        ],
    }


def build_abstracts(docs: dict, fetcher: Fetcher | None) -> dict[str, Any]:
    from vericite.data.citation_integrity import pmcid_of

    out: dict[str, dict[str, Any]] = {}
    for doc_id in sorted(docs):
        entry = corpus_entry(docs[doc_id])
        if entry is None:
            pmcid = pmcid_of(doc_id)
            got = fetcher.fetch(pmcid) if fetcher is not None and pmcid else {}
            entry = fetched_entry(pmcid, got)
            print(f"{doc_id}: {entry['source'] or 'NOT FOUND'}", flush=True)
        out[doc_id] = entry
    return {
        "meta": {
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "n_articles": len(out),
            "sources": dict(Counter(str(e["source"]) for e in out.values())),
            "note": "corpus = Abstract section of the Citation-Integrity text (pids kept); "
            "pubmed = efetch AbstractText; openalex = rebuilt abstract_inverted_index",
        },
        "abstracts": out,
    }


def contact_email() -> str | None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return os.environ.get("UNPAYWALL_EMAIL") or None


def main(argv: list[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    email = contact_email()
    if not email:
        print(
            "UNPAYWALL_EMAIL is not set. Add it to the env file in the repo root "
            "(see .env.example); it is sent as the contact address to NCBI and OpenAlex.",
            file=sys.stderr,
        )
        return 2
    from vericite.data.citation_integrity import load_documents

    docs = load_documents()
    with httpx.Client(
        transport=transport,
        timeout=30,
        follow_redirects=True,
        headers={"User-Agent": f"{TOOL}/0.1"},
    ) as client:
        data = build_abstracts(docs, Fetcher(client, email))
    Path(args.out).write_text(json.dumps(data, indent=1))
    print(f"wrote {args.out}: {data['meta']['sources']}")
    missing = [d for d, e in data["abstracts"].items() if not e["text"]]
    if missing:
        print(f"no abstract found for {len(missing)} articles: {missing}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
