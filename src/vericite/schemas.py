"""Pydantic data structures (plan §2.4).

Field names and types follow the plan exactly. Constraints that the API's structured-outputs
feature may not support in a JSON schema (e.g. numeric ranges) are enforced with validators,
so the generated schema stays plain and validation still happens client side.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator

Label = Literal["ACCURATE", "NOT_ACCURATE", "IRRELEVANT"]
LABELS: tuple[str, ...] = ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT")

ErrorType = Literal[
    "none",
    "overstatement",
    "numeric",
    "contradiction",
    "wrong_population",
    "misattribution",
    "not_addressed",
    "other",
]


class Passage(BaseModel):
    pid: str
    text: str
    section: str | None = None


class SourceDocument(BaseModel):
    doc_id: str
    title: str | None = None
    passages: list[Passage]
    # "none": nothing was found (coverage "unverifiable"); added to the plan's list in session 6
    # "user_pdf": a PDF the user uploaded for a reference without open access (plan §14)
    origin: Literal[
        "dataset", "unpaywall", "pmc", "arxiv", "oa_link", "abstract_only", "none", "user_pdf"
    ]
    coverage: Literal["full_text", "abstract_only", "unverifiable"]
    oa_url: str | None = None
    oa_version: str | None = None  # Unpaywall publishedVersion / acceptedVersion / submittedVersion


class BibRef(BaseModel):
    key: str
    title: str | None = None
    authors: list[str] = []
    year: int | None = None
    doi: str | None = None


class Instance(BaseModel):
    iid: str
    statement: str
    context: str | None = None
    cite_key: str | None = None
    bib: BibRef | None = None
    doc_id: str | None = None
    gold_label: str | None = None
    gold_evidence: list[str] | None = None
    gold_fine_label: str | None = None  # corpus fine label (CONTRADICT, MISQUOTE, ...); A1 only


class Resolution(BaseModel):
    cite_key: str
    status: Literal["doi", "search_match", "agent_match", "unresolved"]
    doi: str | None = None
    title: str | None = None
    oa_urls: list[str] = []
    reason: str | None = None
    tool_calls: int = 0
    # Added in session 6 (additive): the resolved work's year, shown next to the bib entry, and
    # its other identifiers (openalex, pmcid, pmid, arxiv, s2), used by the fetch chain.
    year: int | None = None
    ids: dict[str, str] = {}


class ResolutionAnswer(BaseModel):  # step 2b output: the resolution agent's final answer
    status: Literal["match", "unresolved"]
    candidate_id: str | None  # id of the chosen candidate exactly as shown in a tool result
    reason: str  # why this candidate is the cited work (or why none is)
    mismatch_explanation: str | None  # why a title or year difference is acceptable; else null


class EvidenceCheck(BaseModel):  # step 5 output, one per round
    sufficient: bool
    missing: str | None = None  # what information is missing
    query: str | None = None  # new search query if not sufficient


class SearchTrace(BaseModel):
    rounds: list[tuple[str, list[str]]] = []  # (query, retrieved pids) per round
    final_pids: list[str] = []


class VerifierSample(BaseModel):
    label: Label
    evidence_pids: list[str]  # validated against the final evidence pids by the verifier
    error_type: ErrorType
    rationale: str
    verbal_confidence: int  # 0-100: the model's stated confidence in its label (E4 source i)

    @field_validator("verbal_confidence")
    @classmethod
    def _in_range(cls, v: int) -> int:
        if not 0 <= v <= 100:
            raise ValueError(f"verbal_confidence must be in 0..100, got {v}")
        return v


class Verdict(BaseModel):
    iid: str
    label: str | None
    confidence: float
    distribution: dict[str, float]
    verbal_confidence: float  # mean verbal confidence of the samples agreeing with the majority
    samples: list[VerifierSample]
    evidence: list[Passage]
    trace: SearchTrace
    coverage: str  # copied from SourceDocument, shown in the UI
    model: str
    effort: str
    cost_usd: float
    latency_s: float
