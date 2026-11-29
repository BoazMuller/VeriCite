"""Offline stand-ins for the embedders, reranker, NLI model and Anthropic client (no model
downloads and no API calls in unit tests)."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import threading
from collections.abc import Callable, Sequence
from types import SimpleNamespace

import anthropic  # tests may import it; src/ may not, except verify/llm.py
import httpx2
import numpy as np
from anthropic.types import Message
from anthropic.types.messages import MessageBatchIndividualResponse

from vericite.retrieval.dense import l2_normalize


def _bow(text: str, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for tok in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    return v


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic, fast, and similar texts score high."""

    def __init__(self, name: str = "fake/bge-small-en-v1.5", dim: int = 64, prefix: str = ""):
        self.name = name
        self.dim = dim
        self.prefix = prefix
        self.passage_calls = 0
        self.query_calls = 0

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        self.passage_calls += 1
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([_bow(t, self.dim) for t in texts]))

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.query_calls += 1
        return l2_normalize(np.stack([_bow(self.prefix + t, self.dim) for t in texts]))


class FakeReranker:
    """Scores by word overlap with the query; records how many pairs it scored."""

    name = "fake/reranker"

    def __init__(self):
        self.pairs = 0

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        self.pairs += len(texts)
        q = set(re.findall(r"\w+", query.lower()))
        return np.array([len(q & set(re.findall(r"\w+", t.lower()))) for t in texts], dtype=float)


# --------------------------------------------------------------------------------------------
# Anthropic client stand-in (tests never call the API)
# --------------------------------------------------------------------------------------------

PID_LINE = re.compile(r"^(\S+) \[[^\]]*\]: ", re.MULTILINE)


def message_dict(
    payload: dict | str,
    *,
    stop_reason: str = "end_turn",
    input_tokens: int = 1200,
    output_tokens: int = 400,
    thinking_tokens: int = 250,
    cache_read: int = 0,
    cache_write: int = 0,
    model: str = "claude-haiku-5-5",
    refusal_category: str | None = None,
) -> dict:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    d = {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": text},
        ],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
            "cache_creation": {
                "ephemeral_5m_input_tokens": cache_write,
                "ephemeral_1h_input_tokens": 0,
            },
            "output_tokens_details": {"thinking_tokens": thinking_tokens},
        },
    }
    if refusal_category is not None:
        d["stop_details"] = {"type": "refusal", "category": refusal_category, "explanation": "x"}
    return d


def make_message(payload: dict | str, **kw) -> Message:
    return Message.model_validate(message_dict(payload, **kw))


def sample_payload(
    label: str = "ACCURATE",
    pids: list[str] | None = None,
    confidence: int = 80,
    error_type: str | None = None,
) -> dict:
    return {
        "label": label,
        "evidence_pids": pids or [],
        "error_type": error_type or ("none" if label == "ACCURATE" else "not_addressed"),
        "rationale": "fake rationale",
        "verbal_confidence": confidence,
    }


def rate_limit_error() -> anthropic.RateLimitError:
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.RateLimitError(
        "rate limited", response=httpx2.Response(429, request=req), body=None
    )


def bad_request_error() -> anthropic.BadRequestError:
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.BadRequestError(
        "bad request", response=httpx2.Response(400, request=req), body=None
    )


def prompt_pids(params: dict) -> list[str]:
    texts = [b.get("text", "") for b in params.get("system", [])]
    texts += [m["content"] for m in params["messages"]]
    return PID_LINE.findall("\n".join(texts))


def default_responder(params: dict, n: int) -> Message:
    """A valid VerifierSample citing the first evidence id; label varies with the call index."""
    pids = prompt_pids(params)
    label = ("ACCURATE", "ACCURATE", "NOT_ACCURATE", "ACCURATE", "IRRELEVANT")[n % 5]
    return make_message(sample_payload(label, pids[:1], confidence=60 + (n * 7) % 40))


class _FakeBatches:
    def __init__(self, parent: FakeAnthropic):
        self.parent = parent
        self.store: dict[str, dict] = {}
        self._ids = itertools.count(1)

    def create(self, requests):
        reqs = list(requests)
        self.parent.batch_requests.append(reqs)
        bid = f"msgbatch_{next(self._ids):03d}"
        results = []
        for r in reqs:
            out = self.parent.next_outcome(r["params"])
            if isinstance(out, Message):
                res = {"type": "succeeded", "message": out.model_dump(mode="json")}
            elif isinstance(out, tuple):  # ("errored", error type)
                res = {
                    "type": "errored",
                    "error": {"type": "error", "error": {"type": out[1], "message": "x"}},
                }
            elif out in ("errored",):
                res = {
                    "type": "errored",
                    "error": {"type": "error", "error": {"type": "api_error", "message": "x"}},
                }
            elif out in ("expired", "canceled"):
                res = {"type": out}
            else:
                raise AssertionError(f"bad batch outcome {out!r}")
            results.append({"custom_id": r["custom_id"], "result": res})
        self.store[bid] = {"results": results, "polls": self.parent.polls_before_end}
        return SimpleNamespace(id=bid, processing_status="in_progress")

    def retrieve(self, bid):
        b = self.store[bid]
        self.parent.retrieves += 1
        if self.parent.crash_on_retrieve:
            self.parent.crash_on_retrieve = False
            raise KeyboardInterrupt("simulated crash while polling")
        status = "ended" if b["polls"] <= 0 else "in_progress"
        b["polls"] -= 1
        n = len(b["results"])
        counts = SimpleNamespace(
            processing=0 if status == "ended" else n,
            succeeded=n if status == "ended" else 0,
            errored=0,
            expired=0,
            canceled=0,
        )
        return SimpleNamespace(id=bid, processing_status=status, request_counts=counts)

    def results(self, bid):
        # Results arrive in any order: return them reversed.
        return [
            MessageBatchIndividualResponse.model_validate(r)
            for r in reversed(self.store[bid]["results"])
        ]


class _FakeMessages:
    def __init__(self, parent: FakeAnthropic):
        self.parent = parent
        self.batches = _FakeBatches(parent)

    def create(self, **params):
        self.parent.calls.append(params)
        out = self.parent.next_outcome(params)
        if isinstance(out, BaseException):
            raise out
        return out


class FakeAnthropic:
    """Scripted stand-in for ``anthropic.Anthropic``.

    ``outcomes`` are consumed in order (a Message, an exception for messages.create, or
    "errored" / ("errored", type) / "expired" / "canceled" for batch items); after that the
    ``responder(params, n)`` answers.
    """

    def __init__(
        self,
        outcomes: list | None = None,
        responder: Callable[[dict, int], Message] = default_responder,
        polls_before_end: int = 1,
    ):
        self.outcomes = list(outcomes or [])
        self.responder = responder
        self.polls_before_end = polls_before_end
        self.calls: list[dict] = []
        self.batch_requests: list[list[dict]] = []
        self.retrieves = 0
        self.crash_on_retrieve = False
        self._n = itertools.count()
        self._lock = threading.Lock()
        self.messages = _FakeMessages(self)

    def next_outcome(self, params: dict):
        with self._lock:
            n = next(self._n)
            if self.outcomes:
                return self.outcomes.pop(0)
        return self.responder(params, n)


class FakeNLIModel:
    """CrossEncoder stand-in: logits favour entailment when premise and hypothesis share words."""

    def __init__(self, order=("contradiction", "entailment", "neutral")):
        self.order = order
        self.calls = 0

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        self.calls += 1
        out = []
        for premise, hyp in pairs:
            p = set(re.findall(r"\w+", premise.lower()))
            h = set(re.findall(r"\w+", hyp.lower()))
            overlap = len(p & h) / max(len(h), 1)
            score = {"entailment": 3 * overlap, "neutral": 1.0 - overlap, "contradiction": 0.2}
            out.append([score[name] for name in self.order])
        return np.asarray(out)
