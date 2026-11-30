"""Anthropic client: cache, cost, effort, structured outputs, Batch API.

Plan §2.3, §2.7; decisions D2-D4, D16.

This is the only module that imports ``anthropic`` (``tests/test_budget.py`` checks it). Every
paid request goes through :class:`LLMClient`, which calls ``SpendGuard.authorize(run_id, worst)``
before each request or batch submission and ``SpendGuard.record(...)`` for each billed result.

Request shape (the only one ever sent, identical for ``messages.create`` and batch ``params``)::

    model, max_tokens, system, messages=[{"role": "user", "content": user}, *history],
    [tools=[...],]
    output_config={"effort": "medium", "format": {"type": "json_schema", "schema": ...}}

No ``thinking`` (adaptive thinking is the default on these models), no ``temperature`` /
``top_p`` / ``top_k``, no ``tool_choice`` (``auto`` is the default; forced tool choice is not
used) and no ``fallbacks``.

Client-side tool use (the resolution agent, step 2b): a request may carry ``tools`` (strict
JSON-schema tool definitions) and ``history`` (the earlier turns: assistant content blocks,
thinking blocks included and unchanged, and user ``tool_result`` blocks). A response with
``stop_reason == "tool_use"`` is a valid turn; its tool calls are returned in
``LLMResult.tool_calls`` and its content blocks in ``LLMResult.content`` for the next turn.
:meth:`LLMClient.run_tool_loop` runs the loop with a hard cap on executed tool calls. Every turn
is one ordinary request: cached by (model, effort, prompt hash of the whole conversation so far,
sample 0), authorized by the spend guard before it is sent and recorded after. Tool-use requests
always use the standard API (the loop is sequential). Requests without tools and history hash
exactly as before.

Cache (SQLite, default ``~/.vericite/llm_cache.sqlite``): a sample is keyed by
``(model, effort, prompt_hash, sample_idx)``; only valid samples are cached, and a cached sample
is never requested again (it costs $0). Every try is logged in ``attempts``; batches are
persisted right after ``batches.create`` returns, so a crashed or interrupted run resumes by
collecting its open batches instead of resubmitting them.

``estimate()`` works offline: no SDK client, no key, no writes.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import random
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

import anthropic
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from vericite.schemas import EvidenceCheck, ResolutionAnswer, VerifierSample
from vericite.verify.budget import (
    BudgetExceeded,
    SpendGuard,
    SpendNotApproved,
    Usage,
    cost_usd,
    load_config,
)

ALLOWED_MODELS: tuple[str, ...] = ("claude-haiku-5-5", "claude-sonnet-5-5")
ALLOWED_EFFORTS: tuple[str, ...] = ("medium",)  # D4: medium for every call
OUTPUT_MODELS: dict[str, type[BaseModel]] = {
    "VerifierSample": VerifierSample,
    "EvidenceCheck": EvidenceCheck,
    "ResolutionAnswer": ResolutionAnswer,
}
DEFAULT_CACHE_DB = "~/.vericite/llm_cache.sqlite"
BILLED = ("valid", "invalid")  # attempt statuses that cost money
API_FAILURES = ("api_error", "errored", "expired", "canceled")


class LLMRejected(RuntimeError):
    """A non-retryable API error (4xx other than 408/409/429)."""


@functools.cache
def output_schema(name: str) -> dict[str, Any]:
    """JSON schema sent as ``output_config.format`` for a registered Pydantic output model."""
    if name not in OUTPUT_MODELS:
        raise KeyError(f"unknown output model {name!r}; register it in OUTPUT_MODELS")
    return anthropic.transform_schema(OUTPUT_MODELS[name])


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class CacheKey(NamedTuple):
    model: str
    effort: str
    prompt_hash: str
    sample_idx: int


class ToolCall(BaseModel):
    """One client-side tool call requested by the model."""

    id: str
    name: str
    input: dict[str, Any]


class LLMRequest(BaseModel):
    """One sample of one prompt (or one turn of a tool-use conversation)."""

    model_config = ConfigDict(frozen=True)

    task: str  # "verifier", "evidence_check", "resolution"
    model: str
    effort: str = "medium"
    system: tuple[dict[str, Any], ...] = ()  # text blocks; a block may carry cache_control
    user: str
    output_model: str  # registry name -> Pydantic class
    max_tokens: int = 4096
    sample_idx: int = 0
    prompt_version: str = ""  # part of the prompt hash: bumping it invalidates the cache
    history: tuple[dict[str, Any], ...] = ()  # earlier turns of a tool-use conversation
    tools: tuple[dict[str, Any], ...] = ()  # client-side tool definitions (strict schemas)

    @field_validator("model")
    @classmethod
    def _model_allowed(cls, v: str) -> str:
        if v not in ALLOWED_MODELS:
            raise ValueError(f"model {v!r} not allowed; use one of {ALLOWED_MODELS}")
        return v

    @field_validator("effort")
    @classmethod
    def _effort_allowed(cls, v: str) -> str:
        if v not in ALLOWED_EFFORTS:
            raise ValueError(f"effort {v!r} not allowed; effort is fixed at medium (D4)")
        return v

    @field_validator("output_model")
    @classmethod
    def _output_known(cls, v: str) -> str:
        if v not in OUTPUT_MODELS:
            raise ValueError(f"unknown output model {v!r}")
        return v

    @field_validator("max_tokens", "sample_idx")
    @classmethod
    def _non_negative(cls, v: int, info) -> int:
        if v < (1 if info.field_name == "max_tokens" else 0):
            raise ValueError(f"{info.field_name} out of range: {v}")
        return v

    def model_copy(self, *, update: dict[str, Any] | None = None, deep: bool = False):
        """Copies with changes are rebuilt, so validators run and cached hashes are fresh."""
        if update:
            return type(self)(**(self.model_dump() | update))
        return super().model_copy(deep=deep)

    @cached_property
    def prompt_hash(self) -> str:
        """sha256 of the canonical prompt (system, user, schema, prompt version).

        max_tokens, model and sample index are not part of it: they are in the cache key or
        do not change what is asked.
        """
        payload: dict[str, Any] = {
            "system": list(self.system),
            "user": self.user,
            "schema": output_schema(self.output_model),
            "prompt_version": self.prompt_version,
        }
        # Only tool-use requests carry these keys, so every other request hashes as before.
        if self.tools:
            payload["tools"] = list(self.tools)
        if self.history:
            payload["history"] = list(self.history)
        return hashlib.sha256(_canonical(payload).encode()).hexdigest()

    @property
    def key(self) -> CacheKey:
        return CacheKey(self.model, self.effort, self.prompt_hash, self.sample_idx)

    @cached_property
    def prompt_chars(self) -> int:
        schema_chars = len(_canonical(output_schema(self.output_model)))
        extra = (len(_canonical(list(self.tools))) if self.tools else 0) + (
            len(_canonical(list(self.history))) if self.history else 0
        )
        return (
            sum(len(b.get("text", "")) for b in self.system) + len(self.user) + schema_chars + extra
        )

    @cached_property
    def cached_chars(self) -> int:
        return sum(len(b.get("text", "")) for b in self.system if b.get("cache_control"))

    def params(self) -> dict[str, Any]:
        """The request body: the same dict goes to messages.create and to batch params."""
        p: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens}
        if self.system:
            p["system"] = [dict(b) for b in self.system]
        p["messages"] = [{"role": "user", "content": self.user}, *(dict(m) for m in self.history)]
        if self.tools:
            p["tools"] = [dict(t) for t in self.tools]
        p["output_config"] = {
            "effort": self.effort,
            "format": {"type": "json_schema", "schema": output_schema(self.output_model)},
        }
        return p


@dataclass
class LLMResult:
    key: CacheKey
    parsed: BaseModel | None = None
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    thinking_tokens: int = 0
    cost_usd: float = 0.0  # what the sample cost when it was drawn (0 never means "free")
    batch: bool = False
    stop_reason: str | None = None
    valid: bool = False
    error: str | None = None
    attempts: int = 0
    latency_s: float | None = None
    from_cache: bool = False  # True: served from the cache in this run, so it cost $0 now
    tool_calls: list[ToolCall] = field(default_factory=list)  # a tool-use turn's calls
    content: list[dict[str, Any]] = field(default_factory=list)  # tool-use requests only


@dataclass
class ToolLoopResult:
    """Outcome of :meth:`LLMClient.run_tool_loop`."""

    final: BaseModel | None  # the validated final answer; None if the loop did not finish
    turns: list[LLMResult]
    tool_calls: int  # tool calls actually executed (never more than the cap)
    stop: str  # "answered" | "turn_failed" | "tool_cap" | "max_turns"
    error: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)  # the history after the loop

    @property
    def cost_usd(self) -> float:
        return sum(t.cost_usd for t in self.turns if not t.from_cache)

    @property
    def latency_s(self) -> float:
        return sum(t.latency_s or 0.0 for t in self.turns)


@dataclass
class Estimate:
    n_calls: int
    n_cached: int
    n_to_call: int
    input_tokens_expected: int
    input_tokens_worst: int
    output_tokens_expected: int
    output_tokens_worst: int
    output_source: str  # "assumed" | "measured n=..."
    # {"standard"|"batch": {"expected"|"expected_no_cache_hits"|"worst": usd}}. "expected"
    # assumes prompt-cache reads after the first request per cached prefix (full-paper arm).
    usd: dict[str, dict[str, float]]
    prompt_chars_mean: float = 0.0
    assumptions: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def usage_from_api(u: Any) -> tuple[Usage, int]:
    """budget.Usage and thinking tokens from an SDK ``usage`` object."""
    if u is None:
        return Usage(), 0
    cc = getattr(u, "cache_creation", None)
    if cc is not None:
        w5 = getattr(cc, "ephemeral_5m_input_tokens", 0) or 0
        w1 = getattr(cc, "ephemeral_1h_input_tokens", 0) or 0
    else:
        w5, w1 = getattr(u, "cache_creation_input_tokens", 0) or 0, 0
    details = getattr(u, "output_tokens_details", None)
    thinking = (getattr(details, "thinking_tokens", 0) or 0) if details is not None else 0
    usage = Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_write_5m_tokens=w5,
        cache_write_1h_tokens=w1,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
    )
    return usage, thinking


def parse_message(msg: Any, output_model: str) -> tuple[BaseModel | None, str, bool, str | None]:
    """(parsed, text, valid, error) for one response. Thinking blocks are ignored.

    ``stop_reason == "max_tokens"`` is invalid ("truncated"); ``"refusal"`` is invalid with its
    category. Otherwise the text is validated with the Pydantic model (client-side validators
    run here).
    """
    text = "".join(
        getattr(b, "text", "")
        for b in getattr(msg, "content", [])
        if getattr(b, "type", "") == "text"
    )
    stop = getattr(msg, "stop_reason", None)
    if stop == "max_tokens":
        return None, text, False, "truncated"
    if stop == "tool_use":
        if tool_calls_of(msg):
            return None, text, True, None
        return None, text, False, "tool_use without a tool call"
    if stop == "refusal":
        details = getattr(msg, "stop_details", None)
        category = getattr(details, "category", None) if details is not None else None
        return None, text, False, f"refusal:{category}"
    try:
        return OUTPUT_MODELS[output_model].model_validate_json(text), text, True, None
    except ValidationError as e:
        first = e.errors()[0] if e.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", ()))
        return None, text, False, f"validation: {loc} {first.get('msg', str(e))}".strip()


def tool_calls_of(msg: Any) -> list[ToolCall]:
    """The client-side tool calls of a response (``tool_use`` blocks), in order."""
    calls = []
    for b in getattr(msg, "content", []) or []:
        if getattr(b, "type", "") == "tool_use":
            calls.append(ToolCall(id=b.id, name=b.name, input=dict(getattr(b, "input", {}) or {})))
    return calls


def _drop_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _drop_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_none(v) for v in obj]
    return obj


def content_of(msg: Any) -> list[dict[str, Any]]:
    """A response's content blocks as request params, unchanged (thinking blocks included;
    unset fields dropped, the same whether the turn is live or read from the cache)."""
    out = []
    for b in getattr(msg, "content", []) or []:
        dump = getattr(b, "model_dump", None)
        out.append(_drop_none(dump(mode="json") if callable(dump) else dict(b)))
    return out


def is_retryable(exc: BaseException) -> bool:
    """429 / 408 / 409 / 5xx (incl. 529 overloaded) and connection errors are retried."""
    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


# --------------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts(
    prompt_hash TEXT PRIMARY KEY, task TEXT, model TEXT, output_model TEXT,
    request_json TEXT, prompt_chars INTEGER, created TEXT);
CREATE TABLE IF NOT EXISTS samples(
    model TEXT, effort TEXT, prompt_hash TEXT, sample_idx INTEGER, task TEXT,
    response_json TEXT, parsed_json TEXT, usage_json TEXT, input_tokens INTEGER,
    output_tokens INTEGER, thinking_tokens INTEGER, cost_usd REAL, batch INTEGER,
    stop_reason TEXT, latency_s REAL, run_id TEXT, created TEXT,
    PRIMARY KEY (model, effort, prompt_hash, sample_idx));
CREATE TABLE IF NOT EXISTS attempts(
    id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT, effort TEXT, prompt_hash TEXT,
    sample_idx INTEGER, task TEXT, run_id TEXT, attempt INTEGER, status TEXT,
    stop_reason TEXT, error TEXT, usage_json TEXT, thinking_tokens INTEGER, cost_usd REAL,
    batch INTEGER, batch_id TEXT, custom_id TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS attempts_key ON attempts(model, effort, prompt_hash, sample_idx);
CREATE INDEX IF NOT EXISTS attempts_run ON attempts(run_id);
CREATE INDEX IF NOT EXISTS attempts_batch ON attempts(batch_id, custom_id);
CREATE TABLE IF NOT EXISTS batches(
    batch_id TEXT PRIMARY KEY, run_id TEXT, created TEXT, n_requests INTEGER,
    worst_usd REAL, status TEXT, collected INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS batch_items(
    batch_id TEXT, custom_id TEXT, model TEXT, effort TEXT, prompt_hash TEXT,
    sample_idx INTEGER, attempt INTEGER, PRIMARY KEY (batch_id, custom_id));
"""


class LLMCache:
    """SQLite cache of prompts, valid samples, attempts and batches (thread-safe).

    Nothing is created on disk until the first write, so reads (estimates, dry runs) on a
    machine without a cache simply see an empty cache.
    """

    def __init__(self, path: Path | str = DEFAULT_CACHE_DB):
        self.path = Path(str(path)).expanduser()
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    def _connect(self, write: bool) -> sqlite3.Connection | None:
        if self._conn is None:
            if not write and not self.path.exists():
                return None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            self._conn = conn
        return self._conn

    def _query(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            conn = self._connect(write=False)
            return [] if conn is None else conn.execute(sql, args).fetchall()

    def _write(self, sql: str, args: Sequence[Any] = ()) -> None:
        with self._lock:
            conn = self._connect(write=True)
            assert conn is not None
            with conn:
                conn.execute(sql, args)

    # -- samples ------------------------------------------------------------------------------

    def get_sample(self, key: CacheKey) -> sqlite3.Row | None:
        rows = self._query(
            "SELECT * FROM samples WHERE model=? AND effort=? AND prompt_hash=? AND sample_idx=?",
            tuple(key),
        )
        return rows[0] if rows else None

    def put_prompt(self, req: LLMRequest) -> None:
        self._write(
            "INSERT OR IGNORE INTO prompts VALUES (?,?,?,?,?,?,?)",
            (
                req.prompt_hash,
                req.task,
                req.model,
                req.output_model,
                _canonical(req.params()),
                req.prompt_chars,
                _now(),
            ),
        )

    def put_sample(
        self,
        key: CacheKey,
        *,
        task: str,
        response_json: str,
        parsed_json: str,
        usage: Usage,
        thinking_tokens: int,
        cost: float,
        batch: bool,
        stop_reason: str | None,
        latency_s: float | None,
        run_id: str,
    ) -> None:
        """First valid sample wins: samples are drawn once and never overwritten."""
        self._write(
            "INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                *key,
                task,
                response_json,
                parsed_json,
                json.dumps(asdict(usage)),
                usage.input_tokens
                + usage.cache_write_5m_tokens
                + usage.cache_write_1h_tokens
                + usage.cache_read_tokens,
                usage.output_tokens,
                thinking_tokens,
                cost,
                int(batch),
                stop_reason,
                latency_s,
                run_id,
                _now(),
            ),
        )

    def measured_output(self, model: str, task: str) -> tuple[int, float]:
        """(n, mean output tokens) of cached samples for (model, task)."""
        rows = self._query(
            "SELECT COUNT(*) AS n, AVG(output_tokens) AS m FROM samples WHERE model=? AND task=?",
            (model, task),
        )
        if not rows or not rows[0]["n"]:
            return 0, 0.0
        return int(rows[0]["n"]), float(rows[0]["m"])

    # -- attempts -----------------------------------------------------------------------------

    def log_attempt(
        self,
        key: CacheKey,
        *,
        task: str,
        run_id: str,
        attempt: int,
        status: str,
        stop_reason: str | None = None,
        error: str | None = None,
        usage: Usage | None = None,
        thinking_tokens: int = 0,
        cost: float = 0.0,
        batch: bool = False,
        batch_id: str | None = None,
        custom_id: str | None = None,
    ) -> None:
        self._write(
            "INSERT INTO attempts (model, effort, prompt_hash, sample_idx, task, run_id, attempt,"
            " status, stop_reason, error, usage_json, thinking_tokens, cost_usd, batch, batch_id,"
            " custom_id, ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                *key,
                task,
                run_id,
                attempt,
                status,
                stop_reason,
                error,
                json.dumps(asdict(usage)) if usage is not None else None,
                thinking_tokens,
                cost,
                int(batch),
                batch_id,
                custom_id,
                _now(),
            ),
        )

    def key_attempts(self, key: CacheKey, run_id: str) -> list[sqlite3.Row]:
        return self._query(
            "SELECT * FROM attempts WHERE model=? AND effort=? AND prompt_hash=? AND sample_idx=?"
            " AND run_id=? ORDER BY id",
            (*key, run_id),
        )

    def attempt_logged(self, batch_id: str, custom_id: str) -> bool:
        return bool(
            self._query(
                "SELECT 1 FROM attempts WHERE batch_id=? AND custom_id=? LIMIT 1",
                (batch_id, custom_id),
            )
        )

    def run_attempts(self, run_id: str) -> list[sqlite3.Row]:
        return self._query("SELECT * FROM attempts WHERE run_id=? ORDER BY id", (run_id,))

    # -- prompts ------------------------------------------------------------------------------

    def prompt_meta(self, prompt_hash: str) -> tuple[str, str]:
        rows = self._query(
            "SELECT task, output_model FROM prompts WHERE prompt_hash=?", (prompt_hash,)
        )
        if not rows:
            raise KeyError(f"prompt {prompt_hash[:12]} not in the cache")
        return rows[0]["task"], rows[0]["output_model"]

    # -- batches ------------------------------------------------------------------------------

    def add_batch(
        self,
        batch_id: str,
        run_id: str,
        worst_usd: float,
        items: Sequence[tuple[str, CacheKey, int]],
    ) -> None:
        with self._lock:
            conn = self._connect(write=True)
            assert conn is not None
            with conn:
                conn.execute(
                    "INSERT INTO batches VALUES (?,?,?,?,?,?,0)",
                    (batch_id, run_id, _now(), len(items), worst_usd, "submitted"),
                )
                conn.executemany(
                    "INSERT INTO batch_items VALUES (?,?,?,?,?,?,?)",
                    [(batch_id, cid, *key, attempt) for cid, key, attempt in items],
                )

    def uncollected_batches(self, run_id: str) -> list[sqlite3.Row]:
        return self._query(
            "SELECT * FROM batches WHERE run_id=? AND collected=0 ORDER BY created", (run_id,)
        )

    def batch_items(self, batch_id: str) -> dict[str, tuple[CacheKey, int]]:
        rows = self._query("SELECT * FROM batch_items WHERE batch_id=?", (batch_id,))
        return {
            r["custom_id"]: (
                CacheKey(r["model"], r["effort"], r["prompt_hash"], r["sample_idx"]),
                r["attempt"],
            )
            for r in rows
        }

    def mark_batch(self, batch_id: str, status: str, collected: bool) -> None:
        self._write(
            "UPDATE batches SET status=?, collected=? WHERE batch_id=?",
            (status, int(collected), batch_id),
        )


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------


class LLMClient:
    """Cache -> spend guard -> Anthropic API. The SDK client is built only when needed."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        guard: SpendGuard | None = None,
        cache: LLMCache | None = None,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        progress: Callable[[str], None] = lambda m: print(m, flush=True),
    ):
        self.cfg = cfg or load_config()
        llm = self.cfg.get("llm", {})
        self.pricing = self.cfg["pricing"]
        self.max_validation_retries = int(llm.get("max_validation_retries", 2))
        self.max_api_retries = int(llm.get("max_api_retries", 5))
        self.max_concurrency = int(llm.get("max_concurrency", 4))
        b = llm.get("batch", {})
        self.poll_seconds = float(b.get("poll_seconds", 60))
        self.batch_max_requests = int(b.get("max_requests", 10_000))
        self.batch_max_bytes = int(float(b.get("max_mb", 200)) * 1_000_000)
        e = llm.get("estimate", {})
        self.cpt = float(e.get("chars_per_token", 3.5))
        self.worst_cpt = float(e.get("worst_chars_per_token", 2.5))
        self.overhead = int(e.get("overhead_tokens", 300))
        self.assumed_output = int(e.get("assumed_output_tokens", 950))
        self.min_measured = int(e.get("min_measured", 30))
        # task -> task whose measured output stands in until the task has its own measurements
        self.output_proxy = dict(e.get("output_proxy", {}) or {})
        self.cache = cache or LLMCache(llm.get("cache_db", DEFAULT_CACHE_DB))
        self._guard = guard
        self._client = client
        self._sleep = sleep
        self._progress = progress
        # Shared by every concurrent run() on this client: the spend guard sees the worst cases
        # of all requests in flight, and the ledger is never read while a line is written.
        self._guard_lock = threading.Lock()
        self._reserved = 0.0

    # -- lazy pieces --------------------------------------------------------------------------

    @property
    def guard(self) -> SpendGuard:
        if self._guard is None:
            self._guard = SpendGuard.from_config(self.cfg)
        return self._guard

    def _sdk(self) -> Any:
        """The Anthropic client, built on first use (after a successful authorize)."""
        if self._client is None:
            from dotenv import load_dotenv

            load_dotenv()
            self._client = anthropic.Anthropic(max_retries=0)  # our own retry loop logs retries
        return self._client

    # -- cost model ---------------------------------------------------------------------------

    def _input_split(self, req: LLMRequest, chars_per_token: float) -> tuple[int, int]:
        """(uncached input tokens incl. overhead, cache-write tokens) for a request."""
        cached = math.ceil(req.cached_chars / chars_per_token)
        rest = math.ceil((req.prompt_chars - req.cached_chars) / chars_per_token)
        return rest + self.overhead, cached

    def worst_usd(self, req: LLMRequest, batch: bool) -> float:
        """Upper bound for one request: chars/2.5 + overhead input (cache_control blocks as
        5-minute cache writes) and max_tokens output."""
        unc, cw = self._input_split(req, self.worst_cpt)
        u = Usage(input_tokens=unc, cache_write_5m_tokens=cw, output_tokens=req.max_tokens)
        return cost_usd(req.model, u, self.pricing, batch)

    def expected_output_tokens(self, model: str, task: str) -> tuple[float, str]:
        """Mean output tokens of the cached samples of (model, task) once there are at least
        ``min_measured``; else those of the proxy task (``llm.estimate.output_proxy``); else the
        assumed value."""
        n, mean = self.cache.measured_output(model, task)
        if n >= self.min_measured:
            return mean, f"measured n={n}"
        proxy = self.output_proxy.get(task)
        if proxy:
            n, mean = self.cache.measured_output(model, proxy)
            if n >= self.min_measured:
                return mean, f"{proxy} measured n={n} (proxy for {task})"
        return float(self.assumed_output), "assumed"

    def estimate(self, requests: Iterable[LLMRequest]) -> Estimate:
        """Offline cost estimate of the uncached requests (no client, no key, no writes)."""
        unique: dict[CacheKey, LLMRequest] = {}
        for r in requests:
            unique.setdefault(r.key, r)
        todo = [r for k, r in unique.items() if self.cache.get_sample(k) is None]
        out_by: dict[tuple[str, str], tuple[float, str]] = {}
        seen_prefix: set[tuple[str, str]] = set()
        in_exp = in_worst = 0
        out_exp = 0.0
        out_worst = 0
        usd = {
            mode: {"expected": 0.0, "expected_no_cache_hits": 0.0, "worst": 0.0}
            for mode in ("standard", "batch")
        }
        for r in todo:
            mt = (r.model, r.task)
            if mt not in out_by:
                out_by[mt] = self.expected_output_tokens(*mt)
            out_tokens = out_by[mt][0]
            unc, cached = self._input_split(r, self.cpt)
            prefix = (r.model, hashlib.sha256(_canonical(list(r.system)).encode()).hexdigest())
            if cached and prefix in seen_prefix:  # later requests read the cached paper
                u = Usage(
                    input_tokens=unc, cache_read_tokens=cached, output_tokens=round(out_tokens)
                )
            else:
                u = Usage(
                    input_tokens=unc, cache_write_5m_tokens=cached, output_tokens=round(out_tokens)
                )
            seen_prefix.add(prefix)
            in_exp += unc + cached
            worst_unc, worst_cw = self._input_split(r, self.worst_cpt)
            in_worst += worst_unc + worst_cw
            out_exp += out_tokens
            out_worst += r.max_tokens
            no_hits = Usage(
                input_tokens=unc, cache_write_5m_tokens=cached, output_tokens=round(out_tokens)
            )
            for mode, is_batch in (("standard", False), ("batch", True)):
                usd[mode]["expected"] += cost_usd(r.model, u, self.pricing, is_batch)
                usd[mode]["expected_no_cache_hits"] += cost_usd(
                    r.model, no_hits, self.pricing, is_batch
                )
                usd[mode]["worst"] += self.worst_usd(r, is_batch)
        sources = sorted({s for _, s in out_by.values()})
        return Estimate(
            n_calls=len(unique),
            n_cached=len(unique) - len(todo),
            n_to_call=len(todo),
            input_tokens_expected=in_exp,
            input_tokens_worst=in_worst,
            output_tokens_expected=round(out_exp),
            output_tokens_worst=out_worst,
            output_source=", ".join(sources) if sources else "n/a",
            usd=usd,
            prompt_chars_mean=(sum(r.prompt_chars for r in todo) / len(todo)) if todo else 0.0,
            assumptions={
                "chars_per_token": self.cpt,
                "worst_chars_per_token": self.worst_cpt,
                "overhead_tokens": self.overhead,
                "assumed_output_tokens": self.assumed_output,
            },
        )

    # -- running ------------------------------------------------------------------------------

    def run(
        self, requests: Iterable[LLMRequest], run_id: str, *, batch: bool = True
    ) -> list[LLMResult]:
        """Results in request order: cache hits first, then the API (batch by default).

        Raises SpendNotApproved / BudgetExceeded before any unapproved request is sent.
        """
        requests = list(requests)
        if batch and any(r.tools or r.history for r in requests):
            raise ValueError("tool-use requests run on the standard API (batch=False)")
        unique: dict[CacheKey, LLMRequest] = {}
        for r in requests:
            unique.setdefault(r.key, r)
        results: dict[CacheKey, LLMResult] = {}
        self._fill_from_cache(unique, results)
        todo = {k: r for k, r in unique.items() if k not in results}
        if todo:
            if batch:
                self._run_batch(todo, run_id, results)
            else:
                self._run_standard(todo, run_id, results)
        return [results[r.key] for r in requests]

    def run_tool_loop(
        self,
        request: LLMRequest,
        execute: Callable[[ToolCall], tuple[str, bool]],
        run_id: str,
        *,
        max_tool_calls: int,
        cap_message: str,
        max_turns: int | None = None,
    ) -> ToolLoopResult:
        """A client-side tool-use loop on the standard API, one guarded request per turn.

        ``execute(call)`` returns (result text, is_error). At most ``max_tool_calls`` calls are
        executed; a call beyond the cap gets ``cap_message`` as an error result instead, and if
        the model asks for tools again after that, the loop stops (``stop="tool_cap"``). Each
        turn's assistant content goes back unchanged (thinking blocks included). Turns are
        cached, so re-running the same loop with the same tool results costs nothing.
        """
        if not request.tools:
            raise ValueError("run_tool_loop needs a request with tools")
        max_turns = max_turns or max_tool_calls + 2
        history: list[dict[str, Any]] = list(request.history)
        turns: list[LLMResult] = []
        n_exec = 0
        capped = False
        for _ in range(max_turns):
            req = request.model_copy(update={"history": tuple(history)})
            res = self.run([req], run_id, batch=False)[0]
            turns.append(res)
            if not res.valid:
                return ToolLoopResult(None, turns, n_exec, "turn_failed", res.error, history)
            if not res.tool_calls:
                return ToolLoopResult(res.parsed, turns, n_exec, "answered", None, history)
            if capped:
                return ToolLoopResult(
                    None,
                    turns,
                    n_exec,
                    "tool_cap",
                    f"asked for more tools after the cap of {max_tool_calls}",
                    history,
                )
            results = []
            for call in res.tool_calls:
                if n_exec >= max_tool_calls:
                    capped = True
                    text, is_error = cap_message, True
                else:
                    n_exec += 1
                    try:
                        text, is_error = execute(call)
                    except Exception as e:  # noqa: BLE001 - reported to the model as a tool error
                        text, is_error = f"The tool failed ({type(e).__name__}).", True
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": text,
                }
                if is_error:
                    block["is_error"] = True
                results.append(block)
            history += [
                {"role": "assistant", "content": res.content},
                {"role": "user", "content": results},
            ]
        return ToolLoopResult(
            None, turns, n_exec, "max_turns", f"no answer after {max_turns} turns", history
        )

    def _fill_from_cache(
        self,
        reqs: dict[CacheKey, LLMRequest],
        results: dict[CacheKey, LLMResult],
        *,
        from_cache: bool = True,
        run_id: str | None = None,
    ) -> None:
        """Fill results from cached samples. ``from_cache=False`` for samples this run just
        collected from its own batches (they were paid for by this run)."""
        for k, r in reqs.items():
            if k in results:
                continue
            row = self.cache.get_sample(k)
            if row is None:
                continue
            tool_turn = row["stop_reason"] == "tool_use"
            calls, content = [], []
            if tool_turn:
                calls = [ToolCall(**c) for c in json.loads(row["parsed_json"])["tool_calls"]]
            if r.tools:
                content = _drop_none(json.loads(row["response_json"]).get("content", []))
            results[k] = LLMResult(
                key=k,
                parsed=None
                if tool_turn
                else OUTPUT_MODELS[r.output_model].model_validate_json(row["parsed_json"]),
                tool_calls=calls,
                content=content,
                text=row["parsed_json"],
                usage=Usage(**json.loads(row["usage_json"])),
                thinking_tokens=row["thinking_tokens"] or 0,
                cost_usd=row["cost_usd"] or 0.0,
                batch=bool(row["batch"]),
                stop_reason=row["stop_reason"],
                valid=True,
                attempts=len(self.cache.key_attempts(k, run_id)) if run_id else 0,
                latency_s=row["latency_s"],
                from_cache=from_cache,
            )

    def _counts(self, key: CacheKey, run_id: str) -> tuple[int, int, int, bool]:
        """(billed invalid, API failures, total attempts, terminal) for a key in this run."""
        rows = self.cache.key_attempts(key, run_id)
        n_invalid = sum(r["status"] == "invalid" for r in rows)
        n_api = sum(r["status"] in API_FAILURES for r in rows)
        terminal = any(r["status"] == "rejected" for r in rows)
        return n_invalid, n_api, len(rows), terminal

    def _exhausted(self, key: CacheKey, run_id: str) -> bool:
        n_invalid, n_api, _, terminal = self._counts(key, run_id)
        return terminal or n_invalid > self.max_validation_retries or n_api >= self.max_api_retries

    def _failure(self, key: CacheKey, run_id: str) -> LLMResult:
        rows = self.cache.key_attempts(key, run_id)
        last = rows[-1] if rows else None
        return LLMResult(
            key=key,
            valid=False,
            error=(last["error"] if last else None) or "no valid sample",
            stop_reason=last["stop_reason"] if last else None,
            usage=Usage(**json.loads(last["usage_json"]))
            if last and last["usage_json"]
            else Usage(),
            thinking_tokens=(last["thinking_tokens"] or 0) if last else 0,
            cost_usd=sum(r["cost_usd"] or 0.0 for r in rows),
            batch=bool(last["batch"]) if last else False,
            attempts=len(rows),
        )

    def _handle_message(
        self,
        msg: Any,
        key: CacheKey,
        *,
        task: str,
        output_model: str,
        run_id: str,
        attempt: int,
        batch: bool,
        latency_s: float | None,
        batch_id: str | None = None,
        custom_id: str | None = None,
        with_content: bool = False,
    ) -> LLMResult:
        """Record the billed result in the ledger, validate it, cache it if valid."""
        usage, thinking = usage_from_api(getattr(msg, "usage", None))
        parsed, text, valid, error = parse_message(msg, output_model)
        stop = getattr(msg, "stop_reason", None)
        calls = tool_calls_of(msg) if valid and stop == "tool_use" else []
        meta = {
            "task": task,
            "prompt_hash": key.prompt_hash,
            "sample_idx": key.sample_idx,
            "attempt": attempt,
            "stop_reason": stop,
            "valid": valid,
            "thinking_tokens": thinking,
            "latency_s": latency_s,
        }
        if batch_id is not None:
            meta["batch_id"] = batch_id
        cost = self.guard.record(run_id, key.model, usage, batch=batch, meta=meta)
        self.cache.log_attempt(
            key,
            task=task,
            run_id=run_id,
            attempt=attempt,
            status="valid" if valid else "invalid",
            stop_reason=stop,
            error=error,
            usage=usage,
            thinking_tokens=thinking,
            cost=cost,
            batch=batch,
            batch_id=batch_id,
            custom_id=custom_id,
        )
        if valid:
            if calls:
                parsed_json = json.dumps({"tool_calls": [c.model_dump() for c in calls]})
            else:
                assert parsed is not None
                parsed_json = parsed.model_dump_json()
            self.cache.put_sample(
                key,
                task=task,
                response_json=_message_json(msg),
                parsed_json=parsed_json,
                usage=usage,
                thinking_tokens=thinking,
                cost=cost,
                batch=batch,
                stop_reason=stop,
                latency_s=latency_s,
                run_id=run_id,
            )
        return LLMResult(
            key=key,
            parsed=parsed,
            text=text,
            usage=usage,
            thinking_tokens=thinking,
            cost_usd=cost,
            batch=batch,
            stop_reason=stop,
            valid=valid,
            error=error,
            attempts=attempt,
            latency_s=latency_s,
            tool_calls=calls,
            content=content_of(msg) if with_content else [],
        )

    def _backoff(self, n: int) -> None:
        self._sleep(min(60.0, 2.0**n) + random.uniform(0, 1))

    def _api_call(self, fn: Callable[[], Any], what: str) -> Any:
        """Unbilled API calls (batch create / retrieve / results) with back-off on transient
        errors; other errors raise."""
        for n in range(1, self.max_api_retries + 1):
            try:
                return fn()
            except Exception as e:
                if not is_retryable(e) or n == self.max_api_retries:
                    raise
                self._progress(f"{what}: {type(e).__name__}, retry {n}")
                self._backoff(n)
        raise AssertionError("unreachable")

    # -- standard path ------------------------------------------------------------------------

    def _run_standard(
        self, todo: dict[CacheKey, LLMRequest], run_id: str, results: dict[CacheKey, LLMResult]
    ) -> None:
        lock = self._guard_lock
        stop = threading.Event()

        def one(req: LLMRequest) -> LLMResult | None:
            key = req.key
            n_invalid, n_api, attempt, terminal = self._counts(key, run_id)
            while not stop.is_set():
                if (
                    terminal
                    or n_invalid > self.max_validation_retries
                    or n_api >= self.max_api_retries
                ):
                    return self._failure(key, run_id)
                worst = self.worst_usd(req, batch=False)
                with lock:
                    if stop.is_set():
                        return None
                    try:
                        # worst cases of requests sent and not yet recorded, in any thread
                        self.guard.authorize(run_id, worst + self._reserved)
                    except (SpendNotApproved, BudgetExceeded):
                        stop.set()
                        raise
                    self._reserved += worst
                attempt += 1
                try:
                    self.cache.put_prompt(req)
                    sdk = self._sdk()
                    t0 = time.perf_counter()
                    msg = sdk.messages.create(**req.params())
                    latency = time.perf_counter() - t0
                except Exception as e:
                    with lock:
                        self._reserved -= worst
                    if not is_retryable(e):
                        stop.set()
                        if isinstance(e, anthropic.APIStatusError):
                            raise LLMRejected(f"{type(e).__name__}: {e}") from e
                        raise
                    n_api += 1
                    self.cache.log_attempt(
                        key,
                        task=req.task,
                        run_id=run_id,
                        attempt=attempt,
                        status="api_error",
                        error=f"{type(e).__name__}: {e}"[:500],
                    )
                    self._progress(f"{type(e).__name__} on {key.prompt_hash[:8]}#{key.sample_idx}")
                    self._backoff(n_api)
                    continue
                # Under the lock, so the ledger is never read while a line is being written.
                with lock:
                    try:
                        res = self._handle_message(
                            msg,
                            key,
                            task=req.task,
                            output_model=req.output_model,
                            run_id=run_id,
                            attempt=attempt,
                            batch=False,
                            latency_s=latency,
                            with_content=bool(req.tools),
                        )
                    finally:
                        self._reserved -= worst
                if res.valid:
                    return res
                n_invalid += 1
            return None

        errors: list[BaseException] = []
        with ThreadPoolExecutor(max_workers=max(1, self.max_concurrency)) as ex:
            futures = {ex.submit(one, r): k for k, r in todo.items()}
            for f in as_completed(futures):
                try:
                    res = f.result()
                except BaseException as e:  # noqa: BLE001 - re-raised below
                    errors.append(e)
                    continue
                if res is not None:
                    results[futures[f]] = res
        if errors:
            guard_errors = [e for e in errors if isinstance(e, SpendNotApproved | BudgetExceeded)]
            raise (guard_errors or errors)[0]
        for k in todo:
            if k not in results:
                results[k] = self._failure(k, run_id)

    # -- batch path ---------------------------------------------------------------------------

    def pending_batches(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.cache.uncollected_batches(run_id)]

    def collect_pending(self, run_id: str) -> int:
        """Finish the uncollected batches of this run (resume after a crash or Ctrl-C)."""
        pending = self.cache.uncollected_batches(run_id)
        for b in pending:
            self._progress(f"resuming batch {b['batch_id']} ({b['n_requests']} requests)")
            self._wait_and_collect(b["batch_id"], run_id)
        return len(pending)

    def _chunks(self, reqs: Sequence[LLMRequest]) -> list[list[LLMRequest]]:
        chunks: list[list[LLMRequest]] = []
        cur: list[LLMRequest] = []
        size = 0
        for r in reqs:
            s = len(_canonical(r.params()).encode()) + 64
            if cur and (len(cur) >= self.batch_max_requests or size + s > self.batch_max_bytes):
                chunks.append(cur)
                cur, size = [], 0
            cur.append(r)
            size += s
        if cur:
            chunks.append(cur)
        return chunks

    def _run_batch(
        self, todo: dict[CacheKey, LLMRequest], run_id: str, results: dict[CacheKey, LLMResult]
    ) -> None:
        self.collect_pending(run_id)
        self._fill_from_cache(todo, results, from_cache=False, run_id=run_id)
        while True:
            pending = [
                r for k, r in todo.items() if k not in results and not self._exhausted(k, run_id)
            ]
            if not pending:
                break
            batch_ids = self._submit(pending, run_id)
            for bid in batch_ids:
                self._wait_and_collect(bid, run_id)
            self._fill_from_cache(todo, results, from_cache=False, run_id=run_id)
        for k in todo:
            if k not in results:
                results[k] = self._failure(k, run_id)

    def _submit(self, pending: Sequence[LLMRequest], run_id: str) -> list[str]:
        ids = []
        for chunk in self._chunks(pending):
            worst = sum(self.worst_usd(r, batch=True) for r in chunk)
            while True:
                open_batches = self.cache.uncollected_batches(run_id)
                outstanding = sum(b["worst_usd"] for b in open_batches)
                try:
                    self.guard.authorize(run_id, worst + outstanding)
                    break
                except BudgetExceeded:
                    if not open_batches:
                        raise
                    # The worst cases of the open batches do not fit together with this chunk:
                    # settle the oldest one first, so its measured cost replaces its reservation.
                    self._progress(
                        f"waiting for batch {open_batches[0]['batch_id']} before the next chunk "
                        "(spend guard)"
                    )
                    self._wait_and_collect(open_batches[0]["batch_id"], run_id)
            items = []
            reqs = []
            for i, r in enumerate(chunk):
                self.cache.put_prompt(r)
                cid = f"r{i:06d}"
                attempt = self._counts(r.key, run_id)[2] + 1
                items.append((cid, r.key, attempt))
                reqs.append({"custom_id": cid, "params": r.params()})
            sdk = self._sdk()
            created = self._api_call(
                lambda sdk=sdk, reqs=reqs: sdk.messages.batches.create(requests=reqs),
                "batch create",
            )
            self.cache.add_batch(created.id, run_id, worst, items)
            self._progress(
                f"submitted batch {created.id}: {len(chunk)} requests, worst ${worst:.4f}"
            )
            ids.append(created.id)
        return ids

    def _wait_and_collect(self, batch_id: str, run_id: str) -> None:
        sdk = self._sdk()
        while True:
            b = self._api_call(lambda: sdk.messages.batches.retrieve(batch_id), "batch retrieve")
            c = b.request_counts
            self._progress(
                f"batch {batch_id}: {b.processing_status} (processing {c.processing}, "
                f"succeeded {c.succeeded}, errored {c.errored}, expired {c.expired})"
            )
            if b.processing_status == "ended":
                break
            self._sleep(self.poll_seconds)
        self._collect(batch_id, run_id)

    def _collect(self, batch_id: str, run_id: str) -> None:
        """Record, validate and cache each result (keyed by custom_id; any order). Idempotent:
        a result already logged for (batch_id, custom_id) is skipped on a resumed collect."""
        sdk = self._sdk()
        items = self.cache.batch_items(batch_id)
        seen: set[str] = set()
        results = self._api_call(lambda: sdk.messages.batches.results(batch_id), "batch results")
        for res in results:
            cid = res.custom_id
            if cid not in items:
                continue
            seen.add(cid)
            if self.cache.attempt_logged(batch_id, cid):
                continue
            key, attempt = items[cid]
            task, output_model = self.cache.prompt_meta(key.prompt_hash)
            rtype = res.result.type
            if rtype == "succeeded":
                self._handle_message(
                    res.result.message,
                    key,
                    task=task,
                    output_model=output_model,
                    run_id=run_id,
                    attempt=attempt,
                    batch=True,
                    latency_s=None,
                    batch_id=batch_id,
                    custom_id=cid,
                )
                continue
            err = getattr(res.result, "error", None)
            err_type = str(getattr(getattr(err, "error", None), "type", "") or "")
            status = "rejected" if rtype == "errored" and "invalid_request" in err_type else rtype
            self.cache.log_attempt(
                key,
                task=task,
                run_id=run_id,
                attempt=attempt,
                status=status,
                error=f"{rtype} {err_type}".strip(),
                batch=True,
                batch_id=batch_id,
                custom_id=cid,
            )
        for cid in sorted(set(items) - seen):
            if not self.cache.attempt_logged(batch_id, cid):
                key, attempt = items[cid]
                task, _ = self.cache.prompt_meta(key.prompt_hash)
                self.cache.log_attempt(
                    key,
                    task=task,
                    run_id=run_id,
                    attempt=attempt,
                    status="errored",
                    error="missing from batch results",
                    batch=True,
                    batch_id=batch_id,
                    custom_id=cid,
                )
        self.cache.mark_batch(batch_id, "ended", collected=True)

    # -- reporting ----------------------------------------------------------------------------

    def run_stats(self, run_id: str) -> dict[str, Any]:
        """Retry, truncation and refusal rates of this run's attempts (cache hits excluded)."""
        rows = self.cache.run_attempts(run_id)
        billed = [r for r in rows if r["status"] in BILLED]
        n_billed = len(billed)

        def rate(n: int) -> float:
            return n / n_billed if n_billed else float("nan")

        n_invalid = sum(r["status"] == "invalid" for r in billed)
        n_trunc = sum(r["stop_reason"] == "max_tokens" for r in billed)
        n_refusal = sum(r["stop_reason"] == "refusal" for r in billed)
        return {
            "n_attempts": len(rows),
            "n_billed_attempts": n_billed,
            "n_valid_attempts": n_billed - n_invalid,
            "n_invalid_attempts": n_invalid,
            "validation_retry_rate": rate(n_invalid),
            "n_truncated": n_trunc,
            "truncation_rate": rate(n_trunc),
            "n_refusals": n_refusal,
            "refusal_rate": rate(n_refusal),
            "n_api_retries": sum(r["status"] in API_FAILURES for r in rows),
            "n_rejected": sum(r["status"] == "rejected" for r in rows),
            "billed_cost_usd": sum(r["cost_usd"] or 0.0 for r in billed),
        }


def _message_json(msg: Any) -> str:
    dump = getattr(msg, "model_dump", None)
    if callable(dump):
        return json.dumps(dump(mode="json"))
    return json.dumps(msg, default=str)
