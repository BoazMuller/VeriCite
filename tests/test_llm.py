"""LLM layer: request shape, cache, spend guard, retries, Batch API (no API calls)."""

import json
import math
import threading

import anthropic
import pytest
from fakes import (
    FakeAnthropic,
    bad_request_error,
    make_message,
    rate_limit_error,
    sample_payload,
)
from pydantic import ValidationError

from vericite.verify.budget import (
    BudgetExceeded,
    SpendGuard,
    SpendNotApproved,
    Usage,
    cost_usd,
    load_config,
)
from vericite.verify.llm import (
    LLMCache,
    LLMClient,
    LLMRejected,
    LLMRequest,
    output_schema,
)

CFG = load_config()
PRICING = CFG["pricing"]
HAIKU = "claude-haiku-5-5"
RUN = "test-dev-haiku"


class SpyGuard(SpendGuard):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.authorized: list[float] = []
        self.recorded: list[tuple] = []
        self._lock = threading.Lock()

    def authorize(self, run_id, worst_case):
        with self._lock:
            self.authorized.append(worst_case)
        super().authorize(run_id, worst_case)

    def record(self, run_id, model, usage, batch=False, meta=None):
        self.recorded.append((run_id, model, usage, batch, meta))
        return super().record(run_id, model, usage, batch, meta)


@pytest.fixture
def guard(tmp_path):
    return SpyGuard(tmp_path / "ledger", monthly_cap_usd=50.0, pricing=PRICING)


@pytest.fixture
def cache(tmp_path):
    return LLMCache(tmp_path / "llm.sqlite")


def _no_sdk(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("the SDK client must not be built")

    monkeypatch.setattr(anthropic, "Anthropic", boom)


def req(user="Statement: x\n\np1 [Results]: evidence", i=0, **kw) -> LLMRequest:
    args = {
        "task": "verifier",
        "model": HAIKU,
        "system": ({"type": "text", "text": "You check citations."},),
        "user": user,
        "output_model": "VerifierSample",
        "sample_idx": i,
        "prompt_version": "t1",
    }
    return LLMRequest(**(args | kw))


def client(guard, cache, fake=None, **cfg_llm) -> LLMClient:
    cfg = CFG | {"llm": CFG["llm"] | {"max_concurrency": 1} | cfg_llm}
    return LLMClient(
        cfg, guard=guard, cache=cache, client=fake, sleep=lambda s: None, progress=lambda m: None
    )


# ------------------------------------------------------------------ request shape and keys


def test_params_have_only_the_allowed_shape():
    p = req().params()
    assert set(p) == {"model", "max_tokens", "system", "messages", "output_config"}
    for banned in (
        "temperature",
        "top_p",
        "top_k",
        "tool_choice",
        "thinking",
        "fallbacks",
        "tools",
    ):
        assert banned not in p
    assert p["output_config"]["effort"] == "medium"
    fmt = p["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"] == output_schema("VerifierSample")
    assert fmt["schema"]["additionalProperties"] is False
    assert p["messages"] == [{"role": "user", "content": req().user}]
    assert p["max_tokens"] == 4096


def test_model_and_effort_allowlists():
    for model in ("claude-opus-5-5", "claude-haiku-4-5", "gpt-4"):
        with pytest.raises(ValidationError):
            req(model=model)
    with pytest.raises(ValidationError):
        req(effort="high")
    with pytest.raises(ValidationError):
        req(output_model="Nope")
    assert req(model="claude-sonnet-5-5").model == "claude-sonnet-5-5"


def test_cache_key_ignores_max_tokens_but_not_prompt_or_version():
    a = req()
    assert req(max_tokens=100).key == a.key
    assert req(model="claude-sonnet-5-5").prompt_hash == a.prompt_hash  # model is in the key
    assert req(model="claude-sonnet-5-5").key != a.key
    assert req(i=3).key != a.key
    assert req(user="other").prompt_hash != a.prompt_hash
    assert req(prompt_version="t2").prompt_hash != a.prompt_hash
    assert a.model_copy(update={"user": "changed"}).prompt_hash == req(user="changed").prompt_hash


# ------------------------------------------------------------------ estimates


def test_estimate_offline_no_client_no_writes(tmp_path, guard, monkeypatch):
    _no_sdk(monkeypatch)
    db = tmp_path / "never.sqlite"
    c = client(guard, LLMCache(db))
    reqs = [req(i=i) for i in range(10)]
    est = c.estimate(reqs)
    assert est.n_calls == 10 and est.n_to_call == 10 and est.n_cached == 0
    assert est.output_source == "assumed"
    assert est.output_tokens_expected == 10 * 950
    assert est.output_tokens_worst == 10 * 4096
    assert est.usd["batch"]["worst"] == pytest.approx(est.usd["standard"]["worst"] / 2)
    one_worst = cost_usd(
        HAIKU,
        Usage(input_tokens=math.ceil(reqs[0].prompt_chars / 2.5) + 300, output_tokens=4096),
        PRICING,
    )
    assert est.usd["standard"]["worst"] == pytest.approx(10 * one_worst)
    assert not db.exists() and not guard.authorized


def test_estimate_excludes_cached_and_switches_to_measured_output(guard, cache):
    c = client(guard, cache)
    for i in range(30):  # 30 cached samples with 500 output tokens each
        r = req(user=f"cached {i}")
        cache.put_prompt(r)
        cache.put_sample(
            r.key,
            task="verifier",
            response_json="{}",
            parsed_json=json.dumps(sample_payload()),
            usage=Usage(1000, 500),
            thinking_tokens=300,
            cost=0.0,
            batch=True,
            stop_reason="end_turn",
            latency_s=None,
            run_id="old",
        )
    est = c.estimate([req(user="cached 0"), req(user="new", i=0), req(user="new", i=1)])
    assert est.n_calls == 3 and est.n_cached == 1 and est.n_to_call == 2
    assert est.output_source == "measured n=30"
    assert est.output_tokens_expected == 1000  # 2 calls x 500


def test_check_output_uses_the_verifier_as_proxy_until_measured(guard, cache):
    c = client(guard, cache)
    check = req(user="check", task="evidence_check", output_model="EvidenceCheck")
    assert c.estimate([check]).output_source == "assumed"  # nothing measured yet
    for i in range(30):
        r = req(user=f"verifier {i}")
        cache.put_prompt(r)
        cache.put_sample(
            r.key,
            task="verifier",
            response_json="{}",
            parsed_json=json.dumps(sample_payload()),
            usage=Usage(1000, 400),
            thinking_tokens=0,
            cost=0.0,
            batch=True,
            stop_reason="end_turn",
            latency_s=None,
            run_id="old",
        )
    est = c.estimate([check])
    assert est.output_source == "verifier measured n=30 (proxy for evidence_check)"
    assert est.output_tokens_expected == 400
    assert c.expected_output_tokens(HAIKU, "verifier") == (400.0, "measured n=30")


def test_cached_paper_block_is_priced_as_cache_write(guard, cache):
    c = client(guard, cache)
    paper = {"type": "text", "text": "p" * 25_000, "cache_control": {"type": "ephemeral"}}
    r = req(system=({"type": "text", "text": "sys"}, paper))
    unc = math.ceil((r.prompt_chars - 25_000) / 2.5) + 300
    expected = cost_usd(
        HAIKU, Usage(input_tokens=unc, cache_write_5m_tokens=10_000, output_tokens=4096), PRICING
    )
    assert c.worst_usd(r, batch=False) == pytest.approx(expected)
    est = c.estimate([r, r.model_copy(update={"sample_idx": 1})])
    plain = c.estimate([req(system=({"type": "text", "text": "sys"},))])
    assert est.usd["standard"]["expected"] > plain.usd["standard"]["expected"]


# ------------------------------------------------------------------ spend guard


def test_unapproved_run_never_calls_the_api(guard, cache, monkeypatch):
    _no_sdk(monkeypatch)
    for batch in (True, False):
        c = client(guard, cache)  # no client injected: building one would fail the test
        with pytest.raises(SpendNotApproved):
            c.run([req()], RUN, batch=batch)
    assert not guard.recorded and cache.get_sample(req().key) is None


def test_worst_case_over_approval_submits_nothing(guard, cache):
    fake = FakeAnthropic()
    reqs = [req(i=i) for i in range(10)]
    c = client(guard, cache, fake)
    worst = sum(c.worst_usd(r, batch=True) for r in reqs)
    guard.grant(RUN, max_usd=worst * 0.9)
    with pytest.raises(BudgetExceeded):
        c.run(reqs, RUN, batch=True)
    assert fake.batch_requests == [] and fake.calls == []


def test_batch_authorizes_halved_worst_case_and_records_each_result(guard, cache):
    fake = FakeAnthropic()
    reqs = [req(i=i) for i in range(10)]
    c = client(guard, cache, fake)
    guard.grant(RUN, max_usd=5.0)
    results = c.run(reqs, RUN, batch=True)
    per = cost_usd(
        HAIKU,
        Usage(input_tokens=math.ceil(reqs[0].prompt_chars / 2.5) + 300, output_tokens=4096),
        PRICING,
        batch=True,
    )
    assert guard.authorized == [pytest.approx(10 * per)]
    assert len(fake.batch_requests) == 1 and len(fake.batch_requests[0]) == 10
    assert all(r["params"] == reqs[0].params() for r in fake.batch_requests[0])
    assert all(r.valid and not r.from_cache for r in results)
    assert [r.key.sample_idx for r in results] == list(range(10))  # request order kept
    assert len(guard.recorded) == 10
    _, model, usage, batch, meta = guard.recorded[0]
    assert model == HAIKU and batch is True and usage == Usage(1200, 400)
    assert meta["thinking_tokens"] == 250 and meta["batch_id"].startswith("msgbatch_")
    entries = guard.entries()
    assert len(entries) == 10 and all(e["batch"] for e in entries)
    assert sum(e["cost_usd"] for e in entries) == pytest.approx(
        10 * cost_usd(HAIKU, Usage(1200, 400), PRICING, batch=True)
    )


def test_cache_hit_needs_no_client_and_no_authorize(guard, cache, tmp_path, monkeypatch):
    guard.grant(RUN, max_usd=5.0)
    client(guard, cache, FakeAnthropic()).run([req(i=i) for i in range(3)], RUN, batch=True)
    _no_sdk(monkeypatch)
    spy = SpyGuard(tmp_path / "ledger2", monthly_cap_usd=50.0, pricing=PRICING)  # no approvals
    again = client(spy, cache).run([req(i=i) for i in range(3)], "another-run", batch=True)
    assert all(r.valid and r.from_cache for r in again)
    assert spy.authorized == [] and spy.recorded == []


def test_standard_reserves_in_flight_worst_cases(guard, cache):
    barrier = threading.Barrier(2, timeout=5)

    def responder(params, n):
        barrier.wait()  # both requests are in flight before either is recorded
        return make_message(sample_payload())

    c = client(guard, cache, FakeAnthropic(responder=responder), max_concurrency=2)
    guard.grant(RUN, max_usd=5.0)
    reqs = [req(i=0), req(i=1)]
    out = c.run(reqs, RUN, batch=False)
    w = c.worst_usd(reqs[0], batch=False)
    assert sorted(guard.authorized) == [pytest.approx(w), pytest.approx(2 * w)]
    assert all(r.valid and r.batch is False for r in out)


# ------------------------------------------------------------------ retries (standard path)


def test_validation_truncation_refusal_retries(guard, cache):
    fake = FakeAnthropic(
        [
            make_message("not json"),
            make_message(sample_payload(), stop_reason="max_tokens", output_tokens=4096),
            make_message("{}", stop_reason="refusal", refusal_category="cyber"),
        ]
    )
    c = client(guard, cache, fake, max_validation_retries=3)
    guard.grant(RUN, max_usd=5.0)
    [r] = c.run([req()], RUN, batch=False)
    assert r.valid and r.attempts == 4 and len(fake.calls) == 4
    assert len(guard.recorded) == 4  # every billed response is recorded, valid or not
    stats = c.run_stats(RUN)
    assert stats["n_billed_attempts"] == 4 and stats["n_invalid_attempts"] == 3
    assert stats["n_truncated"] == 1 and stats["n_refusals"] == 1
    errors = [a["error"] for a in cache.run_attempts(RUN)]
    assert errors[0].startswith("validation") and errors[1] == "truncated"
    assert errors[2] == "refusal:cyber" and errors[3] is None


def test_out_of_range_confidence_is_invalid(guard, cache):
    fake = FakeAnthropic([make_message(sample_payload(confidence=150))])
    c = client(guard, cache, fake)
    guard.grant(RUN, max_usd=5.0)
    [r] = c.run([req()], RUN, batch=False)
    assert r.valid and r.attempts == 2


def test_validation_retries_are_capped(guard, cache):
    fake = FakeAnthropic(responder=lambda p, n: make_message("nope"))
    c = client(guard, cache, fake)
    guard.grant(RUN, max_usd=5.0)
    [r] = c.run([req()], RUN, batch=False)
    assert not r.valid and r.parsed is None and r.attempts == 3  # 1 + 2 retries
    assert r.cost_usd == pytest.approx(3 * cost_usd(HAIKU, Usage(1200, 400), PRICING))
    assert cache.get_sample(req().key) is None


def test_429_backs_off_and_is_not_billed(guard, cache):
    sleeps = []
    fake = FakeAnthropic([rate_limit_error(), rate_limit_error()])
    c = client(guard, cache, fake)
    c._sleep = sleeps.append
    guard.grant(RUN, max_usd=5.0)
    [r] = c.run([req()], RUN, batch=False)
    assert r.valid and len(fake.calls) == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] - 1  # exponential back-off
    assert len(guard.recorded) == 1 and len(guard.authorized) == 3
    assert c.run_stats(RUN)["n_api_retries"] == 2


def test_non_retryable_error_raises(guard, cache):
    c = client(guard, cache, FakeAnthropic([bad_request_error()]))
    guard.grant(RUN, max_usd=5.0)
    with pytest.raises(LLMRejected):
        c.run([req()], RUN, batch=False)


# ------------------------------------------------------------------ batch path


def test_batch_errored_and_invalid_go_to_an_authorized_retry_batch(guard, cache):
    fake = FakeAnthropic(["errored", make_message("bad json"), "expired"])
    reqs = [req(i=i) for i in range(4)]
    c = client(guard, cache, fake)
    guard.grant(RUN, max_usd=5.0)
    out = c.run(reqs, RUN, batch=True)
    assert all(r.valid for r in out)
    assert [len(b) for b in fake.batch_requests] == [4, 3]
    w = c.worst_usd(reqs[0], batch=True)
    assert guard.authorized == [pytest.approx(4 * w), pytest.approx(3 * w)]
    assert len(guard.recorded) == 5  # round 1: 1 invalid + 1 valid billed; round 2: 3 valid
    statuses = sorted(a["status"] for a in cache.run_attempts(RUN))
    assert statuses.count("valid") == 4 and statuses.count("invalid") == 1
    assert statuses.count("errored") == 1 and statuses.count("expired") == 1


def test_batch_invalid_request_is_terminal(guard, cache):
    fake = FakeAnthropic([("errored", "invalid_request_error")])
    c = client(guard, cache, fake)
    guard.grant(RUN, max_usd=5.0)
    [r] = c.run([req()], RUN, batch=True)
    assert not r.valid and len(fake.batch_requests) == 1


def test_batch_crash_then_resume_without_resubmission(guard, cache):
    fake = FakeAnthropic(polls_before_end=2)
    fake.crash_on_retrieve = True
    reqs = [req(i=i) for i in range(5)]
    guard.grant(RUN, max_usd=5.0)
    with pytest.raises(KeyboardInterrupt):
        client(guard, cache, fake).run(reqs, RUN, batch=True)
    c2 = client(guard, cache, fake)
    assert len(c2.pending_batches(RUN)) == 1
    out = c2.run(reqs, RUN, batch=True)
    assert all(r.valid for r in out)
    assert len(fake.batch_requests) == 1  # resumed, never resubmitted
    assert c2.pending_batches(RUN) == []
    assert len(guard.entries()) == 5


def test_collect_is_idempotent(guard, cache):
    fake = FakeAnthropic()
    c = client(guard, cache, fake)
    guard.grant(RUN, max_usd=5.0)
    c.run([req(i=i) for i in range(3)], RUN, batch=True)
    bid = next(iter(fake.messages.batches.store))
    c._collect(bid, RUN)  # a second collect of the same batch records nothing new
    assert len(guard.entries()) == 3


def test_cache_returns_parsed_samples(guard, cache):
    guard.grant(RUN, max_usd=5.0)
    fake = FakeAnthropic([make_message(sample_payload("NOT_ACCURATE", ["p1"], 33))])
    client(guard, cache, fake).run([req()], RUN, batch=False)
    [hit] = client(guard, cache, None).run([req()], RUN, batch=False)
    assert hit.from_cache and hit.parsed.label == "NOT_ACCURATE"
    assert hit.parsed.verbal_confidence == 33 and hit.usage == Usage(1200, 400)


def test_batch_chunks_wait_for_earlier_chunks_when_the_cap_is_tight(tmp_path, cache):
    """Two chunks whose worst cases do not fit the monthly cap together are sent one after the
    other: the first chunk's measured cost replaces its reservation before the second goes."""
    fake = FakeAnthropic()
    reqs = [req(i=i) for i in range(10)]
    probe = client(SpyGuard(tmp_path / "probe", monthly_cap_usd=50.0, pricing=PRICING), cache)
    half = sum(probe.worst_usd(r, batch=True) for r in reqs[:5])
    tight = SpyGuard(tmp_path / "tight", monthly_cap_usd=half * 1.5, pricing=PRICING)
    tight.grant(RUN, max_usd=half * 1.9)
    c = client(tight, cache, fake, batch={"poll_seconds": 0, "max_requests": 5})
    results = c.run(reqs, RUN, batch=True)
    assert all(r.valid for r in results)
    assert len(fake.batch_requests) == 2 and all(len(b) == 5 for b in fake.batch_requests)
    assert len(tight.recorded) == 10


def test_batch_chunk_that_can_never_fit_still_raises(tmp_path, cache):
    fake = FakeAnthropic()
    reqs = [req(i=i) for i in range(4)]
    tight = SpyGuard(tmp_path / "tight", monthly_cap_usd=50.0, pricing=PRICING)
    c = client(tight, cache, fake, batch={"poll_seconds": 0, "max_requests": 2})
    tight.grant(RUN, max_usd=sum(c.worst_usd(r, batch=True) for r in reqs[:2]) * 0.5)
    with pytest.raises(BudgetExceeded):
        c.run(reqs, RUN, batch=True)
    assert fake.batch_requests == []
