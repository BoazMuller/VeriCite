"""Reference resolution: deterministic (fuzzy title + year guardrail) and the Haiku agent
(tool-use loop through LLMClient with a fake client; cap and acceptance rules). No network."""

import hashlib
import json

import httpx
import pytest
from fakes import FakeAnthropic, default_responder, make_message
from live_fakes import Router, answer_payload, fixture, http_client, openalex_result, tool_message

from vericite.resolve import agent as ag
from vericite.resolve.deterministic import (
    ResolveSettings,
    bib_doi,
    normalize_title,
    resolve_deterministic,
    title_score,
)
from vericite.resolve.tools import Candidate, Scholar, ToolBox, arxiv_id, from_openalex, pmcid
from vericite.schemas import BibRef, ResolutionAnswer
from vericite.verify.budget import SpendGuard, SpendNotApproved, load_config
from vericite.verify.llm import LLMCache, LLMClient, LLMRequest, output_schema

CFG = load_config()
RUN = "live-test-haiku"
RUSSELL_DOI = "10.2807/1560-7917.es.2020.25.12.2000256"
RUSSELL = BibRef(
    key="russell2020",
    title="Estimating the infection and case fatality ratio for coronavirus disease (COVID-19) "
    "using age-adjusted data from the outbreak on the Diamond Princess cruise ship, February 2020",
    authors=["Russell, Timothy W."],
    year=2020,
    doi="10.2807/1560-7917.ES.2020.25.12.2000256",
)
TINDALE = BibRef(
    key="tindale2020",
    title="Evidence for transmission of COVID-19 prior to symptom onset",
    authors=["Tindale, Lauren C."],
    year=2020,
)


def scholar(router: Router, tmp_path=None) -> Scholar:
    return Scholar(http_client(router, tmp_path / "http" if tmp_path else None))


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def test_title_normalisation_and_score():
    assert (
        normalize_title("<i>Plasmodium</i> falciparum: a Révïew!")
        == "plasmodium falciparum a review"
    )
    assert title_score("Deep learning", "Deep Learning.") == 100
    assert title_score(
        "Serial interval of COVID-19 infections",
        "Serial interval of novel coronavirus (COVID-19) infections",
    ) == pytest.approx(80.85, abs=0.1)
    assert title_score(None, "x") == 0


def test_bib_doi_sources():
    b = BibRef(key="k", title="t")
    assert bib_doi(b.model_copy(update={"doi": "10.1/ABC"})) == "10.1/abc"
    assert bib_doi(b, {"url": "https://doi.org/10.5555/XyZ"}) == "10.5555/xyz"
    assert (
        bib_doi(b, {"eprint": "2001.01234v2", "archiveprefix": "arXiv"})
        == "10.48550/arxiv.2001.01234"
    )
    assert bib_doi(b, {"eprint": "hep-th/9901001"}) == "10.48550/arxiv.hep-th/9901001"
    assert bib_doi(b, {"url": "https://example.org"}) is None
    assert arxiv_id("https://arxiv.org/abs/2001.01234v3") == "2001.01234"
    assert pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/7118348") == "PMC7118348"


def test_openalex_normalisation_of_recorded_fixture():
    c = from_openalex(json.loads(fixture("openalex_work_russell.json")))
    assert c.doi == RUSSELL_DOI and c.year == 2020 and c.venue == "Eurosurveillance"
    assert c.ids["pmcid"] == "PMC7118348" and c.ids["pmid"] == "32234121"
    assert c.ids["openalex"] == "W3012883349"
    assert any("pmc.ncbi.nlm.nih.gov" in u for u in c.oa_urls)


# --------------------------------------------------------------------------------------------
# Deterministic resolution
# --------------------------------------------------------------------------------------------


def test_doi_route_via_openalex(tmp_path):
    router = Router().add(r"api\.openalex\.org/works/doi:", fixture("openalex_work_russell.json"))
    res = resolve_deterministic(RUSSELL, scholar(router, tmp_path))
    assert res.status == "doi" and res.doi == RUSSELL_DOI and res.year == 2020
    assert res.ids["pmcid"] == "PMC7118348" and "title match 100" in res.reason
    assert router.hosts() == {"api.openalex.org"}


def test_doi_route_falls_back_to_crossref(tmp_path):
    router = (
        Router()
        .add(r"api\.openalex\.org", httpx.Response(404))
        .add(r"api\.crossref\.org/works/10\.2807", fixture("crossref_work_russell.json"))
    )
    res = resolve_deterministic(RUSSELL, scholar(router, tmp_path))
    assert res.status == "doi" and "crossref" in res.reason and res.year == 2020


def test_mistyped_doi_is_not_trusted(tmp_path):
    wrong = openalex_result("Volatility of bond returns in emerging markets", 2020, "10.1/wrong")
    router = (
        Router()
        .add(r"api\.openalex\.org/works/doi:", wrong)
        .add(r"api\.openalex\.org/works\?", {"results": []})
        .add(r"api\.semanticscholar\.org", {"data": []})
    )
    res = resolve_deterministic(RUSSELL, scholar(router, tmp_path))
    assert res.status == "unresolved" and "title mismatch" in res.reason


def test_title_search_match_prefers_the_article(tmp_path):
    router = Router().add(r"api\.openalex\.org/works\?", fixture("openalex_search_tindale.json"))
    res = resolve_deterministic(TINDALE, scholar(router, tmp_path))
    assert res.status == "search_match" and res.doi == "10.7554/elife.57149"
    assert res.ids["pmcid"] == "PMC7386904" and "title 100" in res.reason
    assert router.count(r"semanticscholar") == 0


@pytest.mark.parametrize(
    "title, year, ok",
    [
        ("Evidence for transmission of COVID-19 prior to symptom onset", 2020, True),
        ("Evidence for transmission of COVID-19 prior to symptom onset", 2019, False),  # year
        ("Evidence of COVID-19 transmission before symptoms", 2020, False),  # fuzzy < 90
    ],
)
def test_fuzzy_and_year_guardrail(tmp_path, title, year, ok):
    found = openalex_result(
        "Evidence for transmission of COVID-19 prior to symptom onset", 2020, "10.7554/elife.57149"
    )
    router = (
        Router()
        .add(r"api\.openalex\.org/works\?", {"results": [found]})
        .add(r"api\.semanticscholar\.org", {"data": []})
    )
    bib = BibRef(key="k", title=title, authors=["Tindale, L."], year=year)
    res = resolve_deterministic(bib, scholar(router, tmp_path), settings=ResolveSettings())
    assert (res.status == "search_match") is ok
    if not ok:
        assert "OpenAlex: 1 candidates" in res.reason and router.count("semanticscholar") == 1


def test_no_year_needs_first_author(tmp_path):
    found = openalex_result("A model of jumps", 2001, None, authors=("Robert Merton",))
    router = (
        Router()
        .add(r"api\.openalex\.org/works\?", {"results": [found]})
        .add(r"semanticscholar", {"data": []})
    )
    ok = resolve_deterministic(
        BibRef(key="k", title="A model of jumps", authors=["Merton, R."]), scholar(router)
    )
    bad = resolve_deterministic(
        BibRef(key="k", title="A model of jumps", authors=["Smith, J."]), scholar(router)
    )
    assert ok.status == "search_match" and bad.status == "unresolved"


def test_semantic_scholar_second_and_arxiv_ids(tmp_path):
    s2 = {
        "data": [
            {
                "paperId": "abc",
                "title": "A model of jumps",
                "year": 2001,
                "authors": [{"name": "Robert Merton"}],
                "externalIds": {"ArXiv": "0101.00001"},
                "openAccessPdf": {"url": "https://arxiv.org/pdf/0101.00001"},
            }
        ]
    }
    router = (
        Router()
        .add(r"api\.openalex\.org/works\?", {"results": []})
        .add(r"semanticscholar.*search", s2)
    )
    res = resolve_deterministic(
        BibRef(key="k", title="A model of jumps", year=2001), scholar(router, tmp_path)
    )
    assert res.status == "search_match" and res.doi is None
    assert res.ids == {"s2": "abc", "arxiv": "0101.00001"} and "Semantic Scholar" in res.reason


# --------------------------------------------------------------------------------------------
# LLM layer: tool-use requests
# --------------------------------------------------------------------------------------------


def test_requests_without_tools_hash_as_before():
    req = LLMRequest(
        task="verifier", model="claude-haiku-5-5", user="u", output_model="VerifierSample"
    )
    payload = {
        "system": [],
        "user": "u",
        "schema": output_schema("VerifierSample"),
        "prompt_version": "",
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert req.prompt_hash == hashlib.sha256(canon.encode()).hexdigest()
    p = req.params()
    assert "tools" not in p and "tool_choice" not in p


def test_tool_requests_shape_and_batch_refused(tmp_path):
    req = ag.agent_request(TINDALE, {}, "no DOI", ag.AgentSettings())
    p = req.params()
    assert [t["name"] for t in p["tools"]] == [
        "crossref_search",
        "openalex_search",
        "semantic_scholar_search",
    ]
    assert all(
        t["strict"] and t["input_schema"]["additionalProperties"] is False for t in p["tools"]
    )
    assert "tool_choice" not in p and "temperature" not in p and "thinking" not in p
    assert p["output_config"]["effort"] == "medium"
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert "no DOI" in p["messages"][0]["content"] and "tindale2020" in p["messages"][0]["content"]
    client = LLMClient(
        CFG,
        guard=SpendGuard(tmp_path, 50, CFG["pricing"]),
        cache=LLMCache(tmp_path / "c.sqlite"),
        client=FakeAnthropic(),
    )
    with pytest.raises(ValueError):
        client.run([req], RUN, batch=True)


# --------------------------------------------------------------------------------------------
# Resolution agent
# --------------------------------------------------------------------------------------------


class SpyGuard(SpendGuard):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.authorized: list[float] = []

    def authorize(self, run_id, worst_case):
        self.authorized.append(worst_case)
        super().authorize(run_id, worst_case)


@pytest.fixture
def guard(tmp_path):
    g = SpyGuard(tmp_path / "ledger", 50.0, CFG["pricing"])
    g.grant(RUN, 1.0)
    return g


def agent_client(guard, tmp_path, outcomes, responder=default_responder):
    fake = FakeAnthropic(outcomes, responder=responder)
    client = LLMClient(
        CFG,
        guard=guard,
        cache=LLMCache(tmp_path / "llm.sqlite"),
        client=fake,
        sleep=lambda s: None,
        progress=lambda m: None,
    )
    return client, fake


NISHIURA = BibRef(
    key="nishiura2020",
    title="Serial interval of COVID-19 infections",
    authors=["Nishiura, Hiroshi"],
    year=2020,
)
NISHIURA_HIT = openalex_result(
    "Serial interval of novel coronavirus (COVID-19) infections",
    2020,
    "10.1016/j.ijid.2020.02.060",
    authors=("Hiroshi Nishiura",),
)


def search_router() -> Router:
    return (
        Router()
        .add(r"api\.openalex\.org/works\?", {"results": [NISHIURA_HIT]})
        .add(
            r"api\.openalex\.org/works/doi:",
            NISHIURA_HIT | {"ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/7128842"}},
        )
        .add(r"api\.crossref\.org", {"message": {"items": []}})
        .add(r"semanticscholar", {"data": []})
    )


def test_agent_loop_resolves_and_guards_every_turn(guard, tmp_path):
    outcomes = [
        tool_message([("openalex_search", {"query": "serial interval COVID-19 Nishiura 2020"})]),
        make_message(answer_payload("c1")),
    ]
    client, fake = agent_client(guard, tmp_path, outcomes)
    router = search_router()
    out = ag.resolve_with_agent(
        NISHIURA, client, RUN, scholar(router), failure="no DOI; best title 81"
    )
    res = out.resolution
    assert res.status == "agent_match" and res.doi == "10.1016/j.ijid.2020.02.060"
    assert res.tool_calls == 1 and out.turns == 2 and out.stop == "answered"
    assert res.ids["pmcid"] == "PMC7128842"  # enriched from OpenAlex after acceptance (free)
    assert "title 81" in res.reason
    assert len(guard.authorized) == 2  # one authorization per request
    second = fake.calls[1]
    assert "tool_choice" not in second and len(second["tools"]) == 3
    assistant, tool_results = second["messages"][1], second["messages"][2]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-turn"}
    assert tool_results["content"][0]["type"] == "tool_result"
    assert tool_results["content"][0]["tool_use_id"] == "toolu_00"
    assert (
        "c1 | title: Serial interval of novel coronavirus" in tool_results["content"][0]["content"]
    )
    ledger = [
        json.loads(line) for line in (tmp_path / "ledger" / "spend.jsonl").read_text().splitlines()
    ]
    assert [e["task"] for e in ledger] == ["resolution", "resolution"]
    assert out.cost_usd > 0


def test_agent_run_is_cached(guard, tmp_path):
    outcomes = [
        tool_message([("openalex_search", {"query": "serial interval"})]),
        make_message(answer_payload("c1")),
    ]
    client, fake = agent_client(guard, tmp_path, outcomes)
    first = ag.resolve_with_agent(NISHIURA, client, RUN, scholar(search_router()))
    n = len(fake.calls)
    again = ag.resolve_with_agent(NISHIURA, client, RUN, scholar(search_router()))
    assert len(fake.calls) == n == 2
    assert again.resolution == first.resolution and again.cost_usd == 0


def test_tool_call_cap_is_enforced(guard, tmp_path):
    many = [("openalex_search", {"query": f"query {i}"}) for i in range(8)]
    outcomes = [tool_message(many), make_message(answer_payload("c1"))]
    client, fake = agent_client(guard, tmp_path, outcomes)
    router = search_router()
    out = ag.resolve_with_agent(NISHIURA, client, RUN, scholar(router))
    assert out.resolution.tool_calls == 6
    assert router.count(r"openalex\.org/works\?") == 6  # the 7th and 8th searches never ran
    results = fake.calls[1]["messages"][2]["content"]
    assert [r.get("is_error", False) for r in results] == [False] * 6 + [True, True]
    assert "limit reached" in results[-1]["content"]
    assert out.resolution.status == "agent_match"


def test_tools_requested_after_the_cap_stop_the_loop(guard, tmp_path):
    many = [("crossref_search", {"query": f"q{i}"}) for i in range(6)]
    outcomes = [
        tool_message(many),
        tool_message([("openalex_search", {"query": "one more"})], ids=["toolu_x"]),
        tool_message([("openalex_search", {"query": "and another"})], ids=["toolu_y"]),
    ]
    client, fake = agent_client(guard, tmp_path, outcomes)
    out = ag.resolve_with_agent(NISHIURA, client, RUN, scholar(search_router()))
    assert out.stop == "tool_cap" and out.resolution.status == "unresolved"
    assert out.resolution.tool_calls == 6 and len(fake.calls) == 3


CAND = Candidate(
    source="openalex",
    title="Serial interval of novel coronavirus (COVID-19) infections",
    year=2020,
    doi="10.1/x",
)


@pytest.mark.parametrize(
    "bib_year, cand_year, explanation, candidate_id, accepted",
    [
        (2020, 2020, None, "c1", True),  # title 81 >= 80, same year
        (2020, 2021, None, "c1", True),  # year within +-1
        (2020, 2022, None, "c1", False),  # year off by 2, no explanation
        (2020, 2022, "the entry gives the preprint year", "c1", True),  # explained
        (2020, 2020, None, "c9", False),  # an id no tool returned
    ],
)
def test_acceptance_rules(bib_year, cand_year, explanation, candidate_id, accepted):
    bib = NISHIURA.model_copy(update={"year": bib_year})
    cands = {"c1": Candidate(**{**CAND.__dict__, "year": cand_year})}
    answer = ResolutionAnswer(**answer_payload(candidate_id, explanation=explanation))
    got, reason = ag.check_answer(bib, answer, cands, ag.AgentSettings())
    assert (got is not None) is accepted
    if explanation and accepted:
        assert "explained" in reason


def test_low_title_needs_explanation_and_unresolved_answers():
    cands = {"c1": Candidate(source="crossref", title="A different paper entirely", year=2020)}
    a = ResolutionAnswer(**answer_payload("c1"))
    assert ag.check_answer(NISHIURA, a, cands, ag.AgentSettings())[0] is None
    u = ResolutionAnswer(**answer_payload(None, status="unresolved"))
    got, reason = ag.check_answer(NISHIURA, u, cands, ag.AgentSettings())
    assert got is None and reason.startswith("agent: unresolved")
    assert ag.check_answer(NISHIURA, None, cands, ag.AgentSettings())[0] is None


def test_unapproved_agent_sends_nothing(tmp_path):
    guard = SpendGuard(tmp_path / "ledger", 50.0, CFG["pricing"])
    client, fake = agent_client(guard, tmp_path, [])
    with pytest.raises(SpendNotApproved):
        ag.resolve_with_agent(NISHIURA, client, RUN, scholar(search_router()))
    assert fake.calls == []


def test_toolbox_numbers_candidates_across_calls():
    router = search_router()
    box = ToolBox(scholar(router))
    text1, err1 = box.execute("openalex_search", {"query": "a"})
    text2, _ = box.execute("openalex_search", {"query": "b"})
    assert not err1 and "c1 |" in text1 and "c2 |" in text2 and set(box.candidates) == {"c1", "c2"}
    assert box.execute("openalex_search", {"query": " "})[1] is True
    assert box.execute("google", {"query": "x"})[1] is True


def test_agent_estimate_worst_exceeds_expected(tmp_path):
    s = ag.AgentSettings.from_config(CFG)
    first, expected, worst = ag.estimate_requests(NISHIURA, {}, "no DOI", s)
    assert len(expected) == s.expected_turns and len(worst) == s.max_tool_calls + 2
    client = LLMClient(
        CFG, guard=SpendGuard(tmp_path, 50, CFG["pricing"]), cache=LLMCache(tmp_path / "c.sqlite")
    )
    e, w = client.estimate(expected), client.estimate(worst)
    assert 0 < e.usd["standard"]["expected"] < w.usd["standard"]["worst"] < 0.05
    assert first.history == () and worst[-1].prompt_chars > worst[0].prompt_chars
