"""The live pipeline end to end (graph.py): .tex/.bib -> resolution -> fetch -> retrieval ->
estimate (dry run) or verdicts (execute). All HTTP is mocked, the embedder and reranker are
fakes, and a FakeAnthropic answers the agent and the verifier. No network, no API."""

import json

import httpx
import pytest
from fakes import FakeAnthropic, FakeEmbedder, FakeReranker, default_responder, make_message
from live_fakes import (
    Router,
    answer_payload,
    body_sentences,
    http_client,
    openalex_result,
    tool_message,
)

from vericite import graph
from vericite.fetch.index import IndexCache
from vericite.fetch.sources import SourceFetcher
from vericite.resolve.tools import Scholar
from vericite.verify.budget import SpendGuard, SpendNotApproved, load_config
from vericite.verify.llm import LLMCache, LLMClient

RUN = "live-draft-haiku"
TEX = r"""\documentclass{article}
\begin{document}
\section{Results}
Drug A cut mortality by a third in adults with severe malaria \citep{alpha}.
The vaccine protected hamsters against a second infection \citep{beta}.
Volatility follows a jump-diffusion process with stochastic intensity \citep{gamma}.
A claim whose reference is missing from the bibliography \citep{nobib}.
\end{document}
"""
BIB = r"""
@article{alpha, title={Drug A and mortality in severe malaria}, author={Smith, Jane},
  year={2019}, doi={10.1/alpha}}
@article{beta, title={A hamster model of reinfection}, author={Lee, Kim}, year={2020}}
@article{gamma, title={Jumps in volatilty}, author={Merton, Robert}, year={2001}}
"""
ALPHA_JATS = (
    "<article><front><article-meta><title-group><article-title>Drug A and mortality in severe "
    "malaria</article-title></title-group><abstract><p>Drug A was tested.</p></abstract>"
    "</article-meta></front><body><sec><title>Introduction</title>"
    + "".join(f"<p>{s}</p>" for s in body_sentences("malaria", 40))
    + "</sec><sec><title>Results</title><p>Drug A reduced mortality by 33% in adults with "
    "severe malaria.</p>"
    + "".join(f"<p>{s}</p>" for s in body_sentences("adult", 20))
    + "</sec></body><back><ref-list><ref><mixed-citation>Old paper.</mixed-citation></ref>"
    "</ref-list></back></article>"
)
BETA_ABSTRACT = (
    "Hamsters infected with the virus developed lung lesions. Recovered hamsters were protected "
    "against rechallenge. Convalescent serum reduced viral replication in the lungs of naive "
    "hamsters."
)


def inverted(text: str) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for i, w in enumerate(text.split()):
        index.setdefault(w, []).append(i)
    return index


def openalex(request: httpx.Request) -> httpx.Response:
    path, params = request.url.path, request.url.params
    if path.endswith("doi:10.1/alpha"):
        w = openalex_result(
            "Drug A and mortality in severe malaria", 2019, "10.1/alpha", work_id="W10"
        )
        w["ids"]["pmcid"] = "https://www.ncbi.nlm.nih.gov/pmc/articles/101"
        return httpx.Response(200, json=w)
    if path.endswith("doi:10.1/beta") or path.endswith("doi:10.1/gamma"):
        doi = path.rsplit("doi:", 1)[1]
        text = BETA_ABSTRACT if "beta" in doi else "Jumps matter for option prices. " * 8
        w = openalex_result("x", 2020, doi) | {"abstract_inverted_index": inverted(text)}
        return httpx.Response(200, json=w)
    if "search" in params:
        if "hamster" in params["search"].lower():
            return httpx.Response(
                200,
                json={
                    "results": [
                        openalex_result(
                            "A hamster model of reinfection",
                            2020,
                            "10.1/beta",
                            work_id="W20",
                            authors=("Kim Lee",),
                        )
                    ]
                },
            )
        return httpx.Response(200, json={"results": []})
    return httpx.Response(404)


def router() -> Router:
    gamma = {
        "DOI": "10.1/gamma",
        "title": ["Jumps in volatility"],
        "author": [{"given": "Robert", "family": "Merton"}],
        "issued": {"date-parts": [[2001]]},
        "type": "journal-article",
    }
    return (
        Router()
        .add(r"api\.openalex\.org", openalex)
        .add(r"semanticscholar\.org/graph/v1/paper/search", {"data": []})
        .add(r"semanticscholar\.org", httpx.Response(404))
        .add(r"api\.crossref\.org/works\?", {"message": {"items": [gamma]}})
        .add(r"api\.crossref\.org", httpx.Response(404))
        .add(r"idconv", {"records": []})
        .add(r"europepmc/webservices/rest/PMC101/fullTextXML", ALPHA_JATS)
    )


def responder(params: dict, n: int):
    """Agent: one Crossref search, then pick c1. Verifier: the default fake samples."""
    if params.get("tools"):
        if len(params["messages"]) == 1:
            return tool_message([("crossref_search", {"query": "Merton jumps volatility 2001"})])
        return make_message(answer_payload("c1"))
    return default_responder(params, n)


class SpyGuard(SpendGuard):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.authorized: list[float] = []

    def authorize(self, run_id, worst_case):
        self.authorized.append(worst_case)
        super().authorize(run_id, worst_case)


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def make_env(tmp_path):
    """Fake HTTP, models and Anthropic client around ``graph.LiveDeps`` (also used by
    ``test_app_service.py``)."""
    (tmp_path / "draft.tex").write_text(TEX)
    (tmp_path / "refs.bib").write_text(BIB)
    cfg = load_config()
    # These tests cover the loop-off path explicitly; the loop-on path has its own test.
    cfg["research"] = {**cfg["research"], "enabled": False}
    r = router()
    http = http_client(r, tmp_path / "http")
    scholar = Scholar(http)
    fake = FakeAnthropic(responder=responder)
    guard = SpyGuard(tmp_path / "ledger", 50.0, cfg["pricing"])
    client = LLMClient(
        cfg,
        guard=guard,
        cache=LLMCache(tmp_path / "llm.sqlite"),
        client=fake,
        sleep=lambda s: None,
        progress=lambda m: None,
    )
    deps = graph.LiveDeps(
        http=http,
        scholar=scholar,
        fetcher=SourceFetcher(http, email=None, scholar=scholar, cache_dir=tmp_path / "docs"),
        index_cache=IndexCache(tmp_path / "cache"),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        client=client,
    )
    return {
        "tmp": tmp_path,
        "cfg": cfg,
        "router": r,
        "fake": fake,
        "guard": guard,
        "deps": deps,
        "llm_db": tmp_path / "llm.sqlite",
    }


def run(env, **kw):
    events = []
    out = graph.run_pipeline(
        env["tmp"] / "draft.tex",
        env["tmp"] / "refs.bib",
        RUN,
        cfg=kw.pop("cfg", env["cfg"]),
        deps=env["deps"],
        progress=events.append,
        **kw,
    )
    return out, events


ALLOWED_HOSTS = {
    "api.openalex.org",
    "api.semanticscholar.org",
    "api.crossref.org",
    "pmc.ncbi.nlm.nih.gov",
    "www.ebi.ac.uk",
}


def test_dry_run_end_to_end_reports_routes_coverage_and_estimate(env):
    live, events = run(env)
    s = live.summary()
    assert s["instances"] == 4 and s["cited_works"] == 4
    assert s["routes"] == {
        "doi": 1,
        "search": 1,
        "agent": 0,
        "needs_agent": 1,
        "unresolved": 0,
        "missing_bib": 1,
    }
    assert s["coverage"] == {"full_text": 1, "abstract_only": 1, "unverifiable": 1, "pending": 1}
    assert s["origins"] == {"pmc": 1, "abstract_only": 1}
    # retrieval ran for the two fetched papers; the abstract-only paper gives its whole abstract
    by_key = {i.cite_key: i.iid for i in live.instances}
    alpha_ev = live.evidence[by_key["alpha"]]
    assert 1 <= len(alpha_ev) <= 5 and any("33%" in p.text for p in alpha_ev)
    assert [p.section for p in live.evidence[by_key["beta"]]] == ["Abstract"] * 3
    est = live.estimate
    agent, verifier = est["stages"]["resolution agent"], est["stages"]["verifier (10 samples)"]
    assert agent["calls_worst"] == 8 and agent["worst"] > agent["expected"] > 0
    assert verifier["calls_expected"] == 30 and verifier["worst"] >= verifier["expected"] > 0
    assert est["stages"]["evidence checks"]["calls_worst"] == 0  # research.enabled: false
    text = graph.dry_run_text(live)
    assert f"approve: uv run vericite approve {RUN} --max-usd {est['approve_usd']:.2f}" in text
    assert "doi 1 · search 1 · needs-agent 1" in text and "pending agent 1" in text
    # no paid call, no API client used, nothing written to the LLM cache
    assert env["fake"].calls == [] and env["guard"].authorized == []
    assert not env["llm_db"].exists()
    assert env["router"].hosts() <= ALLOWED_HOSTS
    assert {e.stage for e in events} >= {
        "parsing",
        "resolving",
        "fetching",
        "retrieving",
        "estimating",
    }
    assert "verifying" not in {e.stage for e in events}


def test_dry_run_with_research_loop_estimates_checks(env):
    cfg = {**env["cfg"], "research": {**env["cfg"]["research"], "enabled": True}}
    live, _ = run(env, cfg=cfg)
    checks = live.estimate["stages"]["evidence checks"]
    assert checks["calls_worst"] == 4  # 2 checks for the full-text citation, 2 for the pending one
    assert checks["worst"] > checks["expected"] > 0
    assert env["fake"].calls == []


def test_execute_without_approval_sends_nothing(env):
    with pytest.raises(SpendNotApproved):
        run(env, execute=True)
    assert env["fake"].calls == []


def test_execute_runs_agent_checks_and_verifier_then_replays_from_cache(env):
    env["guard"].grant(RUN, 1.0)
    live, events = run(env, execute=True)
    by_key = {i.cite_key: i.iid for i in live.instances}
    assert live.routes == {"alpha": "doi", "beta": "search", "gamma": "agent"}
    assert (
        live.resolutions["gamma"].doi == "10.1/gamma" and live.resolutions["gamma"].tool_calls == 1
    )
    assert live.agent["gamma"]["turns"] == 2
    v = live.verdicts
    assert set(v) == set(by_key.values())
    assert v[by_key["alpha"]].coverage == "full_text" and len(v[by_key["alpha"]].samples) == 10
    assert v[by_key["beta"]].coverage == "abstract_only"
    assert [p.section for p in v[by_key["beta"]].evidence] == ["Abstract"] * 3
    assert v[by_key["gamma"]].coverage == "abstract_only"  # fetched after the agent resolved it
    missing = v[by_key["nobib"]]
    assert missing.label is None and missing.coverage == "unverifiable" and missing.cost_usd == 0
    statuses = live.statuses()
    assert statuses[by_key["nobib"]] == "NEEDS_REVIEW"
    assert all(v[i].trace.rounds for i in (by_key["alpha"], by_key["beta"]))
    n_calls = len(env["fake"].calls)
    assert n_calls == 2 + 30  # agent turns + 10 verifier samples for 3 citations
    assert len(env["guard"].authorized) == n_calls  # the guard saw every request
    assert live.summary()["cost_usd"] > 0
    assert "verifying" in {e.stage for e in events}
    assert "== live-draft-haiku (executed) ==" in graph.result_text(live)

    again, _ = run(env, execute=True)  # every call is cached now
    assert len(env["fake"].calls) == n_calls
    assert again.statuses() == statuses


def test_cli_prints_counts_only_and_writes_results_on_request(env, monkeypatch, capsys):
    monkeypatch.setattr(graph.LiveDeps, "from_config", classmethod(lambda cls, cfg: env["deps"]))
    rc = graph.main(
        [
            str(env["tmp"] / "draft.tex"),
            str(env["tmp"] / "refs.bib"),
            "--run-id",
            RUN,
            "--quiet",
            "--details",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "dry run" in out and f"vericite approve {RUN}" in out
    assert "| alpha | doi | full_text | pmc |" in out
    assert "mortality" not in out and "hamsters" not in out  # no draft text in the output
    env["guard"].grant(RUN, 1.0)
    dest = env["tmp"] / "out" / "verdicts.jsonl"
    rc = graph.main(
        [
            str(env["tmp"] / "draft.tex"),
            str(env["tmp"] / "refs.bib"),
            "--run-id",
            RUN,
            "--quiet",
            "--execute",
            "--out",
            str(dest),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    assert len(rows) == 4 and {r["route"] for r in rows} == {
        "doi",
        "search",
        "agent",
        "missing_bib",
    }
    assert rows[0]["document"]["origin"] == "pmc" and rows[0]["status"] in {
        "ACCURATE",
        "NOT_ACCURATE",
        "IRRELEVANT",
        "NEEDS_REVIEW",
    }


def test_cli_unapproved_execute_exits_cleanly(env, monkeypatch, capsys):
    monkeypatch.setattr(graph.LiveDeps, "from_config", classmethod(lambda cls, cfg: env["deps"]))
    rc = graph.main(
        [str(env["tmp"] / "draft.tex"), str(env["tmp"] / "refs.bib"), "--quiet", "--execute"]
    )
    assert rc == 2 and "Not approved" in capsys.readouterr().err
    assert env["fake"].calls == []


def test_default_run_id():
    cfg = load_config()
    assert (
        graph.default_run_id("data/demo/Planted Errors.tex", cfg, "claude-haiku-5-5")
        == "live-planted_errors-haiku"
    )


def test_live_retrieval_method_comes_from_the_live_config(env):
    """The final tool retrieves with live.retrieval_method (dense, F17); the default stays the
    experiments' frozen hybrid_rerank."""
    from vericite.research.evidence_check import ScopedSearcher

    assert graph.live_retrieval_method({}) == "hybrid_rerank"
    assert graph.live_retrieval_method(env["cfg"]) == env["cfg"]["live"]["retrieval_method"]
    for method in ("dense", "hybrid_rerank"):
        cfg = {**env["cfg"], "live": {**env["cfg"]["live"], "retrieval_method": method}}
        live, _ = run(env, cfg=cfg)
        scoped = [s for s in live.searchers.values() if isinstance(s, ScopedSearcher)]
        assert scoped and all(s.method == method for s in scoped)
