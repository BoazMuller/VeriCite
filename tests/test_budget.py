"""Spend guard: no approval -> no call; caps enforced; costs priced correctly."""

import ast
from pathlib import Path

import pytest

from vericite.verify.budget import (
    BudgetExceeded,
    SpendGuard,
    SpendNotApproved,
    Usage,
    cost_usd,
    load_config,
    worst_case_usd,
)

CFG = load_config()
PRICING = CFG["pricing"]


@pytest.fixture
def guard(tmp_path):
    return SpendGuard(tmp_path, monthly_cap_usd=10.0, pricing=PRICING)


def test_unapproved_run_is_refused(guard):
    with pytest.raises(SpendNotApproved):
        guard.authorize("pilot", 0.01)


def test_approved_run_passes_then_hits_run_cap(guard):
    guard.grant("pilot", max_usd=1.0)
    guard.authorize("pilot", 0.5)
    guard.record("pilot", "claude-sonnet-5-5", Usage(input_tokens=100_000, output_tokens=60_000))
    assert guard.spent_on_run("pilot") == pytest.approx(0.2 + 0.6)
    with pytest.raises(BudgetExceeded):
        guard.authorize("pilot", 0.3)


def test_monthly_cap(guard):
    guard.grant("big", max_usd=100.0)
    guard.record("big", "claude-sonnet-5-5", Usage(output_tokens=950_000))  # $9.50
    with pytest.raises(BudgetExceeded):
        guard.authorize("big", 0.6)


def test_expired_and_revoked(guard):
    guard.grant("r", max_usd=1.0, hours=-1)
    with pytest.raises(SpendNotApproved):
        guard.authorize("r", 0.01)
    guard.grant("r", max_usd=1.0)
    assert guard.revoke("r")
    with pytest.raises(SpendNotApproved):
        guard.authorize("r", 0.01)


def test_cost_matches_observed_haiku_call():
    # Observed with claude -p on 29 Nov 2026: reported $0.0092653.
    u = Usage(input_tokens=1226, output_tokens=103, cache_write_1h_tokens=45456)
    assert cost_usd("claude-haiku-5-5", u, PRICING) == pytest.approx(0.0092653, rel=1e-3)


def test_batch_discount_and_worst_case():
    u = Usage(input_tokens=2000, output_tokens=950)
    std = cost_usd("claude-haiku-5-5", u, PRICING)
    assert cost_usd("claude-haiku-5-5", u, PRICING, batch=True) == pytest.approx(std / 2)
    assert worst_case_usd("claude-haiku-5-5", 2000, 950, PRICING, n_calls=10) == pytest.approx(
        10 * std
    )


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        cost_usd("claude-opus-5-5", Usage(input_tokens=1), PRICING)


def test_only_llm_module_imports_anthropic():
    """All paid calls must go through verify/llm.py, which applies the spend guard."""
    src = Path(__file__).resolve().parents[1] / "src" / "vericite"
    allowed = {src / "verify" / "llm.py"}
    offenders = []
    for path in src.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            is_anthropic = any(n == "anthropic" or n.startswith("anthropic.") for n in names)
            if is_anthropic and path not in allowed:
                offenders.append(str(path))
    assert not offenders, f"anthropic imported outside verify/llm.py: {offenders}"


def test_llm_module_uses_guard_once_it_calls_anthropic():
    llm = Path(__file__).resolve().parents[1] / "src" / "vericite" / "verify" / "llm.py"
    text = llm.read_text()
    if "anthropic" in text.split('"""', 2)[-1]:  # ignore the docstring
        assert "authorize(" in text and "record(" in text, "llm.py must use SpendGuard"
