"""Spend guard: no paid Anthropic API call happens without the user's explicit approval.

Every paid call goes through `verify/llm.py`, and llm.py must call
`SpendGuard.authorize(run_id, worst_case_usd)` before each request or batch submission and
`SpendGuard.record(...)` after it. (A test checks that no other module imports `anthropic`.)

Approvals and the spend ledger live outside the repo in `~/.vericite/` (configurable):
- `approvals.json`: {run_id: {max_usd, created, expires, note}}. Written only by
  `vericite approve`, which needs an interactive terminal, so an agent cannot approve a run.
- `spend.jsonl`: one line per paid call with tokens and cost (also the cost log of plan §2.7).

Limits checked on every `authorize`:
1. the run has an unexpired approval;
2. spent-on-this-run + worst case <= the approved max_usd;
3. spent-this-calendar-month (UTC) + worst case <= budget.monthly_cap_usd.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


class SpendNotApproved(RuntimeError):
    """The run has no valid approval. Ask the user to run `vericite approve`."""


class BudgetExceeded(RuntimeError):
    """The call would exceed the run's approved max or the monthly cap."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens (billed as output)
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_read_tokens: int = 0


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _now() -> datetime:
    return datetime.now(UTC)


def cost_usd(model: str, usage: Usage, pricing: dict[str, Any], batch: bool = False) -> float:
    """Price one call from its token usage (USD). Rates are per million tokens."""
    if model not in pricing["models"]:
        raise KeyError(f"No pricing for model {model!r}; add it to configs/base.yaml")
    p = pricing["models"][model]
    prompt_tokens = (
        usage.input_tokens
        + usage.cache_write_5m_tokens
        + usage.cache_write_1h_tokens
        + usage.cache_read_tokens
    )
    long_ctx = "long_context_threshold" in p and prompt_tokens > p["long_context_threshold"]
    rate_in = p["long_context_input"] if long_ctx else p["input"]
    rate_out = p["long_context_output"] if long_ctx else p["output"]
    total = (
        usage.input_tokens * rate_in
        + usage.cache_write_5m_tokens * rate_in * pricing["cache_write_5m_multiplier"]
        + usage.cache_write_1h_tokens * rate_in * pricing["cache_write_1h_multiplier"]
        + usage.cache_read_tokens * p["cache_read"]
        + usage.output_tokens * rate_out
    ) / 1e6
    return total * (pricing["batch_discount"] if batch else 1.0)


def worst_case_usd(
    model: str,
    input_tokens: int,
    max_output_tokens: int,
    pricing: dict[str, Any],
    n_calls: int = 1,
    batch: bool = False,
) -> float:
    """Upper bound for `n_calls` identical requests: full input, output at max_tokens."""
    one = cost_usd(
        model, Usage(input_tokens=input_tokens, output_tokens=max_output_tokens), pricing, batch
    )
    return one * n_calls


class SpendGuard:
    def __init__(self, ledger_dir: Path | str, monthly_cap_usd: float, pricing: dict[str, Any]):
        self.dir = Path(os.path.expanduser(str(ledger_dir)))
        self.monthly_cap_usd = float(monthly_cap_usd)
        self.pricing = pricing
        self.approvals_path = self.dir / "approvals.json"
        self.ledger_path = self.dir / "spend.jsonl"

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None = None) -> SpendGuard:
        cfg = cfg or load_config()
        ledger_dir = os.environ.get("VERICITE_LEDGER_DIR", cfg["budget"]["ledger_dir"])
        return cls(ledger_dir, cfg["budget"]["monthly_cap_usd"], cfg["pricing"])

    # ---------- approvals ----------
    def approvals(self) -> dict[str, dict[str, Any]]:
        if not self.approvals_path.exists():
            return {}
        return json.loads(self.approvals_path.read_text())

    def _write_approvals(self, data: dict[str, dict[str, Any]]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.approvals_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.approvals_path)

    def grant(self, run_id: str, max_usd: float, hours: float = 24, note: str = "") -> dict:
        """Record an approval. Only `vericite approve` (interactive) should call this."""
        if max_usd <= 0:
            raise ValueError("max_usd must be positive")
        now = _now()
        data = self.approvals()
        data[run_id] = {
            "max_usd": float(max_usd),
            "created": now.isoformat(),
            "expires": (now + timedelta(hours=hours)).isoformat(),
            "note": note,
        }
        self._write_approvals(data)
        return data[run_id]

    def revoke(self, run_id: str) -> bool:
        data = self.approvals()
        found = data.pop(run_id, None) is not None
        self._write_approvals(data)
        return found

    # ---------- ledger ----------
    def entries(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        with open(self.ledger_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def spent_on_run(self, run_id: str) -> float:
        return sum(e["cost_usd"] for e in self.entries() if e["run_id"] == run_id)

    def spent_this_month(self, now: datetime | None = None) -> float:
        now = now or _now()
        prefix = now.strftime("%Y-%m")
        return sum(e["cost_usd"] for e in self.entries() if e["ts"].startswith(prefix))

    def record(
        self,
        run_id: str,
        model: str,
        usage: Usage,
        batch: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> float:
        cost = cost_usd(model, usage, self.pricing, batch)
        self.dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": _now().isoformat(),
            "run_id": run_id,
            "model": model,
            "batch": batch,
            **usage.__dict__,
            "cost_usd": round(cost, 8),
            **(meta or {}),
        }
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return cost

    # ---------- the gate ----------
    def authorize(self, run_id: str, worst_case: float) -> None:
        """Raise unless a call costing at most `worst_case` USD is allowed right now."""
        appr = self.approvals().get(run_id)
        if appr is None:
            raise SpendNotApproved(
                f"Run {run_id!r} is not approved. Show the user the dry-run estimate and ask them "
                f"to run:  uv run vericite approve {run_id} --max-usd <amount>"
            )
        if datetime.fromisoformat(appr["expires"]) < _now():
            raise SpendNotApproved(f"Approval for run {run_id!r} expired at {appr['expires']}.")
        run_spent = self.spent_on_run(run_id)
        if run_spent + worst_case > appr["max_usd"] + 1e-9:
            raise BudgetExceeded(
                f"Run {run_id!r}: spent ${run_spent:.4f} + next ${worst_case:.4f} "
                f"> approved ${appr['max_usd']:.2f}."
            )
        month_spent = self.spent_this_month()
        if month_spent + worst_case > self.monthly_cap_usd + 1e-9:
            raise BudgetExceeded(
                f"Month spend ${month_spent:.4f} + next ${worst_case:.4f} > monthly cap "
                f"${self.monthly_cap_usd:.2f}. Wait for the next month or raise the cap."
            )

    def status(self) -> dict[str, Any]:
        runs: dict[str, float] = {}
        for e in self.entries():
            runs[e["run_id"]] = runs.get(e["run_id"], 0.0) + e["cost_usd"]
        return {
            "month": _now().strftime("%Y-%m"),
            "spent_this_month": self.spent_this_month(),
            "monthly_cap": self.monthly_cap_usd,
            "approvals": self.approvals(),
            "spent_by_run": runs,
        }
