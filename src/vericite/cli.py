"""`vericite` command: spend status and run approvals (the human side of the spend guard).

    uv run vericite budget                         # what has been spent, open approvals
    uv run vericite approve RUN_ID --max-usd 5     # interactive; you type the run id to confirm
    uv run vericite revoke RUN_ID

`approve` refuses to run without an interactive terminal, so a coding agent cannot approve
its own runs. Approvals expire (default 24 h).
"""

from __future__ import annotations

import argparse
import json
import sys

from vericite.verify.budget import SpendGuard


def _budget(guard: SpendGuard, _: argparse.Namespace) -> int:
    s = guard.status()
    print(f"Month {s['month']}: spent ${s['spent_this_month']:.4f} of ${s['monthly_cap']:.2f} cap")
    if s["spent_by_run"]:
        print("Spent by run:")
        for run, usd in sorted(s["spent_by_run"].items()):
            print(f"  {run}: ${usd:.4f}")
    print("Approvals:" if s["approvals"] else "Approvals: none")
    for run, a in s["approvals"].items():
        print(f"  {run}: max ${a['max_usd']:.2f}, expires {a['expires']}  {a.get('note', '')}")
    return 0


def _approve(guard: SpendGuard, args: argparse.Namespace) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "Refusing: `vericite approve` must be run by a person in an interactive terminal.",
            file=sys.stderr,
        )
        return 2
    s = guard.status()
    remaining = s["monthly_cap"] - s["spent_this_month"]
    print(
        f"Approve run {args.run_id!r} to spend up to ${args.max_usd:.2f} within {args.hours:g} h."
    )
    print(f"This month: ${s['spent_this_month']:.2f} spent, ${remaining:.2f} left under the cap.")
    if args.max_usd > remaining:
        print(
            "Warning: the approval is larger than what is left this month; "
            "the monthly cap will stop the run early."
        )
    typed = input("Type the run id to confirm: ").strip()
    if typed != args.run_id:
        print("Not confirmed; nothing approved.")
        return 1
    a = guard.grant(args.run_id, args.max_usd, args.hours, args.note)
    print("Approved:", json.dumps(a))
    return 0


def _revoke(guard: SpendGuard, args: argparse.Namespace) -> int:
    print("Revoked." if guard.revoke(args.run_id) else "No such approval.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vericite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget", help="show spend and approvals").set_defaults(fn=_budget)
    ap = sub.add_parser("approve", help="approve a paid run (interactive)")
    ap.add_argument("run_id")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--note", default="")
    ap.set_defaults(fn=_approve)
    rv = sub.add_parser("revoke", help="remove an approval")
    rv.add_argument("run_id")
    rv.set_defaults(fn=_revoke)
    args = parser.parse_args(argv)
    return args.fn(SpendGuard.from_config(), args)


if __name__ == "__main__":
    raise SystemExit(main())
