#!/usr/bin/env bash
# PreToolUse guard for coding agents in this repo (see CLAUDE.md "Spending and secrets").
# Blocks: reading or printing the API key, approving spend, and editing the approval ledger.
# Approving paid runs is the user's job: `uv run vericite approve ...` in their own terminal.
input="$(cat)"
tool="$(printf '%s' "$input" | jq -r '.tool_name // ""')"
cmd="$(printf '%s' "$input" | jq -r '.tool_input.command // ""')"
path="$(printf '%s' "$input" | jq -r '.tool_input.file_path // .tool_input.path // ""')"

deny() {
  jq -n --arg r "$1" '{hookSpecificOutput: {hookEventName: "PreToolUse",
    permissionDecision: "deny", permissionDecisionReason: $r}}'
  exit 0
}

case "$tool" in
  Bash)
    # Only actual invocations (at the start of a command), not the phrase inside text or docs.
    if printf '%s' "$cmd" | grep -Eq '(^|[;&|(`]|\$\()[[:space:]]*([A-Z_]+=[^[:space:]]*[[:space:]]+)*(uv[[:space:]]+run[[:space:]]+)?(vericite|python[0-9.]*[[:space:]]+-m[[:space:]]+vericite\.cli)[[:space:]]+approve|guard\.grant\(|SpendGuard[^;]*\.grant\('; then
      deny "Approving paid runs is reserved for the user. Show the dry-run estimate and ask them to run: uv run vericite approve <run_id> --max-usd <amount>"
    fi
    if printf '%s' "$cmd" | grep -Eq '\.vericite/(approvals|spend)|approvals\.json|spend\.jsonl' \
       && printf '%s' "$cmd" | grep -Eq '(>|tee|rm |mv |cp |sed -i|truncate|python|echo)'; then
      deny "The approval file and spend ledger may only be changed by the vericite CLI and llm.py."
    fi
    if printf '%s' "$cmd" | grep -Eq '(^|[^.[:alnum:]_])\.env([^.[:alnum:]_]|$)|ANTHROPIC_API_KEY|printenv|^env$|[;&|][[:space:]]*env[[:space:]]*($|[;&|])'; then
      deny "Do not read or print secrets (.env / ANTHROPIC_API_KEY); code loads them via python-dotenv. If you were only writing text that mentions .env (docs, heredocs), use the Write/Edit tools instead of a shell command."
    fi
    ;;
  Read|Edit|Write|MultiEdit|NotebookEdit|Grep)
    base="$(basename "$path")"
    if [ "$base" = ".env" ] || { [[ "$base" == .env.* ]] && [ "$base" != ".env.example" ]; }; then
      deny "Secrets file is off-limits to agents."
    fi
    case "$path" in
      *.vericite/approvals.json|*.vericite/spend.jsonl)
        [ "$tool" = Read ] || deny "The approval file and spend ledger are written only by the vericite CLI and llm.py." ;;
    esac
    ;;
esac
exit 0
