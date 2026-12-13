"""Token usage and API list-price equivalent of Claude sessions.

A Claude Code session cannot see its own token usage, so the orchestrating session runs this on the
finished session's transcript (JSONL) and records the result:
  - build sessions (approach 3): build_cost.tokens in the run records, plus a line in results/session_tokens.jsonl
  - every other session (training, evaluation, research): a line in results/session_tokens.jsonl
  - approach 2 (LLM prediction): llm_baseline.py sums the usage of each claude -p call itself (usage_totals below)

Usage:
  uv run python -m src.eval.session_tokens TRANSCRIPT.jsonl [...]

Counting: one entry per API message (assistant lines are de-duplicated by message id, because Claude Code
writes one line per content block with the same usage). output_tokens includes thinking tokens.
The dollar figure is what the same tokens would cost on the Claude API at list price; the sessions ran on a
subscription, so it is an equivalent, not a bill.
"""
import json, sys
from datetime import datetime

# USD per million tokens, Claude API list prices (claude-api skill table, cached 2026-11-03).
# Cache writes: 1.25 x input for the 5-minute TTL, 2 x input for the 1-hour TTL; cache reads as listed.
PRICES = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
}
PRICES_SOURCE = "Claude API list prices, claude-api skill table cached 2026-11-03; haiku cache read assumed 0.1 x input"
KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def usd(u: dict, model: str) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    cc = u.get("cache_creation") or {}
    w1h = cc.get("ephemeral_1h_input_tokens")
    w5m = cc.get("ephemeral_5m_input_tokens")
    write = u.get("cache_creation_input_tokens") or 0
    if w1h is None and w5m is None:
        w1h, w5m = 0, write          # no split given: price as 5-minute writes
    cost = (u.get("input_tokens") or 0) * p["input"] + (w5m or 0) * 1.25 * p["input"] + (w1h or 0) * 2.0 * p["input"] \
        + (u.get("cache_read_input_tokens") or 0) * p["cache_read"] + (u.get("output_tokens") or 0) * p["output"]
    return cost / 1e6


def usage_totals(usages: list[tuple[dict, str]]) -> dict:
    """Sum a list of (usage dict, model id) pairs."""
    t: dict = {k: 0 for k in KEYS}
    t["thinking_tokens"] = 0
    cost, models = 0.0, {}
    for u, model in usages:
        for k in KEYS:
            t[k] += u.get(k) or 0
        t["thinking_tokens"] += ((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
        c = usd(u, model)
        cost = None if (cost is None or c is None) else cost + c
        models[model] = models.get(model, 0) + 1
    t["tokens_total"] = sum(t[k] for k in KEYS)
    t["api_list_usd_equivalent"] = None if cost is None else round(cost, 2)
    t["n_api_calls"] = len(usages)
    t["models"] = models
    t["prices_source"] = PRICES_SOURCE
    return t


def session_usage(path: str) -> dict:
    by_id, first, last = {}, None, None
    for line in open(path):
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = j.get("timestamp")
        if ts:
            first = first or ts
            last = ts
        m = j.get("message") or {}
        if j.get("type") == "assistant" and m.get("usage") and m.get("model") != "<synthetic>":
            by_id[m.get("id") or j.get("uuid")] = (m["usage"], m.get("model"))
    out = usage_totals(list(by_id.values()))
    out["transcript"] = path
    out["first_timestamp"], out["last_timestamp"] = first, last
    if first and last:
        f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
        out["wallclock_min"] = round((f(last) - f(first)).total_seconds() / 60, 1)
    return out


def log_session(path: str, session: str, role: str, description: str, phase: str,
                out: str = "results/session_tokens.jsonl", kind: str = "Claude Code subagent") -> dict:
    """Append one line for a finished session to results/session_tokens.jsonl (append only; never rewrites)."""
    u = session_usage(path)
    u["transcript"] = "~/.claude/projects/.../" + path.split("/")[-1]
    line = {"session": session, "role": role, "description": description, "phase": phase, "kind": kind, **u}
    with open(out, "a") as f:
        f.write(json.dumps(line) + "\n")
    return line


if __name__ == "__main__":
    # print:  python -m src.eval.session_tokens T.jsonl [...]
    # log:    python -m src.eval.session_tokens --log T.jsonl SESSION ROLE DESCRIPTION PHASE
    if sys.argv[1] == "--log":
        print(json.dumps(log_session(*sys.argv[2:7])))
    else:
        for p in sys.argv[1:]:
            print(json.dumps(session_usage(p)))
