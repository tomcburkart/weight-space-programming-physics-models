"""Approach 2: Claude predicts PDE field values directly in text, with no tools (Fisher-KPP 1D, Gray-Scott 2D).

Each case is a fresh non-interactive Claude Code session (`claude -p`) started in an empty directory with
all built-in tools and MCP servers disabled. Prompt, raw stream-json transcript and parsed answer are saved
under llm_runs/<run>/<case>/. Any tool call in a transcript marks that run invalid (kept, excluded).

Protocol v2 (2026-11-26, after the first 20 cases):
- Thinking summaries are saved: `--thinking-display summarized` makes Claude Code return a prose summary of the
  model's thinking (raw thinking is not available); it is written to reasoning.md per case, per attempt.
- Answer format: 16 values per line, each line labelled with time and first index ("t=0.1 i=16: ..."), so that a
  miscount is local and easy to avoid. The first 20 cases used one 128-value line per time; 8 of 20 miscounted.
- One format-repair turn: if the answer block cannot be parsed, the same session is resumed once with a message that
  names only the malformed or missing lines (no information about the reference). Counted in cost, recorded.
- One fresh retry: if the reply has no BEGIN/END block at all (e.g. stopped by a safety classifier), the case is
  run once more in a new session. Both attempts are kept and recorded.

Gray-Scott case (phase 4, briefs/phase4_llm_gray_scott.md, --case gray_scott): the phase 3 k = 8 grid, 8 x 8 points
x_i = y_j = -1 + 0.25 i of the stored 128 x 128 data (u[..., ::16, ::16]), both species (128 values per snapshot),
snapshots t = 10, 20, ..., 100. Answer lines "t=10 A j=0: v_0 ... v_7" (one grid row j, values ordered by i), 16 lines
per time. Same repair turn and fresh retry as protocol v2. Metrics: VRMSE (The Well, channel mean) and nRMSE per
snapshot, persistence (copy t = 0), out-of-range flags; comparison with the saved phase 3 k = 8 test predictions
(data/eval_coarsening/test/, nothing re-run). One record per regime (phase 4); per-case detail in
results/phase4/llm_gray_scott.jsonl.

Usage limit (both cases): if a call returns the account's usage-limit message (or another error without any output),
the call is not counted as an answer: all workers pause, then the same call is repeated (USAGE_LIMIT_WAIT_S between
checks, at most USAGE_LIMIT_MAX_WAIT_S in total). Aborted calls are listed in the case summary.

Usage:
  uv run python -m src.eval.llm_baseline --pilot --run NAME # one validation case, no record
  uv run python -m src.eval.llm_baseline --n-per-pair 5     # 5 test ICs per (nu, rho), records appended
  --run NAME writes to llm_runs/NAME/ (default fisher_kpp_v2; the protocol-v1 runs are in llm_runs/fisher_kpp/)
  uv run python -m src.eval.llm_baseline --case gray_scott --pilot          # llm_runs/gray_scott_v2_pilot/
  uv run python -m src.eval.llm_baseline --case gray_scott --n-per-pair 5   # llm_runs/gray_scott_v2/, records
  uv run python -m src.eval.llm_baseline --case gray_scott --record-completed  # records from completed cases only
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from src.eval import metrics, records
from src.eval.session_tokens import usage_totals

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "llm_runs" / "fisher_kpp_v2"  # set by --run
CWD = ROOT / "llm_runs" / "_cwd"  # empty working directory for the LLM sessions
PAIRS = [(2.5e-4, 1.0), (2.5e-4, 10.0), (1e-3, 1.0), (1e-3, 10.0)]
NX = 128          # LLM grid: every 2nd point of the 256-point grid
STRIDE = 2
SNAP_IDX = list(range(20, 201, 20))  # t = 0.1, 0.2, ..., 1.0 at dt = 0.005
MODEL = "claude-opus-5-5"
CLI = ["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
       "--disallowedTools", "Bash,Read,Write,Edit,WebFetch,WebSearch,Glob,Grep,Task,Agent,NotebookEdit",
       "--output-format", "stream-json", "--verbose", "--thinking-display", "summarized"]
CHUNK = 16        # values per answer line
PROTOCOL = "v2"

PROMPT = """You are taking part in a benchmark of how well a language model can predict the solution of a partial \
differential equation by reasoning alone. You must not use any tools, code execution, files, web access or \
external resources: answer from your own reasoning only. (Tools are disabled in this session.)

Equation (Fisher-KPP, 1D):
    du/dt = nu * d2u/dx2 + rho * u * (1 - u)
Parameters: nu = {nu}, rho = {rho}
Domain: x in [0, 1), periodic boundary conditions.
Grid: {nx} points, x_i = i / {nx} for i = 0, ..., {nxm1} (dx = {dx}).
The reference solution is a highly accurate numerical solution of this equation.

Initial condition u(x_i, t=0), {nx} values in order i = 0..{nxm1}, {chunk} per line (i = index of the first value):
{ic}

Task: predict u at the {nx} grid points at the times t = {times}.

Output format (must be followed exactly so it can be parsed): after any reasoning, write a line BEGIN, then for each
time in the order above, {nlines} lines of {chunk} values each:
t=0.1 i=0: v_0 v_1 ... v_{chunkm1}
t=0.1 i={chunk}: v_{chunk} ... v_{chunk2m1}
...
t=0.1 i={lastchunk}: v_{lastchunk} ... v_{nxm1}
t=0.2 i=0: ...
Each line has exactly {chunk} space-separated numbers with 4 decimals; i is the grid index of the line's first value.
That is {nlines} lines per time and {ntot} lines in total. Then a line END. Nothing after END."""


def load_cases(n_per_pair: int, split: str = "test"):
    cases = []
    for nu, rho in PAIRS:
        d = np.load(ROOT / "data" / "fisher_kpp" / split / f"nu{nu}_rho{rho}.npz")
        u = d["u"][:n_per_pair, :, ::STRIDE].astype(np.float64)  # (n, 201, 128)
        for i in range(u.shape[0]):
            cases.append({"id": f"nu{nu}_rho{rho}_{split}{i:02d}", "nu": nu, "rho": rho, "u": u[i]})
    return cases


def make_prompt(c) -> str:
    u0 = c["u"][0]
    ic = "\n".join(f"i={i0}: " + " ".join(f"{v:.4f}" for v in u0[i0:i0 + CHUNK]) for i0 in range(0, NX, CHUNK))
    times = ", ".join(f"{0.005 * k:.1f}" for k in SNAP_IDX)
    return PROMPT.format(nu=c["nu"], rho=c["rho"], nx=NX, nxm1=NX - 1, dx=1 / NX, ic=ic, times=times,
                         chunk=CHUNK, chunkm1=CHUNK - 1, chunk2m1=2 * CHUNK - 1, lastchunk=NX - CHUNK,
                         nlines=NX // CHUNK, ntot=NX // CHUNK * len(SNAP_IDX))


def parse(text: str):
    """Returns (prediction (n_snap, NX) or None, error message or None, list of problem lines)."""
    m = re.search(r"^BEGIN\s*$(.*?)^END\s*$", text, re.S | re.M)
    if not m:
        return None, "no BEGIN/END block", []
    chunks = {}
    for line in m.group(1).strip().splitlines():
        mm = re.match(r"\s*t\s*=\s*([0-9.]+)\s+i\s*=\s*(\d+)\s*:\s*(.*)$", line)
        if mm:
            chunks[(round(float(mm.group(1)), 3), int(mm.group(2)))] = [float(v) for v in mm.group(3).split()]
    want_t = [round(0.005 * k, 3) for k in SNAP_IDX]
    problems = []
    for t in want_t:
        for i0 in range(0, NX, CHUNK):
            v = chunks.get((t, i0))
            if v is None:
                problems.append(f"line 't={t:g} i={i0}' is missing")
            elif len(v) != CHUNK:
                problems.append(f"line 't={t:g} i={i0}' has {len(v)} values instead of {CHUNK}")
    if problems:
        return None, f"{len(problems)} bad lines", problems
    return np.array([sum((chunks[(t, i0)] for i0 in range(0, NX, CHUNK)), []) for t in want_t]), None, []


REPAIR = """Your answer block could not be parsed:
{problems}
Write the complete block again, from BEGIN to END, with the same predictions and exactly {chunk} values on every \
line, in the format given in the first message. Nothing after END."""


CALL_TIMEOUT_S = 3600                 # per claude -p call (set per case in main)
USAGE_LIMIT_WAIT_S = 900              # pause between checks after a usage-limit message
USAGE_LIMIT_MAX_WAIT_S = 30 * 3600    # give up after this much waiting in total
OTHER_ERROR_RETRIES, OTHER_ERROR_WAIT_S = 5, 120
LIMIT_RE = re.compile(r"usage limit|hit your [\w -]*limit|spend limit|limit reached|limit will reset|limit resets|"
                      r"resets? at|rate.?limit|out of (extra )?usage|429", re.I)
_PAUSE = {"until": 0.0}
_PAUSE_LOCK = threading.Lock()


def _events(stdout: str):
    out = []
    for line in stdout.splitlines():
        if line.strip().startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _infra_failure(p, events):
    """None if the call produced a model response; else ("limit" | "error", message). A usage-limit message counts
    whatever the output tokens; any other error only if no output came back (a classifier stop is a response)."""
    res = next((e for e in events if e.get("type") == "result"), None) or {}
    text = (res.get("result") or "") if isinstance(res.get("result"), str) else ""
    out_tok = (res.get("usage") or {}).get("output_tokens") or 0
    failed = p.returncode != 0 or bool(res.get("is_error")) or not res
    msg = (text + " | " + (p.stderr or "")[-1000:]).strip(" |")[:500]
    if failed and LIMIT_RE.search(text + " " + (p.stderr or "")[-2000:]):
        return "limit", msg
    if failed and out_tok == 0:
        return "error", msg or f"exit {p.returncode}, no result event"
    return None


def _wait_pause():
    while True:
        with _PAUSE_LOCK:
            left = _PAUSE["until"] - time.time()
        if left <= 0:
            return
        time.sleep(min(left, 60))


def _call(cmd, prompt):
    """One claude -p call. Usage-limit messages and empty error replies are not answers: wait and repeat the call.
    Returns (process, events, wall seconds of the counted call, list of aborted calls)."""
    aborted, waited, n_err = [], 0.0, 0
    while True:
        _wait_pause()
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=CWD, timeout=CALL_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            p = subprocess.CompletedProcess(cmd, -9, so, f"timeout after {CALL_TIMEOUT_S} s")
        events = _events(p.stdout)
        w = time.perf_counter() - t0
        fail = _infra_failure(p, events) if p.returncode != -9 else None
        if fail is None:
            return p, events, w, aborted
        kind, msg = fail
        res = next((e for e in events if e.get("type") == "result"), {})
        aborted.append({"kind": kind, "message": msg, "exit": p.returncode, "wall_s": w, "usage": res.get("usage"),
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if kind == "limit":
            if waited > USAGE_LIMIT_MAX_WAIT_S:
                return p, events, w, aborted
            with _PAUSE_LOCK:
                _PAUSE["until"] = max(_PAUSE["until"], time.time() + USAGE_LIMIT_WAIT_S)
            print(f"[{time.strftime('%H:%M:%S')}] usage limit: {msg[:200]!r}; pausing {USAGE_LIMIT_WAIT_S} s",
                  flush=True)
            waited += USAGE_LIMIT_WAIT_S
        else:
            n_err += 1
            if n_err > OTHER_ERROR_RETRIES:
                return p, events, w, aborted
            print(f"[{time.strftime('%H:%M:%S')}] call error without output: {msg[:200]!r}; retry in "
                  f"{OTHER_ERROR_WAIT_S} s", flush=True)
            time.sleep(OTHER_ERROR_WAIT_S)


def _reasoning(events) -> str:
    blocks = [b.get("thinking", "") for e in events if e.get("type") == "assistant"
              for b in e.get("message", {}).get("content", []) if b.get("type") == "thinking"]
    return "\n\n".join(b for b in blocks if b)


def _add_usage(total: dict, u: dict | None):
    for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        total[k] = total.get(k, 0) + ((u or {}).get(k) or 0)
    total["thinking_tokens"] = total.get("thinking_tokens", 0) + \
        (((u or {}).get("output_tokens_details") or {}).get("thinking_tokens") or 0)


def _fk_score(c, pred, d) -> dict:
    ref = c["u"][SNAP_IDX]
    per_t = metrics.nrmse_per_time(pred[None], ref[None])[0]
    persist = metrics.nrmse_per_time(np.repeat(c["u"][:1], len(SNAP_IDX), 0)[None], ref[None])[0]
    np.save(d / "prediction.npy", pred)
    return dict(nrmse_per_snapshot=per_t.tolist(), nrmse=float(per_t.mean()),
                persistence_nrmse=float(persist.mean()), out_of_range=bool((pred < -0.01).any() or (pred > 1.01).any()))


FK = {"make_prompt": make_prompt, "parse": parse, "chunk": CHUNK, "score": _fk_score,
      "meta": lambda c: {"nu": c["nu"], "rho": c["rho"]}}
SPEC = FK  # set by --case


def run_case(c, effort: str | None):
    d = OUT / c["id"]
    d.mkdir(parents=True, exist_ok=True)
    prompt = SPEC["make_prompt"](c)
    (d / "prompt.txt").write_text(prompt)
    cmd = CLI + (["--effort", effort] if effort else [])
    attempts, usage, wall, invalid, aborted_calls = [], {}, 0.0, [], []
    pred = perr = None
    text, init = "", {}
    for attempt in (1, 2):                      # attempt 2 only if attempt 1 had no answer block
        tag = f"attempt{attempt}"
        p, events, w, ab = _call(cmd, prompt)
        turns = [("initial", p, events, w, ab)]
        init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
        result = next((e for e in events if e.get("type") == "result"), {})
        text = result.get("result", "")
        pred, perr, problems = SPEC["parse"](text)
        if pred is None and problems and init.get("session_id"):   # one format-repair turn, same session
            msg = REPAIR.format(problems="\n".join(f"- {x}" for x in problems[:40]), chunk=SPEC["chunk"])
            p2, ev2, w2, ab2 = _call(cmd + ["--resume", init["session_id"]], msg)
            turns.append(("repair", p2, ev2, w2, ab2))
            res2 = next((e for e in ev2 if e.get("type") == "result"), {})
            text = res2.get("result", "")
            (d / f"{tag}_repair_message.txt").write_text(msg)
            pred, perr, problems = SPEC["parse"](text)
        rec = {"attempt": attempt, "turns": []}
        for name, pp, ev, ww, abl in turns:
            (d / f"{tag}_{name}_transcript.jsonl").write_text(pp.stdout)
            (d / f"{tag}_{name}_reasoning.md").write_text(_reasoning(ev))
            res = next((e for e in ev if e.get("type") == "result"), {})
            (d / f"{tag}_{name}_answer.txt").write_text(res.get("result", ""))
            _add_usage(usage, res.get("usage"))
            for a in abl:                       # aborted calls (usage limit, empty errors): cost counted, not answers
                _add_usage(usage, a.get("usage"))
                aborted_calls.append({"attempt": attempt, "turn": name, **a})
            wall += ww
            ini = next((e for e in ev if e.get("type") == "system" and e.get("subtype") == "init"), {})
            tool_uses = [b for e in ev if e.get("type") == "assistant"
                         for b in e.get("message", {}).get("content", []) if b.get("type") in ("tool_use", "server_tool_use")]
            if ini.get("tools") or ini.get("mcp_servers"):
                invalid.append(f"{tag} {name}: tools available: {ini.get('tools')} {ini.get('mcp_servers')}")
            if tool_uses:
                invalid.append(f"{tag} {name}: {len(tool_uses)} tool calls")
            rec["turns"].append({"turn": name, "exit": pp.returncode, "wall_s": ww, "usage": res.get("usage"),
                                 "reasoning_chars": len(_reasoning(ev)), "stderr_tail": pp.stderr[-300:]})
        rec["parse_error"] = perr
        attempts.append(rec)
        if perr != "no BEGIN/END block":
            break
    (d / "answer.txt").write_text(text)
    out = {"id": c["id"], **SPEC["meta"](c), "protocol": PROTOCOL, "wall_s": wall,
           "exit": attempts[-1]["turns"][-1]["exit"], "invalid": invalid, "parse_error": perr,
           "n_attempts": len(attempts), "repair_turns": sum(len(a["turns"]) - 1 for a in attempts),
           "attempts": attempts, "usage": usage, "model": init.get("model"),
           "claude_code_version": init.get("claude_code_version"), "api_key_source": init.get("apiKeySource")}
    if aborted_calls:
        out["aborted_calls"] = aborted_calls
    if pred is not None:
        out.update(SPEC["score"](c, pred, d))
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"[{time.strftime('%H:%M:%S')}] done {c['id']}: parse_error={perr} invalid={invalid} "
          f"wall={wall:.0f}s out_tokens={usage.get('output_tokens')}", flush=True)
    return out


# ================================================================ Gray-Scott 2D (phase 4)
GS_REGIMES = {"gliders": (0.014, 0.054), "bubbles": (0.098, 0.057), "maze": (0.029, 0.057),
              "worms": (0.058, 0.065), "spirals": (0.018, 0.051), "spots": (0.030, 0.062)}  # as exponax_gray_scott
GS_N, GS_STRIDE = 8, 16                    # 8 x 8 points = u[..., ::16, ::16] of the stored 128 x 128 data
GS_TIMES = list(range(10, 101, 10))        # snapshots 1..10
GS_VAR_FLOOR = 1e-4                        # near-uniform reference (as eval_gray_scott.VAR_FLOOR)
GS_COMPARE = [  # label, folder under data/eval_coarsening/test/, file prefix (phase 3 k = 8 test predictions)
    ("1a coarse FD, grid-and-time (dt = 10)", "gs_grid-and-time", "1a"),
    ("3 WSP, grid-and-time", "gs_grid-and-time", "3"),
    ("4 WSP + GD, grid-and-time", "gs_grid-and-time", "4"),
    ("5 random init + GD, grid-and-time", "gs_grid-and-time", "5"),
    ("1a coarse FD, grid-only (dt = 1)", "gs_grid-only", "1a"),
    ("3 WSP, grid-only", "gs_grid-only", "3"),
    ("4 WSP + GD, grid-only", "gs_grid-only", "4"),
    ("5 random init + GD, grid-only", "gs_grid-only", "5"),
    ("6 FNO", "a6gs", "6_FNO"),
    ("6 U-Net", "a6gs", "6_UNet"),
]

GS_PROMPT = """You are taking part in a benchmark of how well a language model can predict the solution of a partial \
differential equation by reasoning alone. You must not use any tools, code execution, files, web access or \
external resources: answer from your own reasoning only. (Tools are disabled in this session.)

Equations (Gray-Scott reaction-diffusion, 2D, two species A and B):
    dA/dt = delta_A * (d2A/dx2 + d2A/dy2) - A * B^2 + f * (1 - A)
    dB/dt = delta_B * (d2B/dx2 + d2B/dy2) + A * B^2 - (f + k) * B
Parameters: delta_A = 2e-5, delta_B = 1e-5, f = {f}, k = {k}
Domain: (x, y) in [-1, 1)^2, periodic boundary conditions in x and in y (period 2).
Sample points: 8 x 8, x_i = -1 + 0.25 i and y_j = -1 + 0.25 j for i, j = 0, ..., 7 (spacing 0.25).
The values below, and the values to predict, are point samples of a highly accurate numerical solution of these \
equations computed on a much finer grid. The field between the sample points is not given.

Initial condition at t = 0: one line per species and grid row j (y = y_j), with the 8 values for i = 0..7 \
(x = x_0 .. x_7):
{ic}

Task: predict A and B at the 8 x 8 sample points at the times t = {times}.

Output format (must be followed exactly so it can be parsed): after any reasoning, write a line BEGIN, then for each
time in the order above, 8 lines for A (rows j = 0..7) followed by 8 lines for B (rows j = 0..7):
t=10 A j=0: A(x_0,y_0) A(x_1,y_0) ... A(x_7,y_0)
t=10 A j=1: A(x_0,y_1) ... A(x_7,y_1)
...
t=10 A j=7: ...
t=10 B j=0: B(x_0,y_0) ... B(x_7,y_0)
...
t=10 B j=7: ...
t=20 A j=0: ...
Each line has exactly 8 space-separated numbers with 4 decimals, ordered by i = 0..7; j is the row index.
That is 16 lines per time and 160 lines in total. Then a line END. Nothing after END."""


def gs_load_cases(n_per_regime: int, split: str = "test"):
    """Arrays are (snapshot, species, i, j): axis -2 is x (index i), axis -1 is y (index j), as stored
    (meshgrid indexing "ij", x_i = -1 + 2 i / 128 at 128 x 128)."""
    cases = []
    for regime, (f, k) in GS_REGIMES.items():
        with np.load(ROOT / "data" / "gray_scott" / split / f"{regime}.npz") as z:
            meta = json.loads(str(z["meta"]))
            assert (meta["f"], meta["k"], meta["d_A"], meta["d_B"]) == (f, k, 2e-5, 1e-5), meta
            assert np.allclose(z["t"][:len(GS_TIMES) + 1], [0] + GS_TIMES), z["t"][:12]
            u = z["u"][:n_per_regime, :len(GS_TIMES) + 1, :, ::GS_STRIDE, ::GS_STRIDE].astype(np.float64)
        assert u.shape[-3:] == (2, GS_N, GS_N), u.shape
        for i in range(u.shape[0]):
            cases.append({"id": f"{regime}_{split}{i:02d}", "regime": regime, "f": f, "k": k, "u": u[i],
                          "ic_type": "gaussians" if i % 2 == 0 else "fourier", "seed": meta["seed"], "index": i})
    return cases


def gs_make_prompt(c) -> str:
    u0 = c["u"][0]
    ic = "\n".join(f"t=0 {sp} j={j}: " + " ".join(f"{v:.4f}" for v in u0[ci, :, j])
                   for ci, sp in enumerate("AB") for j in range(GS_N))
    return GS_PROMPT.format(f=c["f"], k=c["k"], ic=ic, times=", ".join(str(t) for t in GS_TIMES))


GS_LINE = re.compile(r"^\s*t\s*=\s*([0-9.]+)\s*,?\s*([AB])\s*,?\s*j\s*=\s*(\d+)\s*:\s*(.*)$")


def gs_parse(text: str):
    """Returns (prediction (10, 2, 8, 8) or None, error message or None, list of problem lines)."""
    m = re.search(r"^BEGIN\s*$(.*?)^END\s*$", text, re.S | re.M)
    if not m:
        return None, "no BEGIN/END block", []
    rows, bad = {}, {}
    for line in m.group(1).strip().splitlines():
        mm = GS_LINE.match(line)
        if not mm:
            continue
        key = (int(round(float(mm.group(1)))), mm.group(2), int(mm.group(3)))
        try:
            vals = [float(v) for v in mm.group(4).split()]
            if not all(np.isfinite(vals)):
                raise ValueError
        except ValueError:
            bad[key] = "has an entry that is not a finite number"
            rows.pop(key, None)
            continue
        rows[key] = vals
        bad.pop(key, None)
    problems = []
    for t in GS_TIMES:
        for sp in "AB":
            for j in range(GS_N):
                v = rows.get((t, sp, j))
                if (t, sp, j) in bad:
                    problems.append(f"line 't={t} {sp} j={j}' {bad[(t, sp, j)]}")
                elif v is None:
                    problems.append(f"line 't={t} {sp} j={j}' is missing")
                elif len(v) != GS_N:
                    problems.append(f"line 't={t} {sp} j={j}' has {len(v)} values instead of {GS_N}")
    if problems:
        return None, f"{len(problems)} bad lines", problems
    pred = np.zeros((len(GS_TIMES), 2, GS_N, GS_N))
    for ti, t in enumerate(GS_TIMES):
        for ci, sp in enumerate("AB"):
            for j in range(GS_N):
                pred[ti, ci, :, j] = rows[(t, sp, j)]
    return pred, None, []


def _vrmse_channels(pred, ref):
    """(n_t, 2, 8, 8) -> (n_t, 2) per-channel VRMSE (The Well, eps as metrics.VRMSE_EPS)."""
    return np.sqrt(np.mean((pred - ref) ** 2, axis=(-2, -1)) / (np.var(ref, axis=(-2, -1)) + metrics.VRMSE_EPS))


def _gs_metrics(pred, ref) -> dict:
    v = metrics.vrmse_per_time(pred[None], ref[None])[0]
    n = metrics.nrmse_per_time(pred[None], ref[None])[0]
    return {"v": v, "n": n, "vc": _vrmse_channels(pred, ref)}


def _gs_score(c, pred, d) -> dict:
    ref = c["u"][1:len(GS_TIMES) + 1]
    m = _gs_metrics(pred, ref)
    pp = _gs_metrics(np.repeat(c["u"][:1], len(GS_TIMES), 0), ref)
    near = np.var(ref, axis=(-2, -1)).min(-1) < GS_VAR_FLOOR          # (10,) near-uniform reference snapshots
    np.save(d / "prediction.npy", pred)
    oor = lambda a: float(((a < -0.01) | (a > 1.01)).mean())          # noqa: E731
    return dict(
        vrmse_per_snapshot=m["v"].tolist(), nrmse_per_snapshot=m["n"].tolist(),
        vrmse=float(m["v"].mean()), nrmse=float(m["n"].mean()),
        vrmse_A=float(m["vc"][:, 0].mean()), vrmse_B=float(m["vc"][:, 1].mean()),
        persistence_vrmse_per_snapshot=pp["v"].tolist(), persistence_nrmse_per_snapshot=pp["n"].tolist(),
        persistence_vrmse=float(pp["v"].mean()), persistence_nrmse=float(pp["n"].mean()),
        n_near_uniform_snapshots=int(near.sum()),
        vrmse_excl_near_uniform=float(m["v"][~near].mean()) if (~near).any() else None,
        pred_range_A=[float(pred[:, 0].min()), float(pred[:, 0].max())],
        pred_range_B=[float(pred[:, 1].min()), float(pred[:, 1].max())],
        ref_range_A=[float(ref[:, 0].min()), float(ref[:, 0].max())],
        ref_range_B=[float(ref[:, 1].min()), float(ref[:, 1].max())],
        out_of_range=bool(oor(pred) > 0), frac_out_of_unit_range_pred=oor(pred), frac_out_of_unit_range_ref=oor(ref),
        ic_out_of_unit_range=bool(oor(c["u"][0]) > 0))


GS = {"make_prompt": gs_make_prompt, "parse": gs_parse, "chunk": GS_N, "score": _gs_score,
      "meta": lambda c: {"regime": c["regime"], "f": c["f"], "k": c["k"], "ic_type": c["ic_type"],
                         "seed": c["seed"], "index": c["index"]}}


def _num(x):
    """JSON-safe float: non-finite values as strings ("inf", "nan")."""
    x = float(x)
    return x if np.isfinite(x) else str(x)


def gs_compare(regime: str, cases: list, split: str = "test") -> dict:
    """Phase 3 k = 8 test predictions (rollout from t = 0) on exactly these cases and snapshots 1..10."""
    ref = np.stack([c["u"][1:len(GS_TIMES) + 1] for c in cases])
    idx = [c["index"] for c in cases]
    out = {}
    for label, folder, prefix in GS_COMPARE:
        p = ROOT / "data" / "eval_coarsening" / split / folder / "k8" / f"{prefix}_{regime}.npz"
        if not p.exists():
            out[label] = {"missing": str(p.relative_to(ROOT))}
            continue
        with np.load(p) as z:
            roll = z["roll"][idx, :len(GS_TIMES)].astype(np.float64)
        with np.errstate(all="ignore"):
            v = metrics.vrmse_per_time(roll, ref)
            n = metrics.nrmse_per_time(roll, ref)
        out[label] = {"vrmse_per_case": [_num(x) for x in v.mean(1)], "nrmse_per_case": [_num(x) for x in n.mean(1)],
                      "file": str(p.relative_to(ROOT)), "finite": bool(np.isfinite(roll).all())}
    return out


def _mean(xs):
    xs = [float(x) for x in xs]
    return _num(np.mean(xs)) if xs else None


def gs_records(outs: list, cases: list, args, run: str):
    detail = ROOT / "results" / "phase4" / "llm_gray_scott.jsonl"
    detail.parent.mkdir(parents=True, exist_ok=True)
    date = time.strftime("%Y-%m-%d")
    by_id = {c["id"]: c for c in cases}
    planned = args.n_per_pair
    for regime, (f, k) in GS_REGIMES.items():
        grp = [o for o in outs if o["regime"] == regime]
        if not grp:                      # regime not run (scope reduced); no record
            print(f"{regime}: no completed cases, no record")
            continue
        ok = [o for o in grp if not o["invalid"] and "vrmse" in o]
        okset = {o["id"] for o in ok}
        cmp = gs_compare(regime, [by_id[o["id"]] for o in grp])
        cmp_summary = {}
        for label, r in cmp.items():
            if "missing" in r:
                cmp_summary[label] = r
                continue
            sel = [i for i, o in enumerate(grp) if o["id"] in okset]
            cmp_summary[label] = {
                "vrmse_all_cases": _mean(r["vrmse_per_case"]), "nrmse_all_cases": _mean(r["nrmse_per_case"]),
                "vrmse_llm_valid_cases": _mean([r["vrmse_per_case"][i] for i in sel]),
                "nrmse_llm_valid_cases": _mean([r["nrmse_per_case"][i] for i in sel]), "finite": r["finite"]}
        with detail.open("a") as fh:
            for o in grp:
                i = grp.index(o)
                fh.write(json.dumps({**o, "comparison_phase3_k8": {lab: {"vrmse": r.get("vrmse_per_case", [None] * 5)[i],
                                                                         "nrmse": r.get("nrmse_per_case", [None] * 5)[i]}
                                                                   for lab, r in cmp.items()},
                                     "run": run, "date": date}) + "\n")
        vps = np.mean([o["vrmse_per_snapshot"] for o in ok], axis=0) if ok else None
        nps = np.mean([o["nrmse_per_snapshot"] for o in ok], axis=0) if ok else None
        per_case = {o["id"]: {"valid": o["id"] in okset, "ic_type": o.get("ic_type"),
                              "vrmse": o.get("vrmse"), "nrmse": o.get("nrmse"),
                              "persistence_vrmse": o.get("persistence_vrmse"),
                              "persistence_nrmse": o.get("persistence_nrmse"),
                              "out_of_range": o.get("out_of_range"),
                              "n_near_uniform_snapshots": o.get("n_near_uniform_snapshots"),
                              "output_tokens": (o.get("usage") or {}).get("output_tokens"),
                              "wall_s": round(o["wall_s"], 1), "attempts": o.get("n_attempts"),
                              "repair_turns": o.get("repair_turns"),
                              "excluded_because": None if o["id"] in okset else (o["invalid"] or o.get("parse_error"))}
                    for o in grp}
        records.append({
            "approach": 2, "label": f"LLM without tools (Claude Code -p, tools disabled), protocol {PROTOCOL}, 8 x 8",
            "test_case": "gray_scott_2d", "regime": regime,
            "params": {"f": f, "k": k, "delta_A": 2e-5, "delta_B": 1e-5, "regime": regime},
            "phase": 4, "grid": GS_N, "dt": None, "coarsening": 8,
            "grid_note": "8 x 8 point samples u[..., ::16, ::16] of the stored 128 x 128 reference (phase 3 k = 8 grid)",
            "snapshot_times": GS_TIMES,
            "nrmse_step": None, "nrmse_rollout": _mean([o["nrmse"] for o in ok]),
            "vrmse": _mean([o["vrmse"] for o in ok]), "vrmse_rollout": _mean([o["vrmse"] for o in ok]),
            "vrmse_median_over_cases": _num(np.median([o["vrmse"] for o in ok])) if ok else None,
            "metric_note": "per case: mean over snapshots t = 10..100 (rollout from t = 0, no teacher forcing); "
                           "then mean over valid cases. VRMSE = The Well's (channel mean, src/eval/metrics.py)",
            "vrmse_per_snapshot_mean": vps.tolist() if ok else None,
            "nrmse_per_snapshot_mean": nps.tolist() if ok else None,
            "persistence_vrmse": _mean([o["persistence_vrmse"] for o in ok]),
            "persistence_nrmse": _mean([o["persistence_nrmse"] for o in ok]),
            "stable_horizon": metrics.stable_horizon(nps) if ok else None,
            "vrmse_horizon": metrics.stable_horizon(vps, 1.0) if ok else None,
            "horizon_note": "snapshots (of 10) until the mean nRMSE exceeds 0.1 / the mean VRMSE exceeds 1",
            "n_cases": len(grp), "n_valid": len(ok), "n_cases_planned": planned,
            "scope_note": None if len(grp) == planned else
            f"{len(grp)} of {planned} planned test cases: the run stopped at the account's usage limit and the scope was "
            "reduced by the user (2026-12-05) to the cases completed by then",
            "excluded": {o["id"]: (o["invalid"] or o.get("parse_error")) for o in grp if o["id"] not in okset},
            "out_of_range": {o["id"]: o.get("out_of_range") for o in grp},
            "per_case": per_case,
            "comparison_phase3_k8": cmp_summary,
            "comparison_note": "phase 3 k = 8 test predictions (data/eval_coarsening/test/), rollout from t = 0, "
                               "same 5 trajectories and snapshots 1..10; nothing re-run",
            "params_total": None, "params_nonzero": None, "flops_per_time_unit": None, "peak_memory_mb": None,
            "wallclock_s_per_time_unit": float(np.mean([o["wall_s"] for o in grp])) / GS_TIMES[-1],
            "wallclock_s_per_case": float(np.mean([o["wall_s"] for o in grp])),
            "build_cost": {"output_tokens_total": sum((o.get("usage") or {}).get("output_tokens", 0) for o in grp),
                           "usage_total": usage_totals([(o["usage"], MODEL) for o in grp if o.get("usage")]),
                           "note": "prediction cost of approach 2: summed usage of all claude -p calls of the 5 cases "
                                   "(repairs and retries included); per-case usage in the detail file"},
            "training_cost": None,
            "llm_settings": {"model": MODEL, "effort": args.effort or "CLI default", "max_tokens": "CLI default",
                             "claude_code_version": grp[0].get("claude_code_version"), "plan": "subscription",
                             "api_key_source": grp[0].get("api_key_source"),
                             "tools": "disabled (--tools '' --strict-mcp-config --setting-sources '' + disallowedTools)",
                             "thinking_display": "summarized (saved as reasoning.md)", "protocol": PROTOCOL,
                             "answer_format": "8 values per labelled line ('t=10 A j=0: ...'), 16 lines per time",
                             "repair_turns_max": 1, "fresh_retries_max": 1, "workers": args.workers,
                             "date": date, "reproducibility": "Claude Code sessions, not raw API: less reproducible"},
            "provenance": {"seed": f"test split seed {grp[0].get('seed')}, first {len(grp)} trajectories",
                           "config": "src/eval/llm_baseline.py --case gray_scott",
                           "transcripts": f"llm_runs/{run}/", "detail": "results/phase4/llm_gray_scott.jsonl",
                           "brief": "briefs/phase4_llm_gray_scott.md"},
        })


def _completed(case_id: str) -> bool:
    """True if the case got a model response (parsed or not); False if missing or no tokens came back
    (e.g. the session hit a usage limit)."""
    p = OUT / case_id / "summary.json"
    if not p.exists():
        return False
    s = json.loads(p.read_text())
    return s.get("exit") == 0 and ((s.get("usage") or {}).get("output_tokens") or 0) > 0


def fk_records(outs: list, args, run: str):
    date = time.strftime("%Y-%m-%d")
    for nu, rho in PAIRS:
        grp = [o for o in outs if o["nu"] == nu and o["rho"] == rho]
        ok = [o for o in grp if not o["invalid"] and "nrmse" in o]
        tok_out = sum((o.get("usage") or {}).get("output_tokens", 0) for o in grp)
        records.append({
            "approach": 2, "label": f"LLM without tools (Claude Code -p, tools disabled), protocol {PROTOCOL}",
            "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho},
            "grid": NX, "dt": None, "snapshot_times": [round(0.005 * k, 3) for k in SNAP_IDX], "coarsening": None,
            "nrmse_step": None, "nrmse_rollout": float(np.mean([o["nrmse"] for o in ok])) if ok else None,
            "nrmse_per_snapshot_mean": np.mean([o["nrmse_per_snapshot"] for o in ok], axis=0).tolist() if ok else None,
            "persistence_nrmse": float(np.mean([o["persistence_nrmse"] for o in ok])) if ok else None,
            "n_cases": len(grp), "n_valid": len(ok),
            "excluded": {o["id"]: (o["invalid"] or o.get("parse_error")) for o in grp if o not in ok},
            "repair_turns": {o["id"]: o.get("repair_turns", 0) for o in grp},
            "attempts": {o["id"]: o.get("n_attempts", 1) for o in grp},
            "stable_horizon": None, "params_total": None, "params_nonzero": None,
            "flops_per_time_unit": None, "peak_memory_mb": None,
            "wallclock_s_per_time_unit": float(np.mean([o["wall_s"] for o in grp])),
            "build_cost": {"output_tokens_total": tok_out, "usage_per_case": {o["id"]: o.get("usage") for o in grp},
                           "usage_total": usage_totals([(o["usage"], MODEL) for o in grp if o.get("usage")])},
            "training_cost": None,
            "llm_settings": {"model": MODEL, "effort": args.effort or "CLI default", "max_tokens": "CLI default",
                             "claude_code_version": grp[0].get("claude_code_version"), "plan": "subscription",
                             "api_key_source": grp[0].get("api_key_source"),
                             "tools": "disabled (--tools '' --strict-mcp-config --setting-sources '' + disallowedTools)",
                             "thinking_display": "summarized (saved as reasoning.md)", "protocol": PROTOCOL,
                             "answer_format": f"{CHUNK} values per labelled line", "repair_turns_max": 1,
                             "fresh_retries_max": 1,
                             "date": date, "reproducibility": "Claude Code sessions, not raw API: less reproducible"},
            "provenance": {"seed": "test split seed 2, first cases", "config": "src/eval/llm_baseline.py",
                           "transcripts": f"llm_runs/{run}/"},
        })


def _gs_already_recorded() -> list:
    if not records.RUNS.exists():
        return []
    out = []
    for line in records.RUNS.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("approach") == 2 and r.get("test_case") == "gray_scott_2d" and r.get("phase") == 4:
            out.append(r.get("regime"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["fisher_kpp", "gray_scott"], default="fisher_kpp")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--n-per-pair", type=int, default=5, help="test ICs per (nu, rho) pair or Gray-Scott regime")
    ap.add_argument("--effort", default=None, help="Claude Code --effort level; default: CLI default")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--record-completed", action="store_true",
                    help="Gray-Scott: no new calls; write records for the cases that completed (reduced scope)")
    ap.add_argument("--run", default=None, help="output folder under llm_runs/ (default fisher_kpp_v2; "
                                                "Gray-Scott: gray_scott_v2, pilot gray_scott_v2_pilot)")
    args = ap.parse_args()
    global OUT, SPEC, CALL_TIMEOUT_S
    gs = args.case == "gray_scott"
    if gs:
        SPEC, CALL_TIMEOUT_S = GS, 7200
        run = args.run or ("gray_scott_v2_pilot" if args.pilot else "gray_scott_v2")
        loader = gs_load_cases
    else:
        run = args.run or "fisher_kpp_v2"
        loader = load_cases
    OUT = ROOT / "llm_runs" / run
    if run == "fisher_kpp":
        raise SystemExit("llm_runs/fisher_kpp holds the protocol-v1 runs; choose another --run name")
    if gs and not args.pilot and _gs_already_recorded():
        raise SystemExit(f"Gray-Scott approach-2 phase-4 records already exist: {_gs_already_recorded()}")
    if gs and args.record_completed:
        done = [c for c in loader(args.n_per_pair) if _completed(c["id"])]
        outs = [json.loads((OUT / c["id"] / "summary.json").read_text()) for c in done]
        print(f"recording {len(done)} completed cases:", [c["id"] for c in done])
        gs_records(outs, done, args, run)
        return
    CWD.mkdir(parents=True, exist_ok=True)
    assert not any(CWD.iterdir()), f"{CWD} must be empty"
    cases = loader(1, "val") if args.pilot else loader(args.n_per_pair)  # pilots use validation ICs
    if args.pilot:
        cases = cases[:1]
    else:  # skip cases that already ran (an answer came back); rerun ones that never got a response
        cases = [c for c in cases if not _completed(c["id"])]
    print(f"running {len(cases)} cases", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda c: run_case(c, args.effort), cases))
    if args.pilot:
        return
    all_cases = loader(args.n_per_pair)
    outs = [json.loads((OUT / c["id"] / "summary.json").read_text()) for c in all_cases]
    never_ran = [o["id"] for o in outs if not _completed(o["id"])]
    if never_ran:
        print("not recording: cases without a response:", never_ran)
        return
    for o in outs:
        print(json.dumps({k: o.get(k) for k in ["id", "vrmse" if gs else "nrmse", "nrmse" if gs else "persistence_nrmse",
                                                "invalid", "parse_error", "wall_s"]}))
    if gs:
        gs_records(outs, all_cases, args, run)
    else:
        fk_records(outs, args, run)


if __name__ == "__main__":
    main()
