"""Append run records to results/runs.jsonl (fields: see docs/PLAN.md, Measurement protocol)."""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs.jsonl"

REQUIRED = [
    "approach", "test_case", "params", "grid", "dt", "coarsening",
    "nrmse_step", "nrmse_rollout", "stable_horizon",
    "params_total", "params_nonzero", "flops_per_time_unit",
    "peak_memory_mb", "wallclock_s_per_time_unit",
    "build_cost", "training_cost", "llm_settings", "provenance",
]


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def hardware() -> str:
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = platform.processor()
    return f"{cpu}, {platform.system()} {platform.release()}"


def append(record: dict) -> None:
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        raise ValueError(f"run record missing fields: {missing} (use null with a note if not applicable)")
    record.setdefault("date", _dt.datetime.now().isoformat(timespec="seconds"))
    record["provenance"] = {**git_state(), **record.get("provenance", {})}
    RUNS.parent.mkdir(exist_ok=True)
    with RUNS.open("a") as f:
        f.write(json.dumps(record) + "\n")
