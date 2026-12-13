"""Phase 5 evaluation round 3 (briefs/phase5_eval3.md): the 39 phase 5 E records (solver + learned correction).

Reuses src.eval.eval_phase5 (metrics, records, fill) and src.eval.eval_phase5_r2 (model loading for setups 2/3);
the E models are src.train.phase5_ude.make_model + saved weights.

  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r3 val-dry   # val split, check vs recorded val (no records)
  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r3 test      # ONE-TIME: test split, fills the 39 records
  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r3 timing    # inference wall-clock (context only)
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time

import numpy as np
import torch

from src.eval import eval_fisher_kpp as efk
from src.eval import eval_phase5 as ep
from src.eval import eval_phase5_r2 as r2
from src.eval.records import git_state, hardware

OUT = ep.OUT
MARKER = OUT / "TEST_EVALUATED_R3.json"
TEST_OUT = OUT / "test_results_r3.json"
VAL_OUT = OUT / "val_dry_r3.json"
TIMING_OUT = OUT / "timing_r3.json"
LLM = {**ep.LLM_SETTINGS, "session": "phase 5 evaluation round 3 (briefs/phase5_eval3.md), Claude Code agent; the LLM "
       "wrote and ran the evaluation code only, no LLM call at inference time", "date": "2026-12-09"}
ep.LLM_SETTINGS = LLM
ep.EVAL_INFO = {**ep.EVAL_INFO, "code": "src/eval/eval_phase5_r3.py (reuses src/eval/eval_phase5.py)",
                "marker": "results/phase5/TEST_EVALUATED_R3.json", "date": "2026-12-09",
                "note": "round 3 (phase 5 E records only); earlier models were not re-evaluated"}
E_RID = re.compile(r"^(S\d|FK10)_(ude-unknown|ude-full|sitl|euler\+mlp|euler\+cnn)-(N\d+|lr[0-9e.-]+)$")
_r2_torch_net = r2.torch_net


def e_net(system: str, model: str, rid: str):
    from src.train.phase5_ude import make_model
    w = ep.ROOT / "data" / "models" / "phase5_ude" / rid / "weights.pt"
    net = make_model(model, system)
    net.load_state_dict(torch.load(w, weights_only=True, map_location="cpu"))
    return net.float().eval(), str(w.relative_to(ep.ROOT))


def torch_net(rec: dict):
    m = E_RID.match(rec.get("run_id") or "")
    if m:
        return e_net(m.group(1), m.group(2), rec["run_id"])
    return _r2_torch_net(rec)


ep.torch_net = torch_net


def check_targets() -> list[dict]:
    tg = ep.targets()
    bad = [t["rec"].get("run_id") for t in tg if not str(t["rec"].get("experiment", "")).startswith("E-")]
    if bad or len(tg) != 39:
        raise SystemExit(f"expected exactly the 39 E records untested, got {len(tg)} (non-E: {bad})")
    return tg


def cmd_val_dry():
    check_targets()
    res = ep.evaluate("val")
    recs = {ep.model_id(t["rec"]): t["rec"] for t in ep.targets()}
    ratio = {mid: sc["nrmse_rollout"] / recs[mid]["val_nrmse_rollout"] for mid, sc in res["models"].items()}
    VAL_OUT.write_text(json.dumps({"cpu_over_recorded_val": ratio,
                                   "models": {k: ep.compact(v) for k, v in res["models"].items()}}))
    print(json.dumps({"n": len(ratio), "ratio_min": min(ratio.values()), "ratio_max": max(ratio.values())}))


def cmd_test():
    if MARKER.exists():
        raise SystemExit(f"test split already evaluated ({MARKER}); refusing to run again")
    check_targets()
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started"}))
    res = ep.evaluate("test")
    TEST_OUT.write_text(json.dumps({**res, "models": {k: ep.compact(v) for k, v in res["models"].items()},
                                    "context": {k: ep.compact(v) for k, v in res["context"].items()}}))
    tg = ep.targets()
    lines = ep.RUNS.read_text().splitlines()
    for t in tg:
        r = t["rec"]
        lines[t["line"]] = json.dumps(ep.fill(r, res["models"][ep.model_id(r)], res["data"][str(ep.data_key(r))]))
    ep.RUNS.write_text("\n".join(lines) + "\n")
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                  "records_filled": len(tg), "models": [ep.model_id(t["rec"]) for t in tg],
                                  "data": res["data"]}, indent=1))


# ---------------------------------------------------------------- timing (context only)
REPEATS, N_TRAJ = 5, 100
TIMED = {"setup 2": "S1_s2_N100", "setup 3": "S1_s3_N100", "E-A ude-unknown": "S1_ude-unknown-lr1e-2",
         "E-C sitl": "S1_sitl-lr1e-2"}


def _time(fn) -> list[float]:
    fn()                                   # warm-up
    out = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def time_net(net, dev: str, u0: np.ndarray) -> list[float]:
    net = net.to(dev, torch.float32)
    x = torch.as_tensor(u0[:, None, :], dtype=torch.float32, device=dev)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)

    def roll():
        with torch.no_grad():
            v = x
            for _ in range(efk.N_STEPS):
                v = net(v)
            sync()
    return _time(roll)


def cmd_timing():
    """One 200-step rollout (t = 0 to 1) of 100 trajectories, float32, median of 5 after one warm-up.
    Initial states: the S1 validation split (t = 0); timing does not depend on the values."""
    u, _, path = ep.load(("PP", "S1"), "val")
    u0 = u[:N_TRAJ, 0]
    recs = {json.loads(x).get("run_id"): json.loads(x) for x in ep.RUNS.read_text().splitlines()}
    res = {"protocol": "one 200-step rollout of 100 trajectories (256 points), float32 for networks, float64 NumPy; "
                       f"median of {REPEATS} repeats after one warm-up; MPS synchronised at the end of the rollout",
           "initial_states": path + " (t = 0, first 100)", "hardware": hardware() + f", torch {torch.__version__}, "
           f"torch CPU threads {torch.get_num_threads()} (scripts/run_limited.sh)", "commit": git_state()["commit"],
           "models": {}}
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for lab, rid in TIMED.items():
        net, w = torch_net(recs[rid])
        res["models"][lab] = {"run_id": rid, "params_total": recs[rid]["params_total"],
                              "flops_per_time_unit": recs[rid]["flops_per_time_unit"]}
        for d in devs:
            ts = time_net(net, d, u0)
            res["models"][lab][d] = {"median_s": statistics.median(ts), "all_s": ts}
        print(json.dumps({lab: {d: res["models"][lab][d]["median_s"] for d in devs}}), flush=True)
    from src.reference.coarse_scheme import reaction_step
    from src.reference.reactions import SYSTEMS
    s1 = SYSTEMS["S1"]

    def np_roll():
        v = u0.copy()
        for _ in range(efk.N_STEPS):
            v = reaction_step(v, s1.params["nu"], s1.R_full, efk.DX, efk.DT)
    ts = _time(np_roll)
    res["models"]["NumPy coarse scheme (exact reaction)"] = {"cpu": {"median_s": statistics.median(ts), "all_s": ts},
                                                            "note": "src.reference.coarse_scheme.reaction_step, float64"}
    print(json.dumps({"numpy": statistics.median(ts)}), flush=True)
    TIMING_OUT.write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val-dry", "test", "timing"])
    {"val-dry": cmd_val_dry, "test": cmd_test, "timing": cmd_timing}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
