"""Evaluation session for Fisher-KPP 1D (briefs/eval_fisher_kpp.md): approaches 1a, 1b, 3, 4, 5 on the test split.

Commands (run from the repo root):
  uv run python -m src.eval.eval_fisher_kpp val-dry   # same pipeline on the val split, no records (code check)
  uv run python -m src.eval.eval_fisher_kpp time      # CPU / MPS timing on random states (no test data)
  uv run python -m src.eval.eval_fisher_kpp test      # ONE-TIME test evaluation, appends records; refuses to rerun
  uv run python -m src.eval.eval_fisher_kpp summary   # results/fisher_kpp_summary.md from results/runs.jsonl

Metrics (src/eval/metrics.py), all against the fine Exponax reference stored on the 256-point grid at dt = 0.005:
  nrmse_step        teacher-forced one-step nRMSE from the true state at every level t = 0 .. 0.995 (mean over
                    trajectories and the 200 levels)
  nrmse_step_t0     the same for the first step only (t = 0 -> dt); approach 6 records call this nrmse_step
  nrmse_rollout     200-step rollout from t = 0, mean over trajectories and the 200 predicted steps
  nrmse_rollout_t*  sample-mean nRMSE of the rollout at t = 0.25, 0.5, 1.0
  stable_horizon    steps until the sample-mean rollout nRMSE first exceeds 0.1
  max_excursion     max(0, -min, max - 1) of predicted values, rollout and one-step

Phase 3 coarsening option (briefs/phase3_eval_coarsening.md, driver src/eval/eval_coarsening.py): set_coarsening(k)
switches the module to grid 256 / k, dx = k / 256, dt = 0.005 k (src.build.coarsening_wsp.fk_setup) and load_split to
u[:, ::k, ::k]; the rollout then has 200 / k steps and the t = 0.25 / 0.5 / 1.0 slots use the nearest coarse level
(k = 8: t = 0.24, 0.48, 1.0). Without a call (k = 1) every function behaves exactly as before.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

from src.build.fisher_kpp_wsp import (DT, DX, N_STEPS, NX, PAIRS, build_model, choose_intervals, count_params,
                                      flops_per_point, make_net, memory_mb)
from src.eval import metrics
from src.reference.coarse_scheme import fisher_kpp_step

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "fisher_kpp"
OUT = ROOT / "results" / "eval_fisher_kpp"
MARKER = OUT / "TEST_EVALUATED.json"
TIMING = OUT / "timing.json"
RUNS = ROOT / "results" / "runs.jsonl"
SUMMARY = ROOT / "results" / "fisher_kpp_summary.md"
MODELS = {("4", "v1-onestep"): ROOT / "data/models/approach4", ("5", "v1-onestep"): ROOT / "data/models/approach5",
          ("4", "v2-rollout"): ROOT / "data/models/approach4_v2", ("5", "v2-rollout"): ROOT / "data/models/approach5_v2"}
FINE_NX, FINE_SUBSTEPS = 1024, 10            # Exponax ETDRK4, internal dt = 5e-4
TIMING_IC_SEED = 3000                        # own seed for timing inputs (dataset seeds are 0, 1, 2)
BATCHES = (1, 100)
REPS = 5
STEPS_PER_UNIT = round(1.0 / DT)
_TEST_UNLOCKED = [False]
K_COARSE = 1                                 # phase 3 coarsening factor (set_coarsening); 1 = phase 1 setup
_K1 = {"NX": NX, "DX": DX, "DT": DT, "N_STEPS": N_STEPS, "STEPS_PER_UNIT": STEPS_PER_UNIT}
LLM_SETTINGS = {"session": "evaluation session (briefs/eval_fisher_kpp.md), Claude Code agent; the LLM wrote and ran the "
                           "evaluation code only, no LLM call at inference time",
                "model_id": "claude-opus-5-5", "effort_or_thinking": "Claude Code default for this background job (not set)",
                "max_tokens": "Claude Code default (not exposed)", "claude_code_version": "2.1.326",
                "plan": "subscription (ANTHROPIC_API_KEY not set)", "tools": "enabled (shell, file read/write)",
                "date": "2026-11-26"}


def set_coarsening(k: int) -> dict:
    """Phase 3: grid 256 / k, dx = k / 256, dt = 0.005 k, 200 / k steps; data u[:, ::k, ::k]. k = 1 restores phase 1."""
    global NX, DX, DT, N_STEPS, STEPS_PER_UNIT, K_COARSE
    if k == 1:
        vals = dict(_K1)
    else:
        from src.build.coarsening_wsp import fk_setup
        s = fk_setup(k)
        vals = {"NX": s["grid"], "DX": s["dx"], "DT": s["dt"], "N_STEPS": s["n_steps"],
                "STEPS_PER_UNIT": round(1.0 / s["dt"])}
    NX, DX, DT, N_STEPS, STEPS_PER_UNIT = (vals[x] for x in ("NX", "DX", "DT", "N_STEPS", "STEPS_PER_UNIT"))
    K_COARSE = k
    return {**vals, "k": k}


def level_index(t: float) -> int:
    """Index into the per-step arrays (predicted steps 1 .. N_STEPS) of the step nearest to time t."""
    return max(1, round(t / DT)) - 1


def tag(nu, rho):
    return f"nu{float(nu)}_rho{float(rho)}"


def load_split(split: str, nu: float, rho: float):
    if split == "test" and not _TEST_UNLOCKED[0]:
        raise RuntimeError("test split is locked outside the one-time test command")
    if split not in ("val", "test"):
        raise RuntimeError(split)
    with np.load(DATA / split / f"{tag(nu, rho)}.npz") as z:
        u = z["u"].astype(np.float64)       # stored float32
        meta = json.loads(str(z["meta"]))
    if K_COARSE != 1:
        u = np.ascontiguousarray(u[:, ::K_COARSE, ::K_COARSE])
    assert abs(meta["nu"] - nu) < 1e-12 and abs(meta["rho"] - rho) < 1e-12, meta
    assert u.shape[1:] == (N_STEPS + 1, NX), u.shape
    return u, meta


def load_net(ap: str, variant: str, nu: float, rho: float):
    net = build_model(choose_intervals(rho, DT)).to(torch.float32)
    path = MODELS[(ap, variant)] / f"{tag(nu, rho)}.pt"
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval(), path


# ---------------------------------------------------------------- metrics
def excursion(x: np.ndarray) -> float:
    if not np.isfinite(x).any():
        return float("inf")
    return float(max(0.0, -np.nanmin(x), np.nanmax(x) - 1.0))


def score(step: np.ndarray, roll: np.ndarray, u: np.ndarray) -> dict:
    """step, roll: (n, 200, nx) predictions of u[:, 1:] (phase 3: (n, 200 / k, 256 / k))."""
    tgt = u[:, 1:]
    sp = metrics.nrmse_per_time(step, tgt)
    rp = metrics.nrmse_per_time(roll, tgt)
    mt = rp.mean(0)
    r = float(rp.mean())
    finite = bool(np.isfinite(roll).all())
    return {"nrmse_step": float(sp.mean()), "nrmse_step_t0": float(sp[:, 0].mean()),
            "nrmse_step_max_level": float(sp.mean(0).max()),
            "nrmse_rollout": r if math.isfinite(r) else float("inf"),
            "nrmse_rollout_t0.25": float(mt[level_index(0.25)]), "nrmse_rollout_t0.5": float(mt[level_index(0.5)]),
            "nrmse_rollout_t1.0": float(mt[level_index(1.0)]),
            "stable_horizon": metrics.stable_horizon(np.nan_to_num(mt, nan=np.inf)),
            "rollout_finite": finite,
            "rollout_range": [float(np.nanmin(roll)), float(np.nanmax(roll))] if np.isfinite(roll).any() else None,
            "max_excursion_outside_01": {"rollout": excursion(roll), "one_step": excursion(step)},
            "rollout_nrmse_per_step_mean": [float(v) for v in mt]}


def eval_net(net, u: np.ndarray, dtype=torch.float32, chunk_states: int = 500) -> dict:
    return score(*predict_net(net, u, dtype, chunk_states), u)


@torch.no_grad()
def predict_net(net, u: np.ndarray, dtype=torch.float32, chunk_states: int = 500) -> tuple:
    """Teacher-forced one-step predictions from every level and the rollout from t = 0, both (n, N_STEPS, NX)."""
    net = net.to("cpu", dtype)
    n = u.shape[0]
    x = torch.as_tensor(u[:, :-1].reshape(-1, 1, NX), dtype=dtype)
    step = torch.cat([net(x[i:i + chunk_states]) for i in range(0, x.shape[0], chunk_states)])
    step = step.reshape(n, N_STEPS, NX).double().numpy()
    v = torch.as_tensor(u[:, 0][:, None, :], dtype=dtype)
    roll = []
    for _ in range(N_STEPS):
        v = net(v)
        roll.append(v[:, 0])
    roll = torch.stack(roll, 1).double().numpy()
    return step, roll


def eval_coarse(u: np.ndarray, nu: float, rho: float) -> dict:
    return score(*predict_coarse(u, nu, rho), u)


def predict_coarse(u: np.ndarray, nu: float, rho: float) -> tuple:
    step = fisher_kpp_step(u[:, :-1], nu, rho, DX, DT)
    v, roll = u[:, 0], []
    for _ in range(N_STEPS):
        v = fisher_kpp_step(v, nu, rho, DX, DT)
        roll.append(v)
    return step, np.stack(roll, 1)


def evaluate_all(split: str) -> dict:
    res = {}
    for nu, rho in PAIRS:
        u, meta = load_split(split, nu, rho)
        t = tag(nu, rho)
        res[t] = {"n_traj": int(u.shape[0]), "data_meta": {k: meta[k] for k in meta if k in ("seed", "n", "nu", "rho")}}
        res[t]["1a"] = eval_coarse(u, nu, rho)
        n3 = make_net(nu, rho, dtype=torch.float64)
        res[t]["3"] = eval_net(n3, u, torch.float32)
        res[t]["3_float64"] = eval_net(make_net(nu, rho, dtype=torch.float64), u, torch.float64)
        for (ap, var) in MODELS:
            net, _ = load_net(ap, var, nu, rho)
            res[t][f"{ap}_{var}"] = eval_net(net, u, torch.float32)
        print(json.dumps({t: {k: (v["nrmse_step"], v["nrmse_rollout"], v["stable_horizon"])
                              for k, v in res[t].items() if isinstance(v, dict) and "nrmse_step" in v}}), flush=True)
    return res


# ---------------------------------------------------------------- timing / cost (no test data)
def timing_ics(n: int) -> np.ndarray:
    from src.reference.generate_fisher_kpp import initial_conditions
    return np.asarray(initial_conditions(TIMING_IC_SEED, n), dtype=np.float64)   # (n, 1024)


def time_torch(net, dev: str, batch: int, u0_256: np.ndarray) -> float:
    net = net.to(dev, torch.float32)
    u0 = torch.as_tensor(u0_256[:batch, None, :], dtype=torch.float32, device=dev)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    best = float("inf")
    with torch.no_grad():
        for rep in range(REPS + 1):
            u = u0
            sync()
            t0 = time.perf_counter()
            for _ in range(N_STEPS):
                u = net(u)
            sync()
            if rep:
                best = min(best, time.perf_counter() - t0)
    return best / (N_STEPS * DT)


def time_numpy(nu, rho, batch, u0_256) -> float:
    best = float("inf")
    for rep in range(REPS + 1):
        u = u0_256[:batch].copy()
        t0 = time.perf_counter()
        for _ in range(N_STEPS):
            u = fisher_kpp_step(u, nu, rho, DX, DT)
        if rep:
            best = min(best, time.perf_counter() - t0)
    return best / (N_STEPS * DT)


def exponax_cost(nu, rho, u0_1024) -> dict:
    import jax
    import jax.numpy as jnp
    import exponax as ex
    from src.reference.exponax_fisher_kpp import make_stepper
    dt = 1.0 / (N_STEPS * FINE_SUBSTEPS)
    stepper = make_stepper(nu, rho, FINE_NX, dt)
    leaves = [x for x in jax.tree_util.tree_leaves(stepper) if hasattr(x, "shape") and hasattr(x, "dtype")]
    n_stored = sum(int(np.size(x)) for x in leaves)
    n_real = sum(int(np.size(x)) * (2 if jnp.iscomplexobj(x) else 1) for x in leaves)
    n_nonzero = sum(int(np.count_nonzero(np.asarray(x))) for x in leaves)
    roll = jax.jit(jax.vmap(ex.rollout(ex.repeat(stepper, FINE_SUBSTEPS), N_STEPS, include_init=False)))
    wall = {}
    for b in BATCHES:
        x = jnp.asarray(u0_1024[:b, None, :], dtype=jnp.float64)
        roll(x).block_until_ready()
        best = float("inf")
        for _ in range(REPS):
            t0 = time.perf_counter()
            roll(x).block_until_ready()
            best = min(best, time.perf_counter() - t0)
        wall[f"cpu_float64_batch{b}"] = best   # 200 stored steps = 1 time unit
    one = jax.jit(jax.vmap(stepper))
    x1 = jnp.asarray(u0_1024[:1, None, :], dtype=jnp.float64)
    flops = mem = None
    try:
        ca = one.lower(x1).compile().cost_analysis()
        ca = ca[0] if isinstance(ca, (list, tuple)) else ca
        flops = float(ca["flops"]) * N_STEPS * FINE_SUBSTEPS
    except Exception as e:  # noqa: BLE001
        flops = f"unavailable: {e}"
    try:
        ma = roll.lower(x1).compile().memory_analysis()
        mem = (ma.argument_size_in_bytes + ma.output_size_in_bytes + ma.temp_size_in_bytes) / 2**20
    except Exception as e:  # noqa: BLE001
        mem = f"unavailable: {e}"
    return {"params_total_stored_elements": n_stored, "params_total_real_numbers": n_real, "params_nonzero": n_nonzero,
            "flops_per_time_unit": flops, "peak_memory_mb_batch1_rollout": mem, "wallclock_s_per_time_unit": wall,
            "jax_version": jax.__version__}


def cmd_time():
    from src.eval.records import hardware
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    ics = timing_ics(max(BATCHES))
    u256 = ics[:, ::4]
    out = {"hardware": hardware(), "torch": torch.__version__, "reps": f"best of {REPS} after one warm-up",
           "inputs": f"initial_conditions(seed={TIMING_IC_SEED}) (no dataset states)", "pairs": {}}
    for nu, rho in PAIRS:
        t = tag(nu, rho)
        net = make_net(nu, rho, dtype=torch.float64)
        w = {f"{d}_float32_batch{b}": time_torch(net, d, b, u256) for d in devs for b in BATCHES}
        w1a = {f"cpu_numpy_float64_batch{b}": time_numpy(nu, rho, b, u256) for b in BATCHES}
        e = exponax_cost(nu, rho, ics)
        out["pairs"][t] = {"net_arch": w, "1a": w1a, "1b": e}
        print(json.dumps({t: out["pairs"][t]}), flush=True)
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    OUT.mkdir(parents=True, exist_ok=True)
    TIMING.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- records
def source_record(ap: int, nu: float, rho: float, variant: str | None) -> dict:
    """Latest build / training record for this model (cost metadata is copied from it)."""
    best = None
    for line in RUNS.read_text().splitlines():
        r = json.loads(line)
        p = r.get("params", {})
        if (r.get("approach") == ap and r.get("test_case") == "fisher_kpp_1d" and r.get("nrmse_rollout") is None
                and abs(float(p.get("nu", -1)) - nu) < 1e-12 and abs(float(p.get("rho", -1)) - rho) < 1e-12
                and (variant is None or r.get("variant", "v1-onestep") == variant)):
            best = r
    if best is None:
        raise RuntimeError(f"no source record for approach {ap} {variant} {nu} {rho}")
    return best


def wall_fields(w: dict) -> dict:
    out = dict(w)
    for k, v in w.items():
        if k.endswith("batch100"):
            out[k.replace("batch100", "batch100_per_trajectory")] = v / 100
    return out


def make_records(res: dict, timing: dict) -> list:
    common = {"test_case": "fisher_kpp_1d", "grid": NX, "dt": DT, "coarsening": 1,
              "stable_horizon_threshold": metrics.STABLE_HORIZON_THRESHOLD,
              "metric_definition": "nrmse_step: teacher-forced one-step nRMSE from the true state at all 200 levels; "
                                   "nrmse_step_t0: first step only (approach 6's nrmse_step); nrmse_rollout: 200-step "
                                   "rollout from t = 0, mean over 100 trajectories and 200 steps; reference: Exponax "
                                   "ETDRK4 at 1024 points, dt 5e-4, stored every 4th point at dt 0.005",
              "wallclock_hardware": f"{timing['hardware']}, torch {timing['torch']}; {timing['reps']}; seconds per time "
                                    "unit (200 steps) for the whole batch; *_per_trajectory = batch time / 100",
              "evaluation": {"split": "test", "seed": 2, "n_traj": 100, "test_evaluations": 1,
                             "code": "src/eval/eval_fisher_kpp.py", "marker": "results/eval_fisher_kpp/TEST_EVALUATED.json"}}
    llm = {**LLM_SETTINGS}
    recs = []
    keep = lambda m: {k: v for k, v in m.items() if k != "rollout_nrmse_per_step_mean"}
    for nu, rho in PAIRS:
        t = tag(nu, rho)
        R, T = res[t], timing["pairs"][t]
        prm = {"nu": nu, "rho": rho}
        # 1a coarse scheme
        recs.append({"approach": 1, "variant": "1a-coarse-numpy", "label": "coarse explicit Euler FD scheme "
                     "(src.reference.coarse_scheme), NumPy float64, exact reaction term", **common, "params": prm,
                     **keep(R["1a"]), "params_total": 4, "params_nonzero": 4,
                     "params_note": "stored numbers: nu, rho, dx, dt (the 3-point stencil is derived from them)",
                     "flops_per_time_unit": 11 * NX * STEPS_PER_UNIT,
                     "flops_method": "analytic, 11 FLOPs per point per step as implemented in fisher_kpp_step "
                                     "(minimal form u + r*(u+ + u- - 2u) + a*u*(1-u): 8)",
                     "peak_memory_mb": 6 * NX * 8 / 2**20,
                     "peak_memory_method": "analytic, batch 1, float64: state + 2 rolled copies + laplacian + reaction + output",
                     "wallclock_s_per_time_unit": wall_fields(T["1a"]),
                     "wallclock_note": "NumPy on CPU only (no MPS backend)",
                     "build_cost": None, "training_cost": None, "llm_settings": llm,
                     "provenance": {"seed": {"test": 2, "timing_ic": TIMING_IC_SEED}, "config": "src/eval/eval_fisher_kpp.py"}})
        # 1b fine reference
        e = T["1b"]
        recs.append({"approach": 1, "variant": "1b-fine-exponax", "label": "fine reference: Exponax ETDRK4, 1024 points, "
                     "dt 5e-4, float64 (the solver that generated the test data)", **common, "params": prm,
                     "grid": FINE_NX, "dt": 1.0 / (N_STEPS * FINE_SUBSTEPS), "coarsening": None,
                     "coarsening_note": "4x finer grid and 10x finer time step than the 256-point / dt 0.005 evaluation grid",
                     "nrmse_step": 0.0, "nrmse_step_t0": 0.0, "nrmse_rollout": 0.0, "stable_horizon": N_STEPS,
                     "accuracy_note": "0 by definition: it is the reference (not re-run on the test ICs; generation "
                                      "reproducibility checked on the val split, see results/eval_fisher_kpp/val_dry.json)",
                     "params_total": e["params_total_real_numbers"], "params_nonzero": e["params_nonzero"],
                     "params_note": f"array leaves of the Exponax stepper (ETDRK coefficients etc.); "
                                    f"{e['params_total_stored_elements']} stored elements, complex counted as 2 real numbers",
                     "flops_per_time_unit": e["flops_per_time_unit"],
                     "flops_method": "XLA cost_analysis of one jitted stepper call at batch 1 x 2000 steps per time unit "
                                     "(CPU backend)",
                     "peak_memory_mb": e["peak_memory_mb_batch1_rollout"],
                     "peak_memory_method": "XLA memory_analysis (arguments + outputs + temporaries) of the compiled "
                                           "200-output rollout, batch 1",
                     "wallclock_s_per_time_unit": wall_fields(e["wallclock_s_per_time_unit"]),
                     "wallclock_note": f"JAX {e['jax_version']} CPU, float64, jitted vmap rollout; no MPS backend",
                     "build_cost": None, "training_cost": None, "llm_settings": llm,
                     "provenance": {"seed": {"timing_ic": TIMING_IC_SEED}, "config": "src/reference/exponax_fisher_kpp.py"}})
        # networks
        arch_w = wall_fields(T["net_arch"])
        for key, ap, var in [("3", 3, None)] + [(f"{a}_{v}", int(a), v) for (a, v) in MODELS]:
            src = source_record(ap, nu, rho, var)
            if ap == 3:
                net = make_net(nu, rho, dtype=torch.float64).float()
                wpath = "closed form, make_net(nu, rho) (no weight file)"
            else:
                net, p = load_net(str(ap), var, nu, rho)
                wpath = str(p.relative_to(ROOT)) + " (gitignored)"
            total, nz = count_params(net)
            fl = flops_per_point(net)
            rec = {"approach": ap, **({"variant": var} if var else {}), "label": src.get("label", "approach 3: "
                   "weight-space programmed looped conv net (closed-form weights)"), **common, "params": prm,
                   **keep(R[key]), "float_precision": "float32 (CPU)",
                   "architecture": src.get("architecture"),
                   "params_total": total, "params_nonzero": nz,
                   "flops_per_time_unit": fl["dense"] * NX * STEPS_PER_UNIT,
                   "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * NX * STEPS_PER_UNIT,
                   "flops_method": "analytic per point per step (MAC = 2, bias/ReLU/residual = 1) x 256 x 200; dense as "
                                   "executed, nonzero_only structural (src.build.fisher_kpp_wsp.flops_per_point)",
                   "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                                      "inference_analytic_batch100_float32": memory_mb(net, 100, 4),
                                      "training": (src.get("peak_memory_mb") or {}).get("training")
                                      if isinstance(src.get("peak_memory_mb"), dict) else None},
                   "peak_memory_method": "analytic (src.build.fisher_kpp_wsp.memory_mb): parameters + input + padded "
                                         "input + hidden pre/post ReLU + output",
                   "wallclock_s_per_time_unit": arch_w,
                   "wallclock_note": "timed once per (nu, rho) on the approach-3 net; approaches 4 and 5 share the "
                                     "architecture and dense ops, so the same timing applies",
                   "build_cost": src.get("build_cost"), "training_cost": src.get("training_cost"),
                   "llm_settings": {**llm, "model_origin": src.get("llm_settings")},
                   "provenance": {"seed": {"test": 2}, "config": src.get("provenance", {}).get("config"),
                                  "weights": wpath, "source_record_date": src.get("date"),
                                  "source_record_commit": src.get("provenance", {}).get("commit")}}
            if ap == 3:
                rec["float64"] = keep(R["3_float64"])
            recs.append(rec)
    return recs


def cmd_val_dry():
    res = evaluate_all("val")
    # reproducibility of the fine reference on the val split (seed 1)
    from src.reference.exponax_fisher_kpp import solve
    from src.reference.generate_fisher_kpp import initial_conditions
    repro = {}
    for nu, rho in PAIRS:
        u, meta = load_split("val", nu, rho)
        u0 = np.asarray(initial_conditions(meta.get("seed", 1), u.shape[0]), dtype=np.float64)
        ref = solve(u0, nu, rho, 1.0, N_STEPS, FINE_SUBSTEPS)[:, :, ::4]
        repro[tag(nu, rho)] = {"seed": meta.get("seed", 1), "max_abs_diff_vs_stored_float32": float(np.abs(ref - u).max())}
    res["fine_reference_reproducibility_val"] = repro
    print(json.dumps(repro))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "val_dry.json").write_text(json.dumps(res, indent=1))
    if TIMING.exists():
        recs = make_records({k: v for k, v in res.items() if k.startswith("nu")}, json.loads(TIMING.read_text()))
        print(f"dry run: {len(recs)} records built (not appended)")


def cmd_test():
    if MARKER.exists():
        raise SystemExit(f"test split already evaluated ({MARKER}); refusing to run again")
    if not TIMING.exists():
        raise SystemExit("run the time command first")
    timing = json.loads(TIMING.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started"}))
    _TEST_UNLOCKED[0] = True
    res = evaluate_all("test")
    (OUT / "test_results.json").write_text(json.dumps(res, indent=1))
    recs = make_records(res, timing)
    from src.eval.records import append
    for r in recs:
        append(r)
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                  "models": sorted(k for k in res[next(iter(res))] if k[0].isdigit()),
                                  "pairs": [tag(*p) for p in PAIRS], "records_appended": len(recs)}, indent=1))


# ---------------------------------------------------------------- summary
def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if x == 0:
        return "0"
    if not math.isfinite(x):
        return "inf"
    return f"{x:.{nd}e}"


def cmd_summary():
    recs = [json.loads(line) for line in RUNS.read_text().splitlines()]
    pairs = {tag(*p): p for p in PAIRS}

    def match(r, nu, rho):
        p = r.get("params", {})
        return (r.get("test_case") == "fisher_kpp_1d" and "nu" in p and abs(float(p["nu"]) - nu) < 1e-12
                and abs(float(p["rho"]) - rho) < 1e-12)

    order = [(1, "1a-coarse-numpy", "1a coarse FD (NumPy)"), (1, "1b-fine-exponax", "1b fine ETDRK4 (Exponax)"),
             (2, None, "2 LLM, no tools"), (3, None, "3 WSP net (hand-built)"),
             (4, "v1-onestep", "4 WSP + GD, v1 one-step"), (4, "v2-rollout", "4 WSP + GD, v2 rollout"),
             (5, "v1-onestep", "5 random init, v1 one-step"), (5, "v2-rollout", "5 random init, v2 rollout"),
             (6, "FNO", "6 FNO (trained by us)"), (6, "U-Net", "6 U-Net (trained by us)")]
    lines = ["| nu, rho | approach | one-step nRMSE (all t) | one-step nRMSE (t=0) | rollout nRMSE | nRMSE t=1 | "
             "stable horizon | max excursion | params (all / nonzero) | FLOPs / time unit | wall s / time unit, CPU b1 | "
             "MPS b1 | CPU b100 per traj. |", "|" + "---|" * 13]
    for t, (nu, rho) in pairs.items():
        for ap, var, name in order:
            cand = [r for r in recs if r.get("approach") == ap and match(r, nu, rho) and r.get("nrmse_rollout") is not None]
            if ap in (1, 4, 5):
                cand = [r for r in cand if r.get("variant") == var]
            if ap == 6:
                cand = [r for r in cand if var in r.get("label", "")]
            if not cand:
                lines.append(f"| {nu}, {rho} | {name} | no test record in results/runs.jsonl |" + " |" * 11)
                continue
            r = cand[-1]
            if ap == 6:
                step_all, step0 = r.get("nrmse_step_all_levels"), r.get("nrmse_step")
                w = r.get("wallclock_s_per_time_unit")
                wc, wm, wb = w, None, r.get("wallclock_s_per_time_unit_batch100_per_trajectory")
                wc = f"{w:.3g} (JAX)" if isinstance(w, float) else w
            else:
                step_all, step0 = r.get("nrmse_step"), r.get("nrmse_step_t0")
                w = r.get("wallclock_s_per_time_unit") or {}
                wc = w.get("cpu_float32_batch1") or w.get("cpu_numpy_float64_batch1") or w.get("cpu_float64_batch1")
                wm = w.get("mps_float32_batch1")
                wb = (w.get("cpu_float32_batch100_per_trajectory") or w.get("cpu_numpy_float64_batch100_per_trajectory")
                      or w.get("cpu_float64_batch100_per_trajectory"))
                wc = f"{wc:.3g}" if isinstance(wc, float) else wc
            ex = (r.get("max_excursion_outside_01") or {}).get("rollout")
            if ex is None and r.get("rollout_range"):
                lo, hi = r["rollout_range"]
                ex = max(0.0, -lo, hi - 1.0)
            fl = r.get("flops_per_time_unit")
            lines.append(f"| {nu}, {rho} | {name} | {fmt(step_all)} | {fmt(step0)} | {fmt(r.get('nrmse_rollout'))} | "
                         f"{fmt(r.get('nrmse_rollout_t1.0'))} | {r.get('stable_horizon')} | {fmt(ex)} | "
                         f"{r.get('params_total')} / {r.get('params_nonzero')} | {fmt(fl if isinstance(fl, float) or isinstance(fl, int) else None)} | "
                         f"{wc} | {fmt(wm, 3) if wm else '-'} | {fmt(wb, 3) if wb else '-'} |")
    n2 = sum(1 for r in recs if r.get("approach") == 2 and r.get("test_case") == "fisher_kpp_1d")
    lines.append(f"\napproach 2 records for fisher_kpp_1d in results/runs.jsonl: {n2}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_table.md").write_text("\n".join(lines) + "\n")   # pasted into results/fisher_kpp_summary.md
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val-dry", "time", "test", "summary"])
    a = ap.parse_args()
    {"val-dry": cmd_val_dry, "time": cmd_time, "test": cmd_test, "summary": cmd_summary}[a.cmd]()


if __name__ == "__main__":
    main()
