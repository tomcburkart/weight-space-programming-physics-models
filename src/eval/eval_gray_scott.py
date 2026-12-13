"""Evaluation session for Gray-Scott 2D at 64 x 64 (briefs/eval_gray_scott.md): approaches 1a, 1b, 3, 4, 5.

Commands (repo root):
  uv run python -m src.eval.eval_gray_scott val-dry   # whole pipeline on the val split, no records appended
  uv run python -m src.eval.eval_gray_scott time      # cost: CPU / MPS wall-clock, memory, Exponax cost (own ICs)
  uv run python -m src.eval.eval_gray_scott test      # ONE-TIME test evaluation, appends records; refuses to rerun
  uv run python -m src.eval.eval_gray_scott summary   # tables from results/runs.jsonl + test_results.json

Protocol (docs/PLAN.md, Gray-Scott evaluation protocol). Reference: the stored Exponax ETDRK4 trajectories
(256 x 256, dt = 1, stored every 10 time units), 64 x 64 = u[..., ::2, ::2] of the stored 128 x 128 arrays.
One "step" = one stored snapshot = 10 time units = 10 sub-steps (dt = 1) of the coarse scheme / the networks.

  one-step     teacher-forced from the true snapshot at every level 0..99 to the next (nrmse_step, vrmse_step);
               *_t0: level 0 only
  rollout      from t = 0 over 30 snapshots (t = 10 .. 300): mean over snapshots and trajectories; VRMSE and nRMSE
               in the windows 1-5, 6-12, 13-30; stable_horizon = snapshots until the mean nRMSE > 0.1;
               vrmse_horizon = snapshots until the mean VRMSE > 1
  long         the same rollout continued to t = 1000 (100 snapshots): finite, ranges, excursion outside the
               hinge box A in [-0.5, 1.7], B in [-0.7, 2.2] tracked at every sub-step, nRMSE / VRMSE at t = 1000

Extra (requested): spatial variance of the reference per trajectory, channel and snapshot, and every VRMSE also
without the (trajectory, snapshot) pairs whose reference is near-uniform (spatial variance of A or B below
VAR_FLOOR), with nRMSE reported next to VRMSE everywhere. All of it is computed in the single test pass; the
predictions are saved to data/eval_gray_scott/{split}/ (gitignored) for later analysis without re-running.

Networks 3 / 4 / 5 run as the plain GrayScottNet module in float32 on MPS (as the training session's validation
metrics); approach 3 is also run in float64 on CPU for F64_REGIME as a precision check.

Phase 3 coarsening option (briefs/phase3_eval_coarsening.md, driver src/eval/eval_coarsening.py):
set_coarsening(k, variant) switches the module (and the rollout helper of src.train.posttrain_gray_scott) to grid
64 / k, dx = k / 32 and the variant's dt, sub-steps per snapshot and hinge box (src.build.coarsening_wsp.gs_setup:
"grid-and-time" dt = 2, 5, 10 with the box A, B in [-2, 3]; "grid-only" dt = 1 with the phase 2 box), and
load_split to u[..., ::2k, ::2k]. Without a call (k = 1) every function behaves exactly as before.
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

from src.build.gray_scott_wsp import (A_RANGE, B_RANGE, D_A, D_B, DT, DX, N, REGIMES, build_model, choose_lattices,
                                      count_params, flops_per_point, make_net, memory_mb)
from src.eval import metrics
from src.reference.coarse_scheme import gray_scott_step
from src.train.posttrain_gray_scott import chunked, rollout as net_rollout, sanitize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gray_scott"
OUT = ROOT / "results" / "eval_gray_scott"
PRED = ROOT / "data" / "eval_gray_scott"
MARKER = OUT / "TEST_EVALUATED.json"
TIMING = OUT / "timing.json"
RUNS = ROOT / "results" / "runs.jsonl"
MODELS = {4: ROOT / "data" / "models" / "approach4_gs", 5: ROOT / "data" / "models" / "approach5_gs"}
SUB = 10                      # sub-steps per snapshot
N_LEVELS = 101
N_SNAP = 100                  # long rollout
ROLL = 30                     # rollout metric horizon
CHUNK = 5                     # states per call of the plain module (hidden activations ~350 MB per state)
F64_REGIME = "gliders"        # float64 check of approach 3 (B sits on the hinge at 0 over most of the field)
VAR_FLOOR = 1e-4              # spatial variance below this (std 0.01) = near-uniform reference
FINE_N = 256
TIMING_IC_SEED = 30000        # own seed for timing inputs (dataset seeds 1000 r + {0, 1, 2}, build seeds 10000+)
TIMING_SNAPS = 1              # networks: 1 snapshot = 10 sub-steps per timed rep
REPS = 3
_TEST_UNLOCKED = [False]
VARIANT_45 = "gs-rollout"
K_COARSE = 1                  # phase 3 coarsening factor (set_coarsening); 1 = phase 2 setup
_K1 = {"N": N, "DX": DX, "DT": DT, "SUB": SUB, "A_RANGE": A_RANGE, "B_RANGE": B_RANGE, "CHUNK": CHUNK}
LLM_SETTINGS = {"session": "evaluation session (briefs/eval_gray_scott.md), Claude Code agent; the LLM wrote and ran "
                           "the evaluation code only, no LLM call at inference time",
                "model_id": "claude-opus-5-5", "effort_or_thinking": "Claude Code default (not set)",
                "max_tokens": "Claude Code default (not exposed)", "claude_code_version": "2.1.326",
                "plan": "subscription (ANTHROPIC_API_KEY not set)", "tools": "enabled (shell, file read/write)",
                "date": "2026-11-27"}


def log(s):
    print(s, flush=True)


def set_coarsening(k: int, variant: str = "grid-and-time") -> dict:
    """Phase 3: grid 64 / k, the variant's dt / sub-steps / box, data u[..., ::2k, ::2k]; k = 1 restores phase 2.
    Also sets the module constants that src.train.posttrain_gray_scott.rollout reads (SUB, N, box)."""
    global N, DX, DT, SUB, A_RANGE, B_RANGE, CHUNK, K_COARSE
    import src.train.posttrain_gray_scott as pg
    if k == 1:
        vals = dict(_K1)
    else:
        from src.build.coarsening_wsp import gs_lattices, gs_setup
        s = gs_setup(k, variant)
        m_b, m = gs_lattices(k, variant)
        arch = build_model(m_b, m, *s["box"])
        hidden = arch.sq.out_channels + arch.prod.out_channels
        vals = {"N": s["grid"], "DX": s["dx"], "DT": s["dt"], "SUB": s["substeps"],
                "A_RANGE": tuple(s["box"][0]), "B_RANGE": tuple(s["box"][1]),
                "CHUNK": max(1, min(50, int(1.2e9 // (hidden * s["grid"] ** 2 * 4))))}
    N, DX, DT, SUB, A_RANGE, B_RANGE, CHUNK = (vals[x] for x in ("N", "DX", "DT", "SUB", "A_RANGE", "B_RANGE", "CHUNK"))
    K_COARSE = k
    pg.SUB, pg.N, pg.A_RANGE, pg.B_RANGE = SUB, N, A_RANGE, B_RANGE
    return {**vals, "k": k, "variant": variant if k != 1 else "phase 2"}


# ---------------------------------------------------------------- data
def load_split(split: str, regime: str):
    if split == "test" and not _TEST_UNLOCKED[0]:
        raise RuntimeError("test split is locked outside the one-time test command")
    if split not in ("val", "test"):
        raise RuntimeError(split)
    with np.load(DATA / split / f"{regime}.npz") as z:
        u = z["u"][..., ::2 * K_COARSE, ::2 * K_COARSE].astype(np.float64)   # stored float32, 128 x 128 -> 64 / k
        meta = json.loads(str(z["meta"]))
    assert meta["regime"] == regime and (meta["f"], meta["k"]) == REGIMES[regime] and meta["split"] == split, meta
    assert u.shape[1:] == (N_LEVELS, 2, N, N), u.shape
    return np.ascontiguousarray(u), meta


def reference_variance(u: np.ndarray) -> dict:
    """Spatial variance of the reference per trajectory, snapshot and channel: (n, 101, 2)."""
    var = np.var(u, axis=(-2, -1))
    mn = var.min(-1)                                                  # min over channels
    levels = [0, 1, 5, 10, 30, 50, 100]
    return {
        "var": var,
        "summary": {
            "var_floor": VAR_FLOOR,
            "ic_type": ["gaussians" if i % 2 == 0 else "fourier" for i in range(u.shape[0])],
            "var_A_at_level": {str(l): [float(v) for v in var[:, l, 0]] for l in levels},
            "var_B_at_level": {str(l): [float(v) for v in var[:, l, 1]] for l in levels},
            "min_var_over_levels_1_100_A": [float(v) for v in var[:, 1:, 0].min(1)],
            "min_var_over_levels_1_100_B": [float(v) for v in var[:, 1:, 1].min(1)],
            "n_near_uniform_at_t1000": int((mn[:, -1] < VAR_FLOOR).sum()),
            "n_near_uniform_any_level_1_30": int((mn[:, 1:ROLL + 1] < VAR_FLOOR).any(1).sum()),
            "first_near_uniform_level": [int(np.nonzero(m < VAR_FLOOR)[0][0]) if (m < VAR_FLOOR).any() else None
                                         for m in mn],
            "fraction_near_uniform_pairs_levels_1_100": float((mn[:, 1:] < VAR_FLOOR).mean()),
        },
    }


# ---------------------------------------------------------------- metrics
def fmean(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return float("nan")
    with np.errstate(all="ignore"):
        r = float(np.mean(np.nan_to_num(a, nan=np.inf)))
    return r if not math.isnan(r) else float("inf")


def fmed(a) -> float:
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=np.inf)
    return float(np.median(a)) if a.size else float("nan")


def first_over(per_t: np.ndarray, thr: float) -> int:
    over = np.nonzero(np.nan_to_num(per_t, nan=np.inf) > thr)[0]
    return int(over[0]) if over.size else int(per_t.size)


def vrmse_per_channel(pred, target, eps=metrics.VRMSE_EPS):
    """(n, t, 2): The Well's VRMSE before the channel mean (same as metrics.vrmse_per_time without .mean(-1))."""
    mse = np.mean((pred - target) ** 2, axis=(-2, -1))
    return np.sqrt(mse / (np.var(target, axis=(-2, -1)) + eps))


def box_stats(mins, maxs, n_out, pts, finite) -> dict:
    if mins is None:
        return None
    with np.errstate(all="ignore"):
        lo_a, hi_a = float(np.nanmin(mins[:, 0])), float(np.nanmax(maxs[:, 0]))
        lo_b, hi_b = float(np.nanmin(mins[:, 1])), float(np.nanmax(maxs[:, 1]))
    exc = max(0.0, A_RANGE[0] - lo_a, hi_a - A_RANGE[1], B_RANGE[0] - lo_b, hi_b - B_RANGE[1])
    if not finite:
        exc = float("inf")
    return {"A_range": [lo_a, hi_a], "B_range": [lo_b, hi_b],
            "inside_box": bool(finite and exc == 0.0), "max_excursion_outside_box": exc,
            "substeps_with_points_outside": int((n_out > 0).sum()),
            "max_fraction_points_outside": float(n_out.max() / pts),
            "first_substep_outside": int(np.nonzero(n_out > 0)[0][0] + 1) if (n_out > 0).any() else None}


def score(step: np.ndarray, roll: np.ndarray, u: np.ndarray, track: dict, var: np.ndarray) -> dict:
    """step, roll: (n, 100, 2, N, N) predictions of u[:, 1:]; var: (n, 101, 2) reference spatial variance."""
    tgt = u[:, 1:]
    n = u.shape[0]
    with np.errstate(all="ignore"):
        sn, sv = metrics.nrmse_per_time(step, tgt), metrics.vrmse_per_time(step, tgt)
        rn, rv = metrics.nrmse_per_time(roll, tgt), metrics.vrmse_per_time(roll, tgt)
        svc, rvc = vrmse_per_channel(step, tgt), vrmse_per_channel(roll, tgt)
        rmse_c = np.sqrt(np.mean((roll - tgt) ** 2, axis=(-2, -1)))          # (n, 100, 2)
    ok = var[:, 1:].min(-1) >= VAR_FLOOR                                     # (n, 100): non-degenerate reference
    nm, vm = rn.mean(0), rv.mean(0)
    finite = bool(np.isfinite(roll).all())
    w = {"1_5": slice(0, 5), "6_12": slice(5, 12), "13_30": slice(12, 30)}
    out = {
        "nrmse_step": fmean(sn), "vrmse_step": fmean(sv),
        "nrmse_step_t0": fmean(sn[:, 0]), "vrmse_step_t0": fmean(sv[:, 0]),
        "vrmse_step_median": fmed(sv), "vrmse_step_channels": [fmean(svc[..., 0]), fmean(svc[..., 1])],
        "nrmse_rollout": fmean(rn[:, :ROLL]), "vrmse_rollout": fmean(rv[:, :ROLL]),
        **{f"vrmse_rollout_{k}": fmean(rv[:, s]) for k, s in w.items()},
        **{f"nrmse_rollout_{k}": fmean(rn[:, s]) for k, s in w.items()},
        "stable_horizon": first_over(nm[:ROLL], metrics.STABLE_HORIZON_THRESHOLD),
        "vrmse_horizon": first_over(vm[:ROLL], 1.0),
        "stable_horizon_100": first_over(nm, metrics.STABLE_HORIZON_THRESHOLD),
        "vrmse_horizon_100": first_over(vm, 1.0),
        "nrmse_rollout_31_100": fmean(rn[:, ROLL:]), "vrmse_rollout_31_100": fmean(rv[:, ROLL:]),
        "nrmse_t1000": fmean(rn[:, -1]), "vrmse_t1000": fmean(rv[:, -1]),
        "nrmse_t1000_median": fmed(rn[:, -1]), "vrmse_t1000_median": fmed(rv[:, -1]),
        "long_finite": finite,
        "rollout_range_A": [float(np.nanmin(roll[:, :, 0])), float(np.nanmax(roll[:, :, 0]))] if np.isfinite(roll).any() else None,
        "rollout_range_B": [float(np.nanmin(roll[:, :, 1])), float(np.nanmax(roll[:, :, 1]))] if np.isfinite(roll).any() else None,
        "one_step_range": [float(np.nanmin(step)), float(np.nanmax(step))] if np.isfinite(step).any() else None,
        "box_rollout_30": box_stats(*(track.get("30") or (None,) * 3), n * N * N, bool(np.isfinite(roll[:, :ROLL]).all())),
        "box_rollout_100": box_stats(*(track.get("100") or (None,) * 3), n * N * N, finite),
        # VRMSE without near-uniform reference fields (variance of A or B below VAR_FLOOR)
        "near_uniform": {
            "var_floor": VAR_FLOOR,
            "n_pairs_excluded_step": int((~ok).sum()), "n_pairs_excluded_rollout_30": int((~ok[:, :ROLL]).sum()),
            "n_traj_excluded_t1000": int((~ok[:, -1]).sum()),
            "vrmse_step_excl": fmean(sv[ok]), "vrmse_rollout_excl": fmean(rv[:, :ROLL][ok[:, :ROLL]]),
            "vrmse_t1000_excl": fmean(rv[:, -1][ok[:, -1]]), "nrmse_t1000_excl": fmean(rn[:, -1][ok[:, -1]]),
            "vrmse_step_only_near_uniform": fmean(sv[~ok]), "nrmse_step_only_near_uniform": fmean(sn[~ok]),
        },
        "one_step_per_level_mean": {"nrmse": [float(v) for v in sn.mean(0)], "vrmse": [float(v) for v in sv.mean(0)]},
        "rollout_per_snapshot_mean": {"nrmse": [float(v) for v in nm], "vrmse": [float(v) for v in vm],
                                      "vrmse_median": [fmed(rv[:, j]) for j in range(rv.shape[1])]},
        "per_trajectory": {
            "nrmse_step": [fmean(x) for x in sn], "vrmse_step": [fmean(x) for x in sv],
            "nrmse_rollout_30": [fmean(x) for x in rn[:, :ROLL]], "vrmse_rollout_30": [fmean(x) for x in rv[:, :ROLL]],
            "nrmse_t1000": [float(x) for x in rn[:, -1]], "vrmse_t1000": [float(x) for x in rv[:, -1]],
            "vrmse_t1000_A_B": [[float(a), float(b)] for a, b in rvc[:, -1]],
            "rmse_t1000_A_B": [[float(a), float(b)] for a, b in rmse_c[:, -1]],
            "nrmse_per_snapshot": [[float(v) for v in x] for x in rn],
            "vrmse_per_snapshot": [[float(v) for v in x] for x in rv],
        },
    }
    out["vrmse"] = out["vrmse_step"]
    return out


# ---------------------------------------------------------------- runners
@torch.no_grad()
def run_net(net, u: np.ndarray, dev: str, dtype) -> tuple:
    net = net.to(dev, dtype).eval()
    step_fn = chunked(net, CHUNK)
    ut = torch.as_tensor(u, dtype=dtype, device=dev)
    n = ut.shape[0]
    x = ut[:, :-1].reshape(-1, 2, N, N)
    one = []
    for i in range(0, x.shape[0], 50):
        z = x[i:i + 50]
        for _ in range(SUB):
            z = step_fn(z)
        one.append(z.cpu().double().numpy())
    step = np.concatenate(one).reshape(n, N_LEVELS - 1, 2, N, N)
    roll, mins, maxs, n_out = net_rollout(step_fn, ut[:, 0], N_SNAP, track=True)
    s30 = ROLL * SUB
    track = {"30": (mins[:s30], maxs[:s30], n_out[:s30]), "100": (mins, maxs, n_out)}
    if dev == "mps":
        torch.mps.empty_cache()
    return step, roll, track


def run_coarse(u: np.ndarray, f: float, k: float) -> tuple:
    a, b = u[:, :-1, 0].copy(), u[:, :-1, 1].copy()
    for _ in range(SUB):
        a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
    step = np.stack([a, b], 2)
    a, b = u[:, 0, 0].copy(), u[:, 0, 1].copy()
    roll, mins, maxs, n_out = [], [], [], []
    for _ in range(N_SNAP):
        for _ in range(SUB):
            a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
            mins.append([a.min(), b.min()])
            maxs.append([a.max(), b.max()])
            n_out.append(int(((a < A_RANGE[0]) | (a > A_RANGE[1]) | (b < B_RANGE[0]) | (b > B_RANGE[1])).sum()))
        roll.append(np.stack([a, b], 1))
    mins, maxs, n_out = np.array(mins), np.array(maxs), np.array(n_out)
    s30 = ROLL * SUB
    return step, np.stack(roll, 1), {"30": (mins[:s30], maxs[:s30], n_out[:s30]), "100": (mins, maxs, n_out)}


def load_trained(ap: int, regime: str):
    path = MODELS[ap] / f"{regime}.pt"
    if not path.exists():
        return None, path
    net = build_model(*choose_lattices(DT)).to(torch.float32)
    net.load_state_dict(torch.load(path, weights_only=True))
    return net, path


def save_pred(split: str, name: str, regime: str, step, roll):
    d = PRED / split
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{name}_{regime}.npz", step=step.astype(np.float32), roll=roll.astype(np.float32))


def evaluate_all(split: str, regimes=None) -> dict:
    regimes = regimes or list(REGIMES)
    res, variances = {}, {}
    for regime in regimes:
        t_reg = time.perf_counter()
        f, k = REGIMES[regime]
        u, meta = load_split(split, regime)
        rv = reference_variance(u)
        variances[regime] = rv["var"]
        R = {"n_traj": int(u.shape[0]), "data_meta": {kk: meta[kk] for kk in ("seed", "n", "split", "f", "k", "ic")},
             "reference_variance": rv["summary"], "missing": []}
        jobs = [("1a", None, "numpy", None), ("3", make_net(f, k, dtype=torch.float64).float(), "mps", torch.float32)]
        for ap in (4, 5):
            net, path = load_trained(ap, regime)
            if net is None:
                R["missing"].append({"approach": ap, "weights": str(path.relative_to(ROOT))})
            else:
                jobs.append((str(ap), net, "mps", torch.float32))
        if regime == F64_REGIME:
            jobs.append(("3_float64", make_net(f, k, dtype=torch.float64), "cpu", torch.float64))
        for name, net, dev, dtype in jobs:
            t0 = time.perf_counter()
            if name == "1a":
                step, roll, track = run_coarse(u, f, k)
            else:
                step, roll, track = run_net(net, u, dev, dtype)
            save_pred(split, name, regime, step, roll)
            R[name] = score(step, roll, u, track, rv["var"])
            R[name]["eval_wall_s"] = time.perf_counter() - t0
            R[name]["device_dtype"] = {"1a": "NumPy float64 (CPU)"}.get(name, f"{dev} {str(dtype).split('.')[-1]}, "
                                                                            "plain GrayScottNet module")
            m = R[name]
            log(json.dumps({"split": split, "regime": regime, "model": name, "nrmse_step": m["nrmse_step"],
                            "vrmse_step": m["vrmse_step"], "nrmse_rollout": m["nrmse_rollout"],
                            "vrmse_rollout": m["vrmse_rollout"], "stable_horizon": m["stable_horizon"],
                            "vrmse_horizon": m["vrmse_horizon"], "nrmse_t1000": m["nrmse_t1000"],
                            "vrmse_t1000": m["vrmse_t1000"], "vrmse_t1000_excl": m["near_uniform"]["vrmse_t1000_excl"],
                            "box100": (m["box_rollout_100"] or {}).get("inside_box"), "wall_s": round(m["eval_wall_s"], 1)}))
        res[regime] = R
        log(json.dumps({"regime": regime, "regime_wall_s": round(time.perf_counter() - t_reg, 1)}))
    return res, variances


# ---------------------------------------------------------------- timing / cost (own ICs, no dataset states)
def timing_ics(n: int, regime: str, size: int) -> np.ndarray:
    from src.reference.exponax_gray_scott import ic_fourier, ic_gaussians
    f, k = REGIMES[regime]
    rng = np.random.default_rng(TIMING_IC_SEED + list(REGIMES).index(regime))
    return np.stack([ic_gaussians(rng, size) if i % 2 == 0 else ic_fourier(rng, size, f, k) for i in range(n)])


@torch.no_grad()
def time_torch(step, dev: str, x0: np.ndarray) -> dict:
    x = torch.as_tensor(x0, dtype=torch.float32, device=dev)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    if dev == "mps":
        torch.mps.empty_cache()
    best = float("inf")
    for rep in range(REPS + 1):
        z = x
        sync()
        t0 = time.perf_counter()
        for _ in range(SUB * TIMING_SNAPS):
            z = step(z)
        sync()
        if rep:
            best = min(best, time.perf_counter() - t0)
    out = {"s_per_time_unit": best / (SUB * TIMING_SNAPS * DT)}
    if dev == "mps":
        out["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    return out


def time_numpy(f, k, x0: np.ndarray) -> float:
    best = float("inf")
    for rep in range(REPS + 1):
        a, b = x0[:, 0].copy(), x0[:, 1].copy()
        t0 = time.perf_counter()
        for _ in range(100):
            a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
        if rep:
            best = min(best, time.perf_counter() - t0)
    return best / (100 * DT)


def exponax_cost(regime: str, x0: np.ndarray) -> dict:
    import jax
    import jax.numpy as jnp
    import exponax as ex
    from src.reference import exponax_gray_scott as eg
    f, k = REGIMES[regime]
    # the stepper exactly as eg.solve builds it (256 x 256, dt = 1, ETDRK4, dealiasing default 1/2)
    st = ex.stepper.reaction.GrayScott(2, eg.L, FINE_N, DT, diffusivity_1=D_A, diffusivity_2=D_B,
                                       feed_rate=f, kill_rate=k, order=4)
    leaves = [x for x in jax.tree_util.tree_leaves(st) if hasattr(x, "shape") and hasattr(x, "dtype")]
    n_stored = sum(int(np.size(x)) for x in leaves)
    n_real = sum(int(np.size(x)) * (2 if jnp.iscomplexobj(x) else 1) for x in leaves)
    n_nonzero = sum(int(np.count_nonzero(np.asarray(x))) for x in leaves)
    n_t = 100                                     # time units per timed rollout (10 snapshots x 10 steps)
    roll = jax.jit(jax.vmap(ex.rollout(ex.repeat(st, SUB), n_t // SUB, include_init=False)))
    wall = {}
    for b in (1, 10):
        x = jnp.asarray(x0[:b], dtype=jnp.float64)
        roll(x).block_until_ready()
        best = float("inf")
        for _ in range(REPS):
            t0 = time.perf_counter()
            roll(x).block_until_ready()
            best = min(best, time.perf_counter() - t0)
        wall[f"cpu_float64_batch{b}"] = best / n_t
    t0 = time.perf_counter()
    eg.solve(x0[:1], f, k, float(n_t), n_t // SUB, SUB)        # the generator's entry point, incl. jit compile
    solve_wall = (time.perf_counter() - t0) / n_t
    x1 = jnp.asarray(x0[:1], dtype=jnp.float64)
    ca = jax.jit(jax.vmap(st)).lower(x1).compile().cost_analysis()
    ca = ca[0] if isinstance(ca, (list, tuple)) else ca
    ma = roll.lower(x1).compile().memory_analysis()
    mem = (ma.argument_size_in_bytes + ma.output_size_in_bytes + ma.temp_size_in_bytes) / 2**20 if ma else None
    return {"params_total_stored_elements": n_stored, "params_total_real_numbers": n_real, "params_nonzero": n_nonzero,
            "flops_per_time_unit": float(ca["flops"]) / DT, "peak_memory_mb_batch1_rollout": mem,
            "wallclock_s_per_time_unit": wall, "solve_incl_compile_s_per_time_unit_batch1_100tu": solve_wall,
            "jax_version": jax.__version__}


def cmd_time():
    from src.eval.records import hardware
    from src.train.hinge_mps import fused_step
    out = {"hardware": hardware(), "torch": torch.__version__,
           "reps": f"best of {REPS} after one warm-up; networks: {SUB * TIMING_SNAPS} sub-steps (time units) per rep, "
                   "coarse NumPy: 100 sub-steps, Exponax: 100 time units",
           "inputs": f"timing_ics (ic_gaussians / ic_fourier, default_rng({TIMING_IC_SEED} + regime index)), "
                     "no dataset states",
           "torch_num_threads": torch.get_num_threads(), "regimes": {}}
    for regime in REGIMES:
        f, k = REGIMES[regime]
        x256 = timing_ics(10, regime, FINE_N)
        x64 = x256[..., ::4, ::4].copy()
        net = make_net(f, k, dtype=torch.float64).float()
        w, mem = {}, {}
        for dev in ("cpu", "mps"):
            net = net.to(dev)
            for b in (1, 10):
                r = time_torch(net, dev, x64[:b])
                w[f"{dev}_float32_batch{b}"] = r["s_per_time_unit"]
                if "mps_driver_allocated_mb" in r:
                    mem[f"mps_driver_allocated_mb_after_batch{b}"] = r["mps_driver_allocated_mb"]
        fused = {f"mps_fused_float32_batch{b}": time_torch(lambda z: fused_step(net, z), "mps", x64[:b])["s_per_time_unit"]
                 for b in (1, 10)}
        w1a = {f"cpu_numpy_float64_batch{b}": time_numpy(f, k, x64[:b]) for b in (1, 10)}
        e = exponax_cost(regime, x256)
        out["regimes"][regime] = {"net_arch": w, "net_arch_memory": mem, "net_arch_fused_kernels": fused,
                                  "1a": w1a, "1b": e}
        log(json.dumps({regime: out["regimes"][regime]}))
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    OUT.mkdir(parents=True, exist_ok=True)
    TIMING.write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- records
def source_record(ap: int, regime: str) -> dict:
    best = None
    for line in RUNS.read_text().splitlines():
        r = json.loads(line)
        if (r.get("approach") == ap and r.get("test_case") == "gray_scott_2d" and r.get("nrmse_rollout") is None
                and r.get("params", {}).get("regime") == regime and (ap == 3 or r.get("variant") == VARIANT_45)):
            best = r
    if best is None:
        raise RuntimeError(f"no source record for approach {ap} {regime}")
    return best


def per_traj_wall(w: dict) -> dict:
    out = dict(w)
    for kk, v in w.items():
        if kk.endswith("batch10"):
            out[kk + "_per_trajectory"] = v / 10
    return out


ACC_KEYS = ("nrmse_step", "vrmse_step", "nrmse_step_t0", "vrmse_step_t0", "vrmse_step_median", "vrmse_step_channels",
            "nrmse_rollout", "vrmse_rollout", "vrmse_rollout_1_5", "vrmse_rollout_6_12", "vrmse_rollout_13_30",
            "nrmse_rollout_1_5", "nrmse_rollout_6_12", "nrmse_rollout_13_30", "stable_horizon", "vrmse_horizon",
            "stable_horizon_100", "vrmse_horizon_100", "nrmse_rollout_31_100", "vrmse_rollout_31_100",
            "nrmse_t1000", "vrmse_t1000", "nrmse_t1000_median", "vrmse_t1000_median", "long_finite",
            "rollout_range_A", "rollout_range_B", "one_step_range", "box_rollout_30", "box_rollout_100",
            "near_uniform", "vrmse")


def acc(m: dict) -> dict:
    d = {kk: m[kk] for kk in ACC_KEYS}
    d["nrmse_rollout_per_snapshot_mean"] = m["rollout_per_snapshot_mean"]["nrmse"]
    d["vrmse_rollout_per_snapshot_mean"] = m["rollout_per_snapshot_mean"]["vrmse"]
    return d


DROP_FROM_RECORD = ("nrmse_rollout_per_snapshot_mean", "vrmse_rollout_per_snapshot_mean")
TC_KEEP = ("steps_total", "steps_lr_sweep", "steps_final", "batch_size", "lr", "lr_sweep", "unroll_curriculum",
           "optimizer", "schedule", "loss", "flops_total", "flops_checkpoint_evals", "wallclock_s_train",
           "wallclock_s_total_incl_evals", "device", "dtype", "n_train_trajectories", "budget_rule",
           "skipped_steps_final")


def slim_record(rec: dict) -> dict:
    """Keep results/runs.jsonl under the pre-commit size limit (1 MB): per-snapshot curves stay in
    results/eval_gray_scott/test_results.json, the full training_cost in the training session's source record."""
    rec = {k: v for k, v in rec.items() if k not in DROP_FROM_RECORD}
    if isinstance(rec.get("float64_check"), dict):
        rec["float64_check"] = {k: v for k, v in rec["float64_check"].items() if k not in DROP_FROM_RECORD}
    tc = rec.get("training_cost")
    if isinstance(tc, dict):
        prov = rec.get("provenance") or {}
        rec["training_cost"] = {**{k: tc[k] for k in TC_KEEP if k in tc},
                                "full_record": f"training record of {prov.get('source_record_date')} "
                                               f"(commit {prov.get('source_record_commit')}) in results/runs.jsonl"}
    nf = rec.get("nonfinite_fields")
    if isinstance(nf, dict):
        keep = [d for d in nf["fields"] if not any(d["field"].startswith(p) or d["field"].startswith("float64_check." + p)
                                                   for p in DROP_FROM_RECORD)]
        if keep:
            rec["nonfinite_fields"] = {**nf, "fields": keep}
        else:
            rec.pop("nonfinite_fields")
    rec["record_note"] = ("per-snapshot mean curves (100 snapshots) and per-trajectory values: "
                          "results/eval_gray_scott/test_results.json; training_cost abridged (full: source record)")
    return rec


FULL_RECORDS = OUT / "test_records.jsonl"
COMPACT_KEYS = ("approach", "variant", "label", "test_case", "params", "grid", "dt", "coarsening", "substeps_per_snapshot",
                "nrmse_step", "vrmse_step", "nrmse_step_t0", "vrmse_step_t0", "nrmse_rollout", "vrmse_rollout",
                "vrmse_rollout_1_5", "vrmse_rollout_6_12", "vrmse_rollout_13_30", "stable_horizon", "vrmse_horizon",
                "nrmse_t1000", "vrmse_t1000", "long_finite", "vrmse", "params_total", "params_nonzero",
                "flops_per_time_unit", "flops_per_time_unit_nonzero_only", "float_precision", "build_cost", "date")


def compact_record(rec: dict, line: int) -> dict:
    """The line appended to results/runs.jsonl (pre-commit limit 1 MB on the file): all required fields, the headline
    metrics and a pointer to the full record in results/eval_gray_scott/test_records.jsonl."""
    out = {k: rec[k] for k in COMPACT_KEYS if k in rec}
    box = rec.get("box_rollout_100")
    if isinstance(box, dict):
        out["box_rollout_100"] = {k: box[k] for k in ("inside_box", "max_excursion_outside_box", "A_range", "B_range")}
    nu = rec.get("near_uniform")
    if isinstance(nu, dict):
        out["near_uniform"] = {k: nu[k] for k in ("var_floor", "n_traj_excluded_t1000", "vrmse_t1000_excl",
                                                  "vrmse_rollout_excl", "vrmse_step_excl")}
    if isinstance(rec.get("float64_check"), dict):
        out["float64_check"] = {k: rec["float64_check"][k] for k in ("nrmse_step", "vrmse_step", "nrmse_rollout",
                                                                      "vrmse_rollout", "vrmse_t1000")}
    pm = rec.get("peak_memory_mb")
    out["peak_memory_mb"] = ({k: pm[k] for k in ("inference_analytic_batch1_float32", "inference_analytic_batch10_float32")}
                             if isinstance(pm, dict) else pm)
    out["wallclock_s_per_time_unit"] = rec.get("wallclock_s_per_time_unit")
    tc = rec.get("training_cost")
    out["training_cost"] = ({k: tc[k] for k in ("steps_total", "batch_size", "lr", "flops_total", "wallclock_s_train",
                                                "n_train_trajectories") if k in tc} if isinstance(tc, dict) else tc)
    ls = rec.get("llm_settings") or {}
    out["llm_settings"] = {k: ls[k] for k in ("model_id", "effort_or_thinking", "max_tokens", "claude_code_version", "plan",
                                              "tools", "date") if k in ls}
    out["llm_settings"]["role"] = "evaluation session; no LLM call at inference (model origin: full record)"
    prov = rec.get("provenance") or {}
    out["provenance"] = {k: prov[k] for k in ("commit", "dirty", "seed", "config", "weights") if k in prov}
    out["evaluation"] = {"split": (rec.get("evaluation") or {}).get("split"), "test_evaluations": 1,
                         "code": "src/eval/eval_gray_scott.py", "summary": "results/gray_scott_summary.md"}
    if rec.get("nonfinite_fields"):
        out["nonfinite_note"] = "diverged: non-finite values stored as null (list in the full record)"
    out["full_record"] = f"results/eval_gray_scott/test_records.jsonl line {line}"
    return out


def make_records(res: dict, timing: dict, split: str = "test") -> list:
    from src.reference.generate_gray_scott import SPLITS
    common = {"test_case": "gray_scott_2d", "grid": N, "dt": DT, "coarsening": 1, "substeps_per_snapshot": SUB,
              "stable_horizon_threshold": metrics.STABLE_HORIZON_THRESHOLD, "vrmse_horizon_threshold": 1.0,
              "metric_definition": "Gray-Scott evaluation protocol (docs/PLAN.md), 64 x 64 = u[..., ::2, ::2] of the "
                                   "stored Exponax ETDRK4 reference (256 x 256, dt 1); one step = one snapshot = 10 "
                                   "time units; nrmse_step / vrmse_step: teacher-forced from levels 0..99 (*_t0: "
                                   "level 0); rollout: from t = 0 over 30 snapshots, mean over snapshots and the 10 "
                                   "trajectories; windows 1-5 / 6-12 / 13-30; stable_horizon: snapshots until mean "
                                   "nRMSE > 0.1; vrmse_horizon: until mean VRMSE > 1; *_100 / *_t1000: the rollout "
                                   "continued to 100 snapshots; box: A in [-0.5, 1.7], B in [-0.7, 2.2] at every "
                                   "sub-step; near_uniform: VRMSE without (trajectory, snapshot) pairs whose reference "
                                   "variance of A or B is below 1e-4; vrmse = vrmse_step",
              "wallclock_hardware": f"{timing['hardware']}, torch {timing['torch']}; {timing['reps']}; seconds per "
                                    "time unit for the whole batch; *_per_trajectory = batch-10 time / 10",
              "evaluation": {"split": split, "n_traj": 10, "test_evaluations": 1, "code": "src/eval/eval_gray_scott.py",
                             "marker": "results/eval_gray_scott/TEST_EVALUATED.json",
                             "predictions": f"data/eval_gray_scott/{split}/ (gitignored)"}}
    recs = []
    for regime, R in res.items():
        f, k = REGIMES[regime]
        T = timing["regimes"][regime]
        seed = 1000 * (list(REGIMES).index(regime) + 1) + SPLITS[split][0]
        prm = {"regime": regime, "f": f, "k": k, "d_A": D_A, "d_B": D_B}
        recs.append({"approach": 1, "variant": "1a-coarse-numpy",
                     "label": "coarse explicit Euler FD scheme (src.reference.coarse_scheme.gray_scott_step), 5-point "
                              "Laplacian, dt 1, 10 sub-steps per snapshot, NumPy float64, exact reaction term",
                     **common, "params": prm, **acc(R["1a"]), "float_precision": "float64 (NumPy, CPU)",
                     "params_total": 6, "params_nonzero": 6,
                     "params_note": "stored numbers: d_A, d_B, f, k, dx, dt (the 5-point stencil is derived from them)",
                     "flops_per_time_unit": 27 * N * N,
                     "flops_method": "analytic, 27 FLOPs per point per sub-step as implemented in gray_scott_step "
                                     "(A B^2: 2, two 5-point Laplacians: 12, A update: 7, B update: 6) x 4096 x 1 "
                                     "sub-step per time unit",
                     "peak_memory_mb": 16 * N * N * 8 / 2**20,
                     "peak_memory_method": "analytic, batch 1, float64: A, B, 2 x (4 rolled copies + Laplacian), AB^2, "
                                           "2 outputs (16 arrays of 64 x 64)",
                     "wallclock_s_per_time_unit": per_traj_wall(T["1a"]), "wallclock_note": "NumPy on CPU (no MPS backend)",
                     "build_cost": None, "training_cost": None, "llm_settings": LLM_SETTINGS,
                     "provenance": {"seed": {split: seed, "timing_ic": TIMING_IC_SEED},
                                    "config": "src/eval/eval_gray_scott.py, src/reference/coarse_scheme.py"}})
        e = T["1b"]
        recs.append({"approach": 1, "variant": "1b-fine-exponax",
                     "label": "fine reference: Exponax GrayScott ETDRK4, 256 x 256, dt 1, float64, dealiasing 1/2 "
                              "(the solver that generated the test data)",
                     **common, "params": prm, "grid": FINE_N, "dt": DT, "coarsening": None,
                     "coarsening_note": "4x finer grid than the 64 x 64 evaluation grid, same internal dt = 1",
                     "nrmse_step": 0.0, "vrmse_step": 0.0, "nrmse_step_t0": 0.0, "vrmse_step_t0": 0.0,
                     "nrmse_rollout": 0.0, "vrmse_rollout": 0.0, "stable_horizon": ROLL, "vrmse_horizon": ROLL,
                     "nrmse_t1000": 0.0, "vrmse_t1000": 0.0, "vrmse": 0.0,
                     "accuracy_note": "0 by definition: it is the reference (not re-run on the test ICs; generation "
                                      "reproducibility checked on the val split, results/eval_gray_scott/val_dry.json)",
                     "params_total": e["params_total_real_numbers"], "params_nonzero": e["params_nonzero"],
                     "params_note": f"array leaves of the Exponax stepper (ETDRK4 coefficients, wavenumbers, "
                                    f"dealiasing mask); {e['params_total_stored_elements']} stored elements, complex "
                                    "counted as 2 real numbers",
                     "flops_per_time_unit": e["flops_per_time_unit"],
                     "flops_method": "XLA cost_analysis of one jitted stepper call (dt = 1 = one time unit), batch 1, "
                                     "CPU backend (FFTs as counted by XLA)",
                     "peak_memory_mb": e["peak_memory_mb_batch1_rollout"],
                     "peak_memory_method": "XLA memory_analysis (arguments + outputs + temporaries) of the compiled "
                                           "100-time-unit rollout (10 stored outputs), batch 1",
                     "wallclock_s_per_time_unit": per_traj_wall(e["wallclock_s_per_time_unit"]),
                     "wallclock_s_per_time_unit_solve_incl_compile": e["solve_incl_compile_s_per_time_unit_batch1_100tu"],
                     "wallclock_note": f"JAX {e['jax_version']} CPU, float64, jitted vmap rollout of the stepper built as "
                                       "in src.reference.exponax_gray_scott.solve; the solve() call itself (incl. jit "
                                       "compile, 100 time units, batch 1) in *_solve_incl_compile; no MPS backend",
                     "build_cost": None, "training_cost": None, "llm_settings": LLM_SETTINGS,
                     "provenance": {"seed": {"timing_ic": TIMING_IC_SEED}, "config": "src/reference/exponax_gray_scott.py"}})
        recs[-2] = slim_record(recs[-2])
        recs[-1] = slim_record(recs[-1])
        arch_w = per_traj_wall(T["net_arch"])
        for ap in (3, 4, 5):
            key = str(ap)
            if key not in R:
                continue
            src = source_record(ap, regime)
            if ap == 3:
                net = make_net(f, k, dtype=torch.float64).float()
                wpath = "closed form, make_net(f, k) (no weight file)"
            else:
                net, p = load_trained(ap, regime)
                wpath = str(p.relative_to(ROOT)) + " (gitignored)"
            total, nz = count_params(net)
            fl = flops_per_point(net)
            spm = src.get("peak_memory_mb")
            rec = {"approach": ap, **({"variant": VARIANT_45} if ap != 3 else {}),
                   "label": src.get("label", "approach 3: weight-space programmed looped conv net (closed-form weights)"),
                   **common, "params": prm, **acc(R[key]), "float_precision": R[key]["device_dtype"],
                   "architecture": src.get("architecture"), "params_total": total, "params_nonzero": nz,
                   "flops_per_time_unit": fl["dense"] * N * N * round(1 / DT),
                   "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * N * N * round(1 / DT),
                   "flops_method": "analytic per grid point per sub-step (src.build.gray_scott_wsp.flops_per_point, "
                                   "MAC = 2, bias/ReLU/add = 1) x 4096 points x 1 sub-step per time unit; dense as "
                                   "executed by the plain module, nonzero_only structural",
                   "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                                      "inference_analytic_batch10_float32": memory_mb(net, 10, 4),
                                      "inference_mps_driver_allocated": T["net_arch_memory"],
                                      "training": ({kk: spm[kk] for kk in spm if kk.startswith("training")}
                                                   if isinstance(spm, dict) else None)},
                   "peak_memory_method": "analytic (src.build.gray_scott_wsp.memory_mb): parameters + all activations "
                                         "of one sub-step alive at once; MPS driver memory after the timing runs",
                   "wallclock_s_per_time_unit": arch_w,
                   "wallclock_s_per_time_unit_fused_kernels": per_traj_wall(T["net_arch_fused_kernels"]),
                   "wallclock_note": "plain GrayScottNet module, timed once per regime on the approach-3 net; "
                                     "approaches 4 and 5 share the architecture and dense ops, so the same timing "
                                     "applies; *_fused_kernels: the same function with src/train/hinge_mps.py",
                   "build_cost": src.get("build_cost"), "training_cost": src.get("training_cost"),
                   "llm_settings": {**LLM_SETTINGS, "model_origin": src.get("llm_settings")},
                   "provenance": {"seed": {split: seed}, "config": (src.get("provenance") or {}).get("config"),
                                  "weights": wpath, "source_record_date": src.get("date"),
                                  "source_record_commit": (src.get("provenance") or {}).get("commit")}}
            if ap == 3 and "3_float64" in R:
                rec["float64_check"] = {"device_dtype": R["3_float64"]["device_dtype"], **acc(R["3_float64"])}
            found = []
            rec = sanitize(slim_record(rec), "", found)
            if found:
                rec["nonfinite_fields"] = {"note": "non-finite values (diverged rollouts) stored as null; originals "
                                                   "listed here", "fields": found}
            recs.append(rec)
    return recs


# ---------------------------------------------------------------- commands
def slim(res: dict) -> dict:
    """Drop the per-snapshot per-trajectory lists from the JSON written to results/ (they stay in the npz)."""
    out = {}
    for regime, R in res.items():
        out[regime] = {}
        for kk, v in R.items():
            if isinstance(v, dict) and "per_trajectory" in v:
                v = {**v, "per_trajectory": {a: b for a, b in v["per_trajectory"].items()
                                             if a not in ("nrmse_per_snapshot", "vrmse_per_snapshot")}}
            out[regime][kk] = v
    return out


def save_results(split: str, res: dict, variances: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    name = "val_dry.json" if split == "val" else "test_results.json"
    (OUT / name).write_text(json.dumps(slim(res), indent=1))
    d = PRED / split
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "reference_variance.npz", **variances)
    np.savez(d / "per_snapshot_metrics.npz", **{f"{reg}__{m}__{q}": np.array(R[m]["per_trajectory"][q])
                                                 for reg, R in res.items() for m in R
                                                 if isinstance(R[m], dict) and "per_trajectory" in R[m]
                                                 for q in ("nrmse_per_snapshot", "vrmse_per_snapshot")})


def compare_with_training(res: dict) -> dict:
    """Val split: our numbers against those the training session recorded (same data, same module)."""
    out = {}
    for regime, R in res.items():
        out[regime] = {}
        b = MODELS[4] / f"{regime}_approach3_val.json"
        srcs = {"3": json.loads(b.read_text()) if b.exists() else None}
        for ap in (4, 5):
            p = MODELS[ap] / f"{regime}_summary.json"
            srcs[str(ap)] = json.loads(p.read_text())["val"] if p.exists() else None
        for kk, s in srcs.items():
            if s is None or kk not in R:
                continue
            out[regime][kk] = {q: {"ours": R[kk][q], "training_session": s[q]}
                               for q in ("nrmse_step", "vrmse_step", "vrmse_rollout", "nrmse_rollout", "vrmse_t1000",
                                         "stable_horizon", "vrmse_horizon")}
    return out


def reproduce_reference_val(n: int = 2) -> dict:
    from src.reference.exponax_gray_scott import solve
    from src.reference.generate_gray_scott import N_OUT, SUBSTEPS, T_END, make_ics
    out = {}
    for regime in REGIMES:
        f, k = REGIMES[regime]
        u, meta = load_split("val", regime)
        ab0 = make_ics(regime, "val")[:n]
        t0 = time.perf_counter()
        ref = solve(ab0, f, k, T_END, N_OUT, SUBSTEPS, batch=n)[..., ::4, ::4]
        out[regime] = {"seed": meta["seed"], "n_checked": n, "max_abs_diff_vs_stored_float32": float(np.abs(ref - u[:n]).max()),
                       "wall_s": time.perf_counter() - t0}
        log(json.dumps({"reproduce": regime, **out[regime]}))
    return out


def cmd_val_dry():
    res, variances = evaluate_all("val")
    save_results("val", res, variances)
    extra = {"comparison_with_training_session": compare_with_training(res)}
    log(json.dumps(extra))
    extra["fine_reference_reproducibility_val"] = reproduce_reference_val()
    if TIMING.exists():
        recs = make_records(res, json.loads(TIMING.read_text()), "val")
        from src.eval.records import REQUIRED
        missing = [sorted(set(REQUIRED) - set(r)) for r in recs]
        extra["records_built_not_appended"] = {"n": len(recs), "missing_required_fields": missing}
        log(f"dry run: {len(recs)} records built (not appended)")
    full = json.loads((OUT / "val_dry.json").read_text())
    full["_checks"] = extra
    (OUT / "val_dry.json").write_text(json.dumps(full, indent=1))


def cmd_test():
    if MARKER.exists():
        raise SystemExit(f"test split already evaluated ({MARKER}); refusing to run again")
    if not TIMING.exists():
        raise SystemExit("run the time command first")
    timing = json.loads(TIMING.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started"}))
    _TEST_UNLOCKED[0] = True
    res, variances = evaluate_all("test")
    save_results("test", res, variances)
    recs = make_records(res, timing, "test")
    from src.eval.records import append, git_state
    with FULL_RECORDS.open("w") as fh:
        for r in recs:
            r.setdefault("date", time.strftime("%Y-%m-%dT%H:%M:%S"))
            r["provenance"] = {**git_state(), **r.get("provenance", {})}
            fh.write(json.dumps(r) + "\n")
    for i, r in enumerate(recs, 1):
        append(compact_record(r, i))
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                  "models": {g: sorted(kk for kk in R if kk[0].isdigit()) for g, R in res.items()},
                                  "missing": {g: R["missing"] for g, R in res.items()},
                                  "records_appended": len(recs)}, indent=1))


# ---------------------------------------------------------------- summary tables
def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if x == 0:
        return "0"
    if math.isnan(x):
        return "-"
    if not math.isfinite(x):
        return "inf"
    if 1e-2 <= abs(x) < 1e3:
        return f"{x:.3g}"
    return f"{x:.{nd}e}"


def cmd_summary():
    recs = [json.loads(line) for line in RUNS.read_text().splitlines()]
    test = json.loads((OUT / "test_results.json").read_text())
    rows = [(1, "1a-coarse-numpy", "1a coarse FD (NumPy)"), (1, "1b-fine-exponax", "1b fine ETDRK4 256^2 (Exponax)"),
            (3, None, "3 WSP net (hand-built)"), (4, VARIANT_45, "4 WSP + GD"), (5, VARIANT_45, "5 random init + GD"),
            (6, "FNO", "6 FNO (trained by us)"), (6, "UNet", "6 U-Net (trained by us)")]
    hdr = ("| regime | approach | 1-step nRMSE | 1-step VRMSE | 1-step VRMSE t=0 | rollout nRMSE (1-30) | rollout VRMSE "
           "(1-30) | VRMSE 1-5 / 6-12 / 13-30 | stable hor. | VRMSE hor. | nRMSE t=1000 | VRMSE t=1000 | long: finite / "
           "in box | params all / nonzero | FLOPs / time unit | wall s / t.u. CPU b1 | MPS b1 | b10 per traj. (best) | "
           "peak mem. MB (inference b1) |")
    lines = [hdr, "|" + "---|" * 19]
    for regime in REGIMES:
        for ap, var, name in rows:
            cand = [r for r in recs if r.get("approach") == ap and r.get("test_case") == "gray_scott_2d"
                    and r.get("params", {}).get("regime") == regime
                    and ((r.get("evaluation") or {}).get("split") == "test"
                         if ap != 6 else r.get("nrmse_rollout") is not None)]
            if ap in (1, 4, 5):
                cand = [r for r in cand if r.get("variant") == var]
            if ap == 6:
                cand = [r for r in cand if r.get("label", "").startswith(var)]
            if not cand:
                lines.append(f"| {regime} | {name} | missing (no test record) |" + " |" * 16)
                continue
            r = cand[-1]
            nonfin = {d["field"] for d in (r.get("nonfinite_fields") or {}).get("fields", [])}

            def g(key, r=r, nonfin=nonfin):
                v = r.get(key)
                return float("inf") if v is None and (key in nonfin or "nonfinite_note" in r) else v
            lr = r.get("long_rollout") or {}
            n1000 = g("nrmse_t1000") if "nrmse_t1000" in r else lr.get("nrmse_t1000")
            v1000 = g("vrmse_t1000") if "vrmse_t1000" in r else lr.get("vrmse_t1000")
            fin = r.get("long_finite", lr.get("finite"))
            box = (r.get("box_rollout_100") or {}).get("inside_box")
            if var == "1b-fine-exponax":
                longcol, win = "yes (reference)", "0 / 0 / 0"
            else:
                longcol = f"{fmt(fin)} / {fmt(box) if box is not None else 'n.a.'}" if fin is not None else "-"
                win = " / ".join(fmt(g(f"vrmse_rollout_{w}")) for w in ("1_5", "6_12", "13_30"))
            w = r.get("wallclock_s_per_time_unit")
            if isinstance(w, dict):
                wc = w.get("cpu_float32_batch1") or w.get("cpu_numpy_float64_batch1") or w.get("cpu_float64_batch1")
                wm = w.get("mps_float32_batch1")
                cands = [v for kk, v in w.items() if kk.endswith("batch10_per_trajectory")]
                wb = min(cands) if cands else None
            else:
                wc, wm, wb = w, None, r.get("wallclock_s_per_time_unit_batch10_per_trajectory")
            if ap == 6 and isinstance(wc, float):
                wc = f"{wc:.2e} (JAX)"
            st = r.get("vrmse_step")
            pm = r.get("peak_memory_mb")
            if isinstance(pm, dict):
                pm = pm.get("inference_analytic_batch1_float32", pm.get("inference_xla_buffers_batch1_rollout100"))
            lines.append(f"| {regime} | {name} | {fmt(g('nrmse_step'))} | {fmt(g('vrmse_step'))} | {fmt(g('vrmse_step_t0'))} | "
                         f"{fmt(g('nrmse_rollout'))} | {fmt(g('vrmse_rollout'))} | {win} | "
                         f"{r.get('stable_horizon')} | {r.get('vrmse_horizon')} | {fmt(n1000)} | {fmt(v1000)} | "
                         f"{longcol} | {r.get('params_total')} / {r.get('params_nonzero')} | "
                         f"{fmt(r.get('flops_per_time_unit'))} | {fmt(wc)} | {fmt(wm)} | {fmt(wb)} | {fmt(pm)} |")
    # near-uniform analysis: VRMSE with and without near-uniform reference fields, nRMSE next to it
    nl = ["| regime | approach | n near-uniform at t=1000 (of 10) | VRMSE t=1000 all | VRMSE t=1000 excl. | median | "
          "nRMSE t=1000 all | nRMSE t=1000 excl. | VRMSE 1-30 all / excl. | 1-step VRMSE all / excl. / only near-uniform | "
          "1-step nRMSE only near-uniform |", "|" + "---|" * 11]
    names = {"1a": "1a coarse FD", "3": "3 WSP", "3_float64": "3 WSP float64", "4": "4 WSP + GD", "5": "5 random init"}
    for regime, R in test.items():
        for m, nm in names.items():
            if m not in R:
                continue
            x, q = R[m], R[m]["near_uniform"]
            nl.append(f"| {regime} | {nm} | {q['n_traj_excluded_t1000']} | {fmt(x['vrmse_t1000'])} | "
                      f"{fmt(q['vrmse_t1000_excl'])} | {fmt(x['vrmse_t1000_median'])} | {fmt(x['nrmse_t1000'])} | "
                      f"{fmt(q['nrmse_t1000_excl'])} | {fmt(x['vrmse_rollout'])} / {fmt(q['vrmse_rollout_excl'])} | "
                      f"{fmt(x['vrmse_step'])} / {fmt(q['vrmse_step_excl'])} / {fmt(q['vrmse_step_only_near_uniform'])} | "
                      f"{fmt(q['nrmse_step_only_near_uniform'])} |")
        for var, nm in (("FNO", "6 FNO"), ("UNet", "6 U-Net")):
            r6 = [r for r in recs if r.get("approach") == 6 and r.get("test_case") == "gray_scott_2d"
                  and r.get("params", {}).get("regime") == regime and r.get("label", "").startswith(var)]
            if r6:
                lr = r6[-1]["long_rollout"]
                nl.append(f"| {regime} | {nm} | {R['reference_variance']['n_near_uniform_at_t1000']} | "
                          f"{fmt(lr['vrmse_t1000'])} | n.a. (no saved predictions) | - | {fmt(lr['nrmse_t1000'])} | - | "
                          f"{fmt(r6[-1]['vrmse_rollout'])} / - | {fmt(r6[-1]['vrmse_step'])} / - / - | - |")
    # per-trajectory view of the regimes with near-uniform references
    tl = ["| regime | traj (IC) | var A / B t=300 | var A / B t=1000 | first near-uniform snapshot | model | "
          "VRMSE t=1000 A / B | RMSE t=1000 A / B | nRMSE t=1000 |", "|" + "---|" * 9]
    for regime, R in test.items():
        s = R["reference_variance"]
        if not any(v is not None for v in s["first_near_uniform_level"]):
            continue
        for i in range(R["n_traj"]):
            for m in ("1a", "3", "4"):
                if m not in R:
                    continue
                p = R[m]["per_trajectory"]
                va, vb = p["vrmse_t1000_A_B"][i]
                ra, rb = p["rmse_t1000_A_B"][i]
                head = (f"| {regime} | {i} ({s['ic_type'][i][:5]}) | {fmt(s['var_A_at_level']['30'][i])} / "
                        f"{fmt(s['var_B_at_level']['30'][i])} | {fmt(s['var_A_at_level']['100'][i])} / "
                        f"{fmt(s['var_B_at_level']['100'][i])} | {s['first_near_uniform_level'][i]} |") if m == "1a" \
                    else "| | | | | |"
                tl.append(f"{head} {names[m]} | {fmt(va)} / {fmt(vb)} | {fmt(ra)} / {fmt(rb)} | {fmt(p['nrmse_t1000'][i])} |")
    # reference variance per regime (all trajectories)
    vl = ["| regime | traj (IC) | var A t=0 | var B t=0 | var A t=300 | var B t=300 | var A t=1000 | var B t=1000 | "
          "min var A / B over t=10..1000 | first near-uniform snapshot |", "|" + "---|" * 10]
    for regime, R in test.items():
        s = R["reference_variance"]
        for i in range(R["n_traj"]):
            vl.append(f"| {regime} | {i} ({s['ic_type'][i][:5]}) | {fmt(s['var_A_at_level']['0'][i])} | "
                      f"{fmt(s['var_B_at_level']['0'][i])} | {fmt(s['var_A_at_level']['30'][i])} | "
                      f"{fmt(s['var_B_at_level']['30'][i])} | {fmt(s['var_A_at_level']['100'][i])} | "
                      f"{fmt(s['var_B_at_level']['100'][i])} | {fmt(s['min_var_over_levels_1_100_A'][i])} / "
                      f"{fmt(s['min_var_over_levels_1_100_B'][i])} | {s['first_near_uniform_level'][i]} |")
    text = ("## Main table\n\n" + "\n".join(lines) + "\n\n## Near-uniform references\n\n" + "\n".join(nl)
            + "\n\n## Per trajectory (regimes with near-uniform references)\n\n" + "\n".join(tl)
            + "\n\n## Reference spatial variance\n\n" + "\n".join(vl) + "\n")
    (OUT / "summary_table.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val-dry", "time", "test", "summary"])
    a = ap.parse_args()
    {"val-dry": cmd_val_dry, "time": cmd_time, "test": cmd_test, "summary": cmd_summary}[a.cmd]()


if __name__ == "__main__":
    main()
