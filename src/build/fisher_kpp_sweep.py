"""Phase 5 A: size-versus-accuracy sweep of the hand-built Fisher-KPP network (approach 3), no training.

Same architecture and closed-form writer as src.build.fisher_kpp_wsp (u^2 by K hinges on [0, 1]); only the
number of intervals K varies. Per (nu, rho, K): parameters, analytic FLOPs, per-step error against the NumPy
coarse scheme on phase 1's verification states, 200-step rollout error against the coarse rollout on own ICs
(seeds >= 30000), stability and range, and the analytic bounds:

    per step (pointwise):  e_K = dt rho h^2 / 4,  h = 1 / K
    rollout (pointwise):   e_K (L^N - 1) / (L - 1),  L = 1 + dt rho  (sup-norm Lipschitz constant of the
                           coarse step on [0, 1]; loose, the error is one-signed and fronts saturate)

Weights: closed form, make_net(nu, rho, n_intervals=K); state_dicts also saved under data/models/approach3_sweep/
(written only, never read here). Never opens data/ for reading.

Usage:  scripts/run_limited.sh uv run python -m src.build.fisher_kpp_sweep [--record --build-meta JSON]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.build.fisher_kpp_wsp import (DT, DX, HI, LO, N_STEPS, NX, PAIRS, TOL, choose_intervals, count_params,
                                      flops_per_point, make_net, memory_mb, net_rollout, verification_states)
from src.eval.metrics import nrmse, nrmse_per_time
from src.reference.coarse_scheme import fisher_kpp_rollout, fisher_kpp_step

ROOT = Path(__file__).resolve().parents[2]
K_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
ROLL_SEED, N_ROLL = 30000, 64
OUT_DETAIL = ROOT / "results" / "phase5" / "A_size_sweep.jsonl"
OUT_FIG = ROOT / "results" / "phase5" / "size_vs_error_vs_coarse.png"
WEIGHTS = ROOT / "data" / "models" / "approach3_sweep"


def k_values(rho: float) -> list[int]:
    k1 = choose_intervals(rho, DT)                       # phase 1 K (1e-6 per-step rule)
    return [k for k in K_GRID if k < k1] + [k1, 2 * k1]


def rollout_ics() -> np.ndarray:
    from src.reference.generate_fisher_kpp import initial_conditions  # own seeds only
    return np.asarray(initial_conditions(ROLL_SEED, N_ROLL), dtype=np.float64)[:, ::4]


@torch.no_grad()
def timing(net, batch: int = 64, reps: int = 3) -> float:
    net = net.float()
    u0 = torch.rand(batch, 1, NX)
    best = float("inf")
    for rep in range(reps + 1):
        t0 = time.perf_counter()
        u = u0
        for _ in range(N_STEPS):
            u = net(u)
        if rep:
            best = min(best, time.perf_counter() - t0)
    return best / (N_STEPS * DT)


@torch.no_grad()
def sweep_pair(nu: float, rho: float, u_roll: np.ndarray) -> list[dict]:
    _, _, states = verification_states(nu, rho)
    target = fisher_kpp_step(states, nu, rho, DX, DT)
    rms_min = float(np.sqrt(np.mean(target**2, axis=-1)).min())
    ref = fisher_kpp_rollout(u_roll, nu, rho, DX, DT, N_STEPS)
    ref_rms_min = float(np.sqrt(np.mean(ref[:, 1:] ** 2, axis=-1)).min())
    lip = 1.0 + DT * rho
    rows = []
    for k in k_values(rho):
        h = (HI - LO) / k
        e = DT * rho * h**2 / 4
        row = {"nu": nu, "rho": rho, "n_intervals": k, "n_breakpoints": k + 1, "hidden": k + 2, "h": h,
               "phase1_k": choose_intervals(rho, DT),
               "bound_step_abs": e, "bound_step_nrmse": e / rms_min, "rms_target_min": rms_min,
               "bound_rollout_abs": e * (lip**N_STEPS - 1) / (lip - 1),
               "rollout_ref_rms_min": ref_rms_min}
        row["bound_rollout_nrmse"] = row["bound_rollout_abs"] / ref_rms_min
        for name, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
            net = make_net(nu, rho, n_intervals=k, dtype=dtype)
            xs = torch.as_tensor(states, dtype=dtype)[:, None, :]
            pred = torch.cat([net(c) for c in xs.split(512)])[:, 0, :].double().numpy()  # chunked: bounded memory
            per = nrmse_per_time(pred[:, None, :], target[:, None, :])[:, 0]
            roll = net_rollout(net, u_roll, N_STEPS, dtype)
            per_t = nrmse_per_time(roll[:, 1:], ref[:, 1:])
            finite = bool(np.isfinite(roll).all())
            in_range = bool(finite and roll.min() >= LO - 1e-12 and roll.max() <= HI + 1e-12)
            # stable horizon: steps until any trajectory leaves [lo - 1e-6, hi + 1e-6] or turns non-finite
            bad = ~np.isfinite(roll[:, 1:]).all(-1) | (roll[:, 1:].min(-1) < LO - 1e-6) | (roll[:, 1:].max(-1) > HI + 1e-6)
            bad_any = bad.any(0)
            row[name] = {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
                         "abs_step_err_max": float(np.abs(pred - target).max()),
                         "nrmse_rollout": nrmse(roll[:, 1:], ref[:, 1:]),
                         "nrmse_rollout_final_step": float(per_t[:, -1].mean()),
                         "abs_rollout_err_max": float(np.abs(roll - ref).max()),
                         "rollout_min": float(roll.min()), "rollout_max": float(roll.max()),
                         "finite": finite, "in_range": in_range,
                         "stable_horizon": int(np.argmax(bad_any)) if bad_any.any() else N_STEPS}
        net = make_net(nu, rho, n_intervals=k)
        total, nonzero = count_params(net)
        fl = flops_per_point(net)
        row.update({"params_total": total, "params_nonzero": nonzero, "flops_per_point_step": fl,
                    "flops_per_time_unit": fl["dense"] * NX * round(1 / DT),
                    "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * NX * round(1 / DT),
                    "peak_memory_mb": memory_mb(net, 1, 4),
                    "wallclock_s_per_time_unit_cpu_float32_batch64": timing(make_net(nu, rho, n_intervals=k)),
                    "meets_1e-6": bool(row["float64"]["nrmse_step_max"] < TOL and row["float64"]["in_range"])})
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), WEIGHTS / f"fisher_kpp_nu{nu:g}_rho{rho:g}_K{k}.pt")
        rows.append(row)
        print(json.dumps({key: row[key] for key in ("nu", "rho", "n_intervals", "params_total")}
                         | {"step_max": row["float64"]["nrmse_step_max"], "bound": row["bound_step_nrmse"],
                            "roll": row["float64"]["nrmse_rollout"], "in_range": row["float64"]["in_range"]}),
              flush=True)
    return rows


def figure(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for i, (nu, rho) in enumerate(PAIRS):
        rs = [r for r in rows if r["nu"] == nu and r["rho"] == rho]
        p = [r["params_total"] for r in rs]
        c = f"C{i}"
        lab = f"nu={nu:g}, rho={rho:g}"
        axes[0].loglog(p, [r["float64"]["nrmse_step_max"] for r in rs], "o-", color=c, ms=3, label=lab)
        axes[0].loglog(p, [r["bound_step_nrmse"] for r in rs], "--", color=c, lw=0.8)
        axes[1].loglog(p, [r["float64"]["nrmse_rollout"] for r in rs], "o-", color=c, ms=3, label=lab)
        k1 = [r for r in rs if r["n_intervals"] == r["phase1_k"]][0]
        axes[0].plot(k1["params_total"], k1["float64"]["nrmse_step_max"], "s", mfc="none", color=c, ms=8)
    axes[0].axhline(TOL, color="0.5", lw=0.8, ls=":")
    axes[0].set(xlabel="parameters (all stored numbers)", ylabel="per-step nRMSE vs coarse scheme (max)",
                title="Per step (dashed: analytic bound; square: phase 1 K)")
    axes[1].set(xlabel="parameters (all stored numbers)", ylabel="200-step rollout nRMSE vs coarse scheme",
                title="Rollout, 64 own ICs (seed 30000)")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="append one record per (pair, K) to results/runs.jsonl")
    ap.add_argument("--build-meta", default="{}", help="JSON with build_cost to store")
    ap.add_argument("--records-only", action="store_true", help="write records from the saved detail file")
    args = ap.parse_args()
    meta = json.loads(args.build_meta)
    if args.records_only:
        rows = [json.loads(line) for line in OUT_DETAIL.read_text().splitlines() if line]
    else:
        torch.set_num_threads(2)
        u_roll = rollout_ics()
        rows = [row for nu, rho in PAIRS for row in sweep_pair(nu, rho, u_roll)]
        OUT_DETAIL.parent.mkdir(parents=True, exist_ok=True)
        OUT_DETAIL.write_text("".join(json.dumps(r) + "\n" for r in rows))
        figure(rows)
    if not args.record:
        return
    from src.eval.records import append, hardware
    for r in rows:
        f64, f32 = r["float64"], r["float32"]
        append({
            "approach": 3, "variant": "k-sweep", "phase": 5, "test_case": "fisher_kpp_1d",
            "params": {"nu": r["nu"], "rho": r["rho"]}, "grid": NX, "dt": DT, "coarsening": 1,
            "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
            "note": "test fields (vs fine reference) left to the phase 5 evaluation session",
            "nrmse_step_vs_coarse": f64["nrmse_step_mean"], "nrmse_step_vs_coarse_max": f64["nrmse_step_max"],
            "nrmse_rollout_vs_coarse": f64["nrmse_rollout"],
            "nrmse_step_vs_coarse_float32": f32["nrmse_step_mean"],
            "nrmse_step_vs_coarse_max_float32": f32["nrmse_step_max"],
            "nrmse_rollout_vs_coarse_float32": f32["nrmse_rollout"],
            "stable_horizon_vs_coarse": f64["stable_horizon"],
            "in_range_float64": f64["in_range"], "meets_1e-6_per_step": r["meets_1e-6"],
            "float_precision": "float64 (headline fields); float32 in *_float32 fields",
            "approximation": {"function": "u^2", "range": [LO, HI], "n_intervals": r["n_intervals"],
                              "n_breakpoints": r["n_breakpoints"], "n_relu_hinges": r["n_intervals"],
                              "spacing": r["h"], "phase1_n_intervals": r["phase1_k"],
                              "bound_step_abs": r["bound_step_abs"], "bound_step_nrmse": r["bound_step_nrmse"],
                              "bound_rollout_abs": r["bound_rollout_abs"],
                              "bound_rollout_nrmse": r["bound_rollout_nrmse"]},
            "architecture": f"u + Conv1d({r['hidden']},1,1)(ReLU(Conv1d(1,{r['hidden']},3,circular)(u)))",
            "params_total": r["params_total"], "params_nonzero": r["params_nonzero"],
            "flops_per_time_unit": r["flops_per_time_unit"],
            "flops_per_time_unit_nonzero_only": r["flops_per_time_unit_nonzero_only"],
            "flops_method": "analytic per grid point per step (MAC = 2, bias/ReLU/residual add = 1) x 256 x 200; "
                            "dense = as executed, nonzero_only = structural",
            "peak_memory_mb": r["peak_memory_mb"],
            "peak_memory_method": "analytic, inference, batch 1, float32 (as phase 1)",
            "wallclock_s_per_time_unit": {"cpu_float32_batch64": r["wallclock_s_per_time_unit_cpu_float32_batch64"]},
            "wallclock_hardware": hardware() + f", torch {torch.__version__}, 2 threads; best of 3 after warm-up",
            "build_cost": meta.get("build_cost"), "training_cost": None, "llm_settings": meta.get("llm_settings"),
            "provenance": {"seed": {"verification_ic": 1000, "uniform": 1001, "rollout_ic": ROLL_SEED},
                           "config": "src/build/fisher_kpp_sweep.py",
                           "weights": f"make_net(nu, rho, n_intervals={r['n_intervals']}); state_dict in "
                                      f"data/models/approach3_sweep/fisher_kpp_nu{r['nu']:g}_rho{r['rho']:g}"
                                      f"_K{r['n_intervals']}.pt"},
        })


if __name__ == "__main__":
    main()
