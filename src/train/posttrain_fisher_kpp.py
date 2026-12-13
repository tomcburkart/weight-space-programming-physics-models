"""Approaches 4 and 5 for Fisher-KPP 1D (brief: briefs/posttrain_fisher_kpp.md).

Approach 4: the weight-space programmed net of approach 3 (src.build.fisher_kpp_wsp.make_net) post-trained by
gradient descent. Approach 5: the same architecture (build_model with the same hidden width) from PyTorch default
initialisation. Identical budget for both: optimizer, schedule, batch size, number of steps, learning-rate sweep
and even the sequence of sampled training batches.

Task: one-step prediction u(t) -> u(t + dt) on the 256-point grid against the fine Exponax reference
(data/fisher_kpp/{train,val}); loss MSE on the next state. The test split is never opened here.

Usage (repo root):
  uv run python -m src.train.posttrain_fisher_kpp time            # s/step per device, decides the step budget
  uv run python -m src.train.posttrain_fisher_kpp run [--pairs i,j] # LR sweep + final run, saves weights + summary
  uv run python -m src.train.posttrain_fisher_kpp inspect          # weight drift of approach 4 vs approach 3
  uv run python -m src.train.posttrain_fisher_kpp record --meta JSON  # one record per model to results/runs.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

from src.build.fisher_kpp_wsp import (DT, DX, N_STEPS, NX, FisherKPPNet, build_model, choose_intervals,
                                      count_params, flops_per_point, make_net, memory_mb)
from src.eval import metrics

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "fisher_kpp"
CONFIG = ROOT / "src" / "train" / "configs" / "posttrain_fisher_kpp.json"
MODELS = {4: ROOT / "data" / "models" / "approach4", 5: ROOT / "data" / "models" / "approach5"}
DTYPE = torch.float32


def load_cfg() -> dict:
    return json.loads(CONFIG.read_text())


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_split(split: str, nu: float, rho: float) -> np.ndarray:
    if split not in ("train", "val"):
        raise RuntimeError("this session only reads train and val (test is held out for the evaluation session)")
    with np.load(DATA / split / f"nu{float(nu)}_rho{float(rho)}.npz") as z:
        u = z["u"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    assert abs(meta["nu"] - nu) < 1e-12 and abs(meta["rho"] - rho) < 1e-12, meta
    assert u.shape[1:] == (N_STEPS + 1, NX), u.shape
    return u


def tag(nu: float, rho: float) -> str:
    return f"nu{float(nu)}_rho{float(rho)}"


def initial_net(approach: int, nu: float, rho: float, seed_init: int) -> FisherKPPNet:
    k = choose_intervals(rho, DT)
    if approach == 4:
        net = make_net(nu, rho, n_intervals=k, dtype=torch.float64)   # closed form in float64, then cast
    else:
        torch.manual_seed(seed_init)
        net = build_model(k)                                           # PyTorch default init
    return net.to(dtype=DTYPE)


def sync(dev: str):
    if dev == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------- evaluation (validation only)
@torch.no_grad()
def evaluate(net: FisherKPPNet, u: np.ndarray, dev: str) -> dict:
    """Teacher-forced one-step nRMSE at all 200 levels and the 200-step rollout from t = 0."""
    net = net.to(dev).eval()
    ut = torch.as_tensor(u, device=dev)
    n = ut.shape[0]
    chunk = 5   # trajectories per one-step batch (hidden activations of 1000 states x 502 channels x 256 points)
    step = np.concatenate([net(ut[i:i + chunk, :-1].reshape(-1, 1, NX)).reshape(-1, N_STEPS, NX).cpu().double().numpy()
                           for i in range(0, n, chunk)])
    step_per_t = metrics.nrmse_per_time(step, u[:, 1:].astype(np.float64))
    x = ut[:, 0][:, None, :]
    roll = []
    for _ in range(N_STEPS):
        x = net(x)
        roll.append(x[:, 0])
    roll = torch.stack(roll, 1).cpu().double().numpy()
    finite = bool(np.isfinite(roll).all())
    per_t = metrics.nrmse_per_time(roll, u[:, 1:].astype(np.float64))
    mean_t = per_t.mean(0)
    r = float(per_t.mean())
    return {
        "nrmse_step": float(step_per_t.mean()),
        "nrmse_step_t0": float(step_per_t[:, 0].mean()),
        "nrmse_rollout": r if math.isfinite(r) else float("inf"),
        "nrmse_rollout_t0.25": float(mean_t[49]), "nrmse_rollout_t0.5": float(mean_t[99]),
        "nrmse_rollout_t1.0": float(mean_t[199]),
        "stable_horizon": metrics.stable_horizon(np.nan_to_num(mean_t, nan=np.inf)),
        "finite": finite,
        "rollout_range": [float(np.nanmin(roll)), float(np.nanmax(roll))] if np.isfinite(roll).any() else None,
    }


# ---------------------------------------------------------------- training
def batch_indices(n_traj: int, steps: int, batch: int, seed: int):
    g = np.random.default_rng(seed)
    return g.integers(0, n_traj, (steps, batch)), g.integers(0, N_STEPS, (steps, batch))


def train(net: FisherKPPNet, u_train: torch.Tensor, lr: float, steps: int, batch: int, seed_batch: int,
          dev: str, log_every: int = 100) -> tuple[FisherKPPNet, list, float]:
    net = net.to(dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    ii, tt = batch_indices(u_train.shape[0], steps, batch, seed_batch)
    ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
    hist, acc = [], torch.zeros((), device=dev)
    sync(dev)
    t0 = time.perf_counter()
    for s in range(steps):
        x = u_train[ii[s], tt[s]][:, None, :]
        y = u_train[ii[s], tt[s] + 1][:, None, :]
        loss = torch.mean((net(x) - y) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        acc = acc + loss.detach()
        if (s + 1) % log_every == 0:
            hist.append(float(acc) / log_every)
            acc = torch.zeros((), device=dev)
    sync(dev)
    return net, hist, time.perf_counter() - t0


def train_flops_per_step(net: FisherKPPNet, batch: int) -> dict:
    fwd = flops_per_point(net)["dense"] * NX * batch
    total, _ = count_params(net)
    adam = 12 * total          # per parameter: 2 moment EMAs, bias corrections, sqrt, divide, update (approx.)
    return {"forward": fwd, "backward_est": 2 * fwd, "adam_est": adam, "total": 3 * fwd + adam,
            "method": "analytic: forward = dense FLOPs per point (src.build.fisher_kpp_wsp.flops_per_point) x 256 x "
                      "batch; backward = 2 x forward (standard estimate); Adam = 12 FLOPs per parameter"}


# ---------------------------------------------------------------- commands
def cmd_time(n: int):
    cfg = load_cfg()
    out = []
    for dev in (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]:
        for rho in (1.0, 10.0):
            u = torch.rand(50, N_STEPS + 1, NX, device=dev)
            net = initial_net(4, 1e-3, rho, 0)
            train(copy.deepcopy(net), u, 1e-4, 20, cfg["batch_size"], 0, dev)       # warm-up
            _, _, w = train(net, u, 1e-4, n, cfg["batch_size"], 0, dev)
            out.append({"device": dev, "rho": rho, "hidden": net.conv1.out_channels, "s_per_step": w / n,
                        "est_min_per_10k": w / n * 1e4 / 60})
    print(json.dumps(out, indent=1))


def cmd_run(pair_ids: list[int]):
    cfg = load_cfg()
    dev = device()
    steps_sweep, steps_final, batch = cfg["sweep_steps"], cfg["final_steps"], cfg["batch_size"]
    for pi in pair_ids:
        nu, rho = cfg["pairs"][pi]
        t_pair = time.perf_counter()
        u_train = torch.as_tensor(load_split("train", nu, rho), device=dev)
        u_val = load_split("val", nu, rho)
        base = {}
        for name, dt in [("float32", torch.float32), ("float64", torch.float64)]:
            n3 = make_net(nu, rho, dtype=torch.float64).to(dt)
            base[name] = evaluate(n3, u_val.astype(np.float64) if dt == torch.float64 else u_val,
                                  "cpu" if dt == torch.float64 else dev)
        print(json.dumps({"pair": [nu, rho], "approach3_untrained_val": {k: base[k]["nrmse_rollout"] for k in base},
                          "step": base["float32"]["nrmse_step"]}), flush=True)
        for ap in cfg["approaches"]:
            init = initial_net(ap, nu, rho, cfg["seed_init_approach5"])
            sweep, wall_sweep = [], 0.0
            for lr in cfg["lr_grid"]:
                net, hist, w = train(copy.deepcopy(init), u_train, lr, steps_sweep, batch, cfg["seed_batch"], dev)
                ev = evaluate(net, u_val, dev)
                wall_sweep += w
                sweep.append({"lr": lr, "steps": steps_sweep, "wall_s": w, "final_loss": hist[-1], "val": ev})
                print(json.dumps({"approach": ap, "pair": [nu, rho], "lr": lr, "loss": hist[-1],
                                  "val_step": ev["nrmse_step"], "val_rollout": ev["nrmse_rollout"]}), flush=True)
            best = min(sweep, key=lambda s: s["val"]["nrmse_rollout"])
            lr = best["lr"]
            net, hist, wall_final = train(copy.deepcopy(init), u_train, lr, steps_final, batch, cfg["seed_batch"], dev)
            val = evaluate(net, u_val, dev)
            out_dir = MODELS[ap]
            out_dir.mkdir(parents=True, exist_ok=True)
            wpath = out_dir / f"{tag(nu, rho)}.pt"
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, wpath)
            total, nonzero = count_params(net)
            summary = {
                "approach": ap, "nu": nu, "rho": rho, "hidden": net.conv1.out_channels,
                "n_intervals": net.conv1.out_channels - 2, "device": dev, "dtype": "float32",
                "weights": str(wpath.relative_to(ROOT)), "config": str(CONFIG.relative_to(ROOT)),
                "seed_init": cfg["seed_init_approach5"] if ap == 5 else None,
                "init": "src.build.fisher_kpp_wsp.make_net (closed form, cast to float32)" if ap == 4
                        else f"build_model(K) PyTorch default init, torch.manual_seed({cfg['seed_init_approach5']})",
                "seed_batch": cfg["seed_batch"], "batch_size": batch, "lr": lr,
                "steps_sweep_total": steps_sweep * len(cfg["lr_grid"]), "steps_final": steps_final,
                "wall_sweep_s": wall_sweep, "wall_final_s": wall_final,
                "sweep": sweep, "loss_history_every100": hist, "val": val,
                "approach3_untrained_val": base,
                "params_total": total, "params_nonzero": nonzero,
                "n_train_trajectories": int(u_train.shape[0]),
                "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                "mps_driver_allocated_mb": torch.mps.driver_allocated_memory() / 2**20 if dev == "mps" else None,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            (out_dir / f"{tag(nu, rho)}_summary.json").write_text(json.dumps(summary, indent=1))
            print(json.dumps({"approach": ap, "pair": [nu, rho], "lr": lr, "final_loss": hist[-1],
                              "wall_final_s": round(wall_final, 1), "val_step": val["nrmse_step"],
                              "val_rollout": val["nrmse_rollout"], "stable_horizon": val["stable_horizon"],
                              "range": val["rollout_range"]}), flush=True)
        print(json.dumps({"pair": [nu, rho], "pair_wall_s": time.perf_counter() - t_pair}), flush=True)


def load_trained(ap: int, nu: float, rho: float) -> FisherKPPNet:
    net = build_model(choose_intervals(rho, DT)).to(DTYPE)
    net.load_state_dict(torch.load(MODELS[ap] / f"{tag(nu, rho)}.pt"))
    return net


@torch.no_grad()
def drift(nu: float, rho: float) -> dict:
    """Relative change of each functional weight group of approach 4 against the hand-built approach 3."""
    a = make_net(nu, rho, dtype=torch.float64)
    b = load_trained(4, nu, rho).double()
    rel = lambda x, y: float(torch.linalg.norm(y - x) / torch.linalg.norm(x)) if torch.linalg.norm(x) > 0 \
        else float(torch.linalg.norm(y - x))
    w1a, w1b = a.conv1.weight[:, 0], b.conv1.weight[:, 0]
    b1a, b1b = a.conv1.bias, b.conv1.bias
    w2a, w2b = a.conv2.weight[0, :, 0], b.conv2.weight[0, :, 0]
    r, aa = nu * DT / DX**2, DT * rho
    # effective linear stencil of the two linear channels: w2_0 * k0 (z > 0) and w2_1 * k1 (z < 0), plus identity
    e0 = (w2b[0] * w1b[0]).numpy() + np.array([0, 1, 0])
    e1 = (w2b[1] * w1b[1]).numpy() + np.array([0, 1, 0])
    exact = np.array([r, 1 - 2 * r + aa, r])
    # hinge breakpoints implied by trained weights: relu(w_c u + b) switches at u = -b / w_c (centre tap)
    wc = w1b[2:, 1]
    bp_a = -b1a[2:] / w1a[2:, 1]
    bp_b = -b1b[2:] / wc
    # effective pointwise reaction on constant states u = c (diffusion contributes sum(taps) - (1 - 2r) ... exactly 0
    # for the exact stencil): R(c) = net(c) - c, compared with dt rho c (1 - c)
    c = torch.linspace(0, 1, 1001, dtype=torch.float64)
    xc = c[:, None, None].expand(-1, 1, NX).contiguous()
    Ra = (a(xc) - xc)[:, 0, 0]
    Rb = (b(xc) - xc)[:, 0, 0]
    Rex = aa * c * (1 - c)
    # fit-free stencil-shape check on a smooth wave: compare the trained net's linear response with Laplacian
    return {
        "nu": nu, "rho": rho,
        "rel_change": {
            "all_params": rel(torch.cat([p.flatten() for p in a.parameters()]),
                              torch.cat([p.flatten() for p in b.parameters()])),
            "conv1_linear_kernels_ch0_ch1": rel(w1a[:2], w1b[:2]),
            "conv1_hinge_kernels": rel(w1a[2:], w1b[2:]),
            "conv1_hinge_biases": rel(b1a[2:], b1b[2:]),
            "conv2_linear_weights": rel(w2a[:2], w2b[:2]),
            "conv2_hinge_weights": rel(w2a[2:], w2b[2:]),
            "conv2_bias_abs_change": float(b.conv2.bias - a.conv2.bias),
        },
        "stencil": {
            "exact_[r,1-2r+dt*rho,r]": exact.tolist(),
            "trained_ch0_effective": e0.tolist(), "trained_ch1_effective": e1.tolist(),
            "trained_ch0_rel_err": float(np.linalg.norm(e0 - exact) / np.linalg.norm(exact)),
            "trained_ch0_raw_kernel": w1b[0].tolist(), "handbuilt_ch0_raw_kernel": w1a[0].tolist(),
            "ch0_left_right_symmetry": float(abs(w1b[0, 0] - w1b[0, 2]) / abs(w1a[0, 0])),
            "conv2_ch0_ch1": w2b[:2].tolist(),
        },
        "hinges": {
            "centre_tap_mean_minus_1": float((wc - 1).mean()), "centre_tap_max_abs_dev": float((wc - 1).abs().max()),
            "off_centre_taps_max_abs": float(w1b[2:, [0, 2]].abs().max()),
            "off_centre_taps_mean_abs": float(w1b[2:, [0, 2]].abs().mean()),
            "breakpoint_shift_max_abs": float((bp_b - bp_a).abs().max()),
            "breakpoint_shift_mean_abs": float((bp_b - bp_a).abs().mean()),
            "breakpoints_still_sorted": bool(torch.all(torch.diff(bp_b) > 0)),
            "conv2_hinge_weight_handbuilt_mean": float(w2a[2:].mean()),
            "conv2_hinge_weight_trained_mean": float(w2b[2:].mean()),
            "conv2_hinge_weight_trained_std": float(w2b[2:].std()),
            "n_hinge_weights_sign_flipped": int((torch.sign(w2b[2:]) != torch.sign(w2a[2:])).sum()),
        },
        "reaction_on_constant_states": {
            "max_abs_exact": float(Rex.abs().max()),
            "approach3_max_abs_err": float((Ra - Rex).abs().max()),
            "approach4_max_abs_err": float((Rb - Rex).abs().max()),
            "approach4_rel_err": float(torch.linalg.norm(Rb - Rex) / torch.linalg.norm(Rex)),
        },
    }


def cmd_inspect():
    cfg = load_cfg()
    out = [drift(nu, rho) for nu, rho in cfg["pairs"]]
    print(json.dumps(out, indent=1))
    return out


def timing(net: FisherKPPNet, dev: str, batch: int, reps: int = 5) -> float:
    net = copy.deepcopy(net).to(dev, DTYPE).eval()
    u0 = torch.rand(batch, 1, NX, dtype=DTYPE, device=dev)
    best = float("inf")
    with torch.no_grad():
        for rep in range(reps + 1):
            u = u0
            sync(dev)
            t0 = time.perf_counter()
            for _ in range(N_STEPS):
                u = net(u)
            sync(dev)
            if rep > 0:
                best = min(best, time.perf_counter() - t0)
    return best / (N_STEPS * DT)


def cmd_record(meta: dict):
    from src.eval.records import append, hardware

    cfg = load_cfg()
    drifts = {(d["nu"], d["rho"]): d for d in cmd_inspect()}
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for nu, rho in cfg["pairs"]:
        for ap in cfg["approaches"]:
            s = json.loads((MODELS[ap] / f"{tag(nu, rho)}_summary.json").read_text())
            net = load_trained(ap, nu, rho)
            total, nonzero = count_params(net)
            fl = flops_per_point(net)
            tf = train_flops_per_step(net, cfg["batch_size"])
            steps_total = s["steps_sweep_total"] + s["steps_final"]
            wall = {f"{d}_float32_batch{b}": timing(net, d, b) for d in devs for b in (1, 64)}
            v = s["val"]
            rec = {
                "approach": ap,
                "label": ("approach 3 (weight-space programmed) post-trained by gradient descent" if ap == 4
                          else "approach 3's architecture trained from PyTorch default random init"),
                "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho},
                "grid": NX, "dt": DT, "coarsening": 1,
                "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                "note": "test-set nrmse_step / nrmse_rollout / stable_horizon left to the evaluation session "
                        "(briefs/eval_fisher_kpp.md); val_* fields are on the validation split (seed 1, 100 traj.)",
                "val_nrmse_step": v["nrmse_step"], "val_nrmse_step_t0": v["nrmse_step_t0"],
                "val_nrmse_rollout": v["nrmse_rollout"],
                "val_nrmse_rollout_t0.25": v["nrmse_rollout_t0.25"], "val_nrmse_rollout_t0.5": v["nrmse_rollout_t0.5"],
                "val_nrmse_rollout_t1.0": v["nrmse_rollout_t1.0"], "val_stable_horizon": v["stable_horizon"],
                "val_rollout_finite": v["finite"], "val_rollout_range": v["rollout_range"],
                "val_metric_definition": "nrmse_step: teacher-forced one-step nRMSE averaged over all 200 levels "
                                         "(val_nrmse_step_t0: first step only); nrmse_rollout: 200-step rollout from "
                                         "t = 0, mean over trajectories and steps (src/eval/metrics.py)",
                "approach3_untrained_val": {k: {kk: s["approach3_untrained_val"][k][kk]
                                                for kk in ("nrmse_step", "nrmse_step_t0", "nrmse_rollout",
                                                           "nrmse_rollout_t1.0", "stable_horizon")}
                                            for k in ("float32", "float64")},
                "architecture": f"u + Conv1d({s['hidden']},1,1)(ReLU(Conv1d(1,{s['hidden']},3,circular)(u)))",
                "init": s["init"],
                "lr_sweep": [{"lr": x["lr"], "steps": x["steps"], "val_nrmse_step": x["val"]["nrmse_step"],
                              "val_nrmse_rollout": x["val"]["nrmse_rollout"]} for x in s["sweep"]],
                "lr_chosen": s["lr"],
                "params_total": total, "params_nonzero": nonzero,
                "flops_per_time_unit": fl["dense"] * NX * round(1 / DT),
                "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * NX * round(1 / DT),
                "flops_method": "analytic per grid point per step (src.build.fisher_kpp_wsp.flops_per_point) x 256 "
                                "points x 200 steps; same architecture as approach 3",
                "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                                   "training_process_max_rss": s["max_rss_mb"],
                                   "training_mps_driver_allocated": s["mps_driver_allocated_mb"],
                                   "note": "inference analytic as in approach 3; training: max RSS of the whole "
                                           "training process (all 8 models in one process, data on device)"},
                "wallclock_s_per_time_unit": wall,
                "wallclock_hardware": hardware() + f", torch {torch.__version__}; best of 5 after warm-up, "
                                                    "200 steps = 1 time unit",
                "build_cost": None,
                "training_cost": {
                    "steps_total": steps_total, "steps_lr_sweep": s["steps_sweep_total"],
                    "steps_final": s["steps_final"], "batch_size": s["batch_size"],
                    "lr_sweep": f"{len(cfg['lr_grid'])} x {cfg['sweep_steps']} steps, lr in {cfg['lr_grid']}",
                    "optimizer": cfg["optimizer"], "schedule": cfg["schedule"], "loss": cfg["loss"],
                    "sampling": cfg["sampling"],
                    "flops_per_step": tf["total"], "flops_total": tf["total"] * steps_total,
                    "flops_method": tf["method"],
                    "wallclock_s_final": s["wall_final_s"], "wallclock_s_sweep": s["wall_sweep_s"],
                    "wallclock_s_total": s["wall_final_s"] + s["wall_sweep_s"],
                    "device": f"{s['device']} ({hardware()})", "dtype": "float32",
                    "n_train_trajectories": s["n_train_trajectories"],
                    "n_train_windows": s["n_train_trajectories"] * N_STEPS,
                    "budget_rule": "identical for approaches 4 and 5 (same steps incl. sweep, batch, optimizer, "
                                   "schedule, LR grid and batch sequence)",
                    "loss_history_every100_final": s["loss_history_every100"],
                },
                "llm_settings": meta.get("llm_settings"),
                "provenance": {"seed": {"init": s["seed_init"], "batch": s["seed_batch"]},
                               "config": s["config"], "weights": s["weights"] + " (gitignored)",
                               "script": "src/train/posttrain_fisher_kpp.py"},
            }
            if ap == 4:
                rec["weight_drift_vs_approach3"] = drifts[(nu, rho)]
            append(rec)
            print(json.dumps({"appended": [ap, nu, rho]}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--n", type=int, default=300)
    r = sub.add_parser("run")
    r.add_argument("--pairs", default="0,1,2,3")
    sub.add_parser("inspect")
    rc = sub.add_parser("record")
    rc.add_argument("--meta", default="{}")
    a = ap.parse_args()
    if a.cmd == "time":
        cmd_time(a.n)
    elif a.cmd == "run":
        cmd_run([int(x) for x in a.pairs.split(",")])
    elif a.cmd == "inspect":
        cmd_inspect()
    else:
        cmd_record(json.loads(a.meta))


if __name__ == "__main__":
    main()
