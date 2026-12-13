"""Phase 3 training: approaches 4 and 5 at 2x, 4x and 8x coarsening (brief: briefs/phase3_posttrain_coarsening.md).

Same recipes and budgets as phases 1 and 2, now on the coarse networks of the phase 3 builds
(src/build/coarsening_wsp.py):

- Fisher-KPP 1D (variant "v2-rollout"): recipe of src/train/posttrain_fisher_kpp_v2.py (config
  src/train/configs/posttrain_fisher_kpp_v2.json, loaded unchanged): rollout loss with curriculum m = 1 -> 5 -> 20,
  LR sweep {1e-3, 1e-4, 1e-5, 1e-6} x 1,000 steps, one 1,000-step readout-LR check, 10,000 final steps (15,000 in
  total), batch 32, selection on the validation rollout to t = 1 every 500 steps including step 0. Grid 256 / k,
  dt = 0.005 k, data u[:, ::k, ::k] (levels and points), 200 / k steps per trajectory (>= 25 >= 20 = max m, so m
  needs no cap).
- Gray-Scott 2D, grid-and-time (variant "gs-rollout"): recipe of src/train/posttrain_gray_scott.py (config
  src/train/configs/posttrain_gray_scott.json, loaded unchanged): rollout loss m = 1 -> 2 -> 4 snapshots, LR sweep
  4 x 500 steps, 3,000 final steps (5,000 in total), batch 8, selection on the 30-snapshot validation VRMSE including
  step 0. Grid 64 / k, dt = 2, 5, 10 (5, 2, 1 sub-steps per snapshot), data u[..., ::2k, ::2k], box A, B in [-2, 3].
- Gray-Scott 2D, grid-only (variant "gs-rollout-grid-only"): as above with dt = 1, 10 sub-steps per snapshot and the
  grid-only networks.

Approach 4 starts from the hand-built network (float64 closed form cast to float32); approach 5 is the same
architecture with PyTorch's default init after torch.manual_seed(0). Same steps, batch, data order, LR grid and
selection for 4 and 5 at every (case, k). The phase 1 / 2 training functions are reused as they are; their module
constants (grid size, steps per trajectory, sub-steps per snapshot, box) are set to the coarse values for the
duration of a run (context manager "patched"). The test splits are never opened (loaders refuse them).

Usage (repo root):
  uv run python -m src.train.posttrain_coarsening time [--cases fk,gt,go] [--ks 2,4,8]
  uv run python -m src.train.posttrain_coarsening run --case fk|gt|go --ks 2,4,8 [--only pair-or-regime,...]
  uv run python -m src.train.posttrain_coarsening record --case fk|gt|go --ks 2,4,8 [--meta JSON]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

from src.build import coarsening_wsp as cw
from src.build import fisher_kpp_wsp as fkw
from src.build import gray_scott_wsp as gsw
from src.eval import metrics
from src.train import posttrain_fisher_kpp as v1
from src.train import posttrain_fisher_kpp_v2 as v2
from src.train import posttrain_gray_scott as pg
from src.train import hinge_mps_split
from src.train.hinge_mps_split import self_test

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src" / "train" / "configs" / "posttrain_coarsening.json"
DETAIL = ROOT / "results" / "coarsening" / "phase3_posttrain.jsonl"
MODELS = {4: ROOT / "data" / "models" / "approach4_coarse", 5: ROOT / "data" / "models" / "approach5_coarse"}
CASES = {"fk": "fisher_kpp", "gt": "gray_scott", "go": "gray_scott"}
DTYPE = torch.float32


DRY = False


def load_cfg(case: str) -> dict:
    """Base recipe config of phase 1 / 2 (unchanged) overlaid with this session's per-case settings."""
    top = json.loads(CONFIG.read_text())
    sec = top[case]
    cfg = json.loads((ROOT / sec["base_config"]).read_text())
    cfg.update({k: v for k, v in sec.items() if k != "base_config"})
    cfg["config_files"] = [str(CONFIG.relative_to(ROOT)), sec["base_config"]]
    if DRY:      # pipeline dry run: tiny step counts, weights to a scratch directory (never recorded)
        cfg.update(sweep_steps=20, final_steps=40, eval_every=20, eval_every_sweep=10, eval_every_final=20,
                   lr_grid=cfg["lr_grid"][:2])
        if "readout_check" in cfg:
            cfg["readout_check"] = dict(cfg["readout_check"], steps=20)
    return cfg


@contextlib.contextmanager
def patched(mod, **vals):
    old = {k: getattr(mod, k) for k in vals}
    for k, v in vals.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def model_dir(ap: int, case: str, k: int) -> Path:
    name = {"fk": f"fisher_kpp_k{k}", "gt": f"gray_scott_k{k}", "go": f"gray_scott_k{k}_gridonly"}[case]
    return MODELS[ap] / name


def relpath(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}"


def mps_mb() -> float:
    return torch.mps.driver_allocated_memory() / 2**20


def max_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


# ================================================================ Fisher-KPP
def fk_data(split: str, nu: float, rho: float, k: int) -> np.ndarray:
    if split not in ("train", "val"):
        raise RuntimeError("this session only reads train and val (test is held out for the evaluation session)")
    with np.load(v1.DATA / split / f"nu{float(nu)}_rho{float(rho)}.npz") as z:
        u = z["u"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    assert abs(meta["nu"] - nu) < 1e-12 and abs(meta["rho"] - rho) < 1e-12, meta
    assert u.shape[1:] == (201, 256), u.shape
    s = cw.fk_setup(k)
    u = np.ascontiguousarray(u[:, ::k, ::k])
    assert u.shape[1:] == (s["n_steps"] + 1, s["grid"]), u.shape
    return u


def fk_initial(ap: int, nu: float, rho: float, k: int, seed: int) -> fkw.FisherKPPNet:
    if ap == 4:
        net = cw.make_fisher_kpp_net(nu, rho, k, dtype=torch.float64)      # closed form in float64, then cast
    else:
        torch.manual_seed(seed)
        net = fkw.build_model(cw.fk_intervals(rho, k))                     # PyTorch default init, same width
    return net.to(DTYPE)


def fk_load(ap: int, nu: float, rho: float, k: int) -> fkw.FisherKPPNet:
    net = fkw.build_model(cw.fk_intervals(rho, k)).to(DTYPE)
    net.load_state_dict(torch.load(model_dir(ap, "fk", k) / f"{v1.tag(nu, rho)}.pt"))
    return net


@contextlib.contextmanager
def fk_ctx(k: int):
    s = cw.fk_setup(k)
    with patched(v1, N_STEPS=s["n_steps"], NX=s["grid"]), patched(v2, N_STEPS=s["n_steps"], NX=s["grid"]):
        yield s


@torch.no_grad()
def fk_evaluate(net, u: np.ndarray, dev: str, s: dict) -> dict:
    """v1.evaluate at the coarse grid: teacher-forced one-step nRMSE at all levels, rollout from t = 0 to t = 1."""
    n_steps, nx, dt = s["n_steps"], s["grid"], s["dt"]
    net = net.to(dev).eval()
    ut = torch.as_tensor(u, device=dev)
    n, chunk = ut.shape[0], 5
    step = np.concatenate([net(ut[i:i + chunk, :-1].reshape(-1, 1, nx)).reshape(-1, n_steps, nx).cpu().double().numpy()
                           for i in range(0, n, chunk)])
    ref = u[:, 1:].astype(np.float64)
    step_per_t = metrics.nrmse_per_time(step, ref)
    x = ut[:, 0][:, None, :]
    roll = []
    for _ in range(n_steps):
        x = net(x)
        roll.append(x[:, 0])
    roll = torch.stack(roll, 1).cpu().double().numpy()
    finite = bool(np.isfinite(roll).all())
    with np.errstate(all="ignore"):
        per_t = metrics.nrmse_per_time(roll, ref)
    mean_t = per_t.mean(0)
    r = float(per_t.mean())
    at = lambda t: float(mean_t[round(t / dt) - 1])    # nearest coarse level (t = 0.25 at k = 8 is level 6 = 0.24)
    return {
        "nrmse_step": float(step_per_t.mean()), "nrmse_step_t0": float(step_per_t[:, 0].mean()),
        "nrmse_rollout": r if math.isfinite(r) else float("inf"),
        "nrmse_rollout_t0.25": at(0.25), "nrmse_rollout_t0.5": at(0.5), "nrmse_rollout_t1.0": at(1.0),
        "stable_horizon": metrics.stable_horizon(np.nan_to_num(mean_t, nan=np.inf)), "n_steps": n_steps,
        "finite": finite,
        "rollout_range": [float(np.nanmin(roll)), float(np.nanmax(roll))] if np.isfinite(roll).any() else None,
    }


@torch.no_grad()
def fk_drift(nu: float, rho: float, k: int) -> dict:
    """v1.drift at the coarse dx, dt: relative change per weight group, effective stencil, breakpoints, reaction."""
    s = cw.fk_setup(k)
    dx, dt, nx = s["dx"], s["dt"], s["grid"]
    a = cw.make_fisher_kpp_net(nu, rho, k, dtype=torch.float64)
    b = fk_load(4, nu, rho, k).double()
    rel = lambda x, y: float(torch.linalg.norm(y - x) / torch.linalg.norm(x)) if torch.linalg.norm(x) > 0 \
        else float(torch.linalg.norm(y - x))
    w1a, w1b = a.conv1.weight[:, 0], b.conv1.weight[:, 0]
    b1a, b1b = a.conv1.bias, b.conv1.bias
    w2a, w2b = a.conv2.weight[0, :, 0], b.conv2.weight[0, :, 0]
    r, aa = nu * dt / dx**2, dt * rho
    e0 = (w2b[0] * w1b[0]).numpy() + np.array([0, 1, 0])
    exact = np.array([r, 1 - 2 * r + aa, r])
    wc = w1b[2:, 1]
    bp_a, bp_b = -b1a[2:] / w1a[2:, 1], -b1b[2:] / wc
    h = 1.0 / (a.conv1.out_channels - 2)
    c = torch.linspace(0, 1, 1001, dtype=torch.float64)
    xc = c[:, None, None].expand(-1, 1, nx).contiguous()
    Ra, Rb, Rex = (a(xc) - xc)[:, 0, 0], (b(xc) - xc)[:, 0, 0], aa * c * (1 - c)
    return {
        "rel_change": {
            "all_params": rel(torch.cat([p.flatten() for p in a.parameters()]),
                              torch.cat([p.flatten() for p in b.parameters()])),
            "conv1_linear_kernels": rel(w1a[:2], w1b[:2]), "conv1_hinge_kernels": rel(w1a[2:], w1b[2:]),
            "conv1_hinge_biases": rel(b1a[2:], b1b[2:]), "conv2_linear_weights": rel(w2a[:2], w2b[:2]),
            "conv2_hinge_weights": rel(w2a[2:], w2b[2:]),
            "conv2_bias_abs_change": float(b.conv2.bias - a.conv2.bias)},
        "stencil_exact_[r,1-2r+dt*rho,r]": exact.tolist(), "stencil_trained_ch0_effective": e0.tolist(),
        "stencil_trained_ch0_rel_err": float(np.linalg.norm(e0 - exact) / np.linalg.norm(exact)),
        "hinge_centre_tap_max_abs_dev_from_1": float((wc - 1).abs().max()),
        "hinge_off_centre_taps_max_abs": float(w1b[2:, [0, 2]].abs().max()),
        "breakpoint_shift_over_h": {"max": float((bp_b - bp_a).abs().max() / h),
                                    "mean": float((bp_b - bp_a).abs().mean() / h)},
        "breakpoints_still_sorted": bool(torch.all(torch.diff(bp_b) > 0)),
        "n_hinge_weights_sign_flipped": int((torch.sign(w2b[2:]) != torch.sign(w2a[2:])).sum()),
        "reaction_on_constant_states_max_abs_err": {"exact_max": float(Rex.abs().max()),
                                                    "approach3": float((Ra - Rex).abs().max()),
                                                    "approach4": float((Rb - Rex).abs().max())},
    }


def fk_run(ks: list[int], only: list[str] | None):
    cfg = load_cfg("fk")
    dev = v1.device()
    log = lambda x: print(x, flush=True)
    for k in ks:
        with fk_ctx(k) as s:
            for nu, rho in cfg["pairs"]:
                tg = v1.tag(nu, rho)
                if only and tg not in only:
                    continue
                t_pair = time.perf_counter()
                u_train = torch.as_tensor(fk_data("train", nu, rho, k), device=dev)
                u_val = fk_data("val", nu, rho, k)
                u_val_t, u_val_ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
                base = fk_evaluate(fk_initial(4, nu, rho, k, 0), u_val, dev, s)
                log(json.dumps({"k": k, "pair": [nu, rho], "approach3_untrained_val_float32": {
                    "step": base["nrmse_step"], "rollout": base["nrmse_rollout"]}}))
                decision4 = None
                for ap in cfg["approaches"]:
                    out_dir = model_dir(ap, "fk", k)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    spath = out_dir / f"{tg}_summary.json"
                    if spath.exists():
                        sm = json.loads(spath.read_text())
                        decision4 = sm["readout_check"]["decision_from_approach4"] if ap == 4 else decision4
                        log(json.dumps({"skip_existing": relpath(spath)}))
                        continue
                    init = fk_initial(ap, nu, rho, k, cfg["seed_init_approach5"])
                    sweep = []
                    for lr in cfg["lr_grid"]:
                        res = v2.train_v2(init, u_train, u_val_t, u_val_ref, lr, 1.0, cfg["sweep_steps"], cfg, dev)
                        sweep.append(res)
                        log(json.dumps({"k": k, "approach": ap, "pair": [nu, rho], "sweep_lr": lr, "best_trained": [
                            res["best_trained_step"], res["best_trained_val_nrmse_rollout"]],
                            "wall": round(res["wall_train_s"], 1)}))
                    lr = min(sweep, key=lambda r: r["best_trained_val_nrmse_rollout"])["lr"]
                    rc = cfg["readout_check"]
                    ref = next(r for r in sweep if r["lr"] == lr)
                    chk = v2.train_v2(init, u_train, u_val_t, u_val_ref, lr, rc["readout_lr_factor"], rc["steps"],
                                      cfg, dev)
                    helps = chk["best_trained_val_nrmse_rollout"] < ref["best_trained_val_nrmse_rollout"]
                    if ap == 4:
                        decision4 = helps
                    if decision4 is None:
                        raise RuntimeError("approach 5 needs approach 4's readout decision: run approaches 4,5 together")
                    factor = rc["readout_lr_factor"] if decision4 else 1.0
                    fin = v2.train_v2(init, u_train, u_val_t, u_val_ref, lr, factor, cfg["final_steps"], cfg, dev)
                    net = fin["net"]
                    val = fk_evaluate(net, u_val, dev, s)
                    wpath = out_dir / f"{tg}.pt"
                    torch.save({kk: v.detach().cpu() for kk, v in net.state_dict().items()}, wpath)
                    total, nonzero = fkw.count_params(net)
                    tf = {"readout_check": v2.train_flops(net, chk["unroll_per_step"], cfg["batch_size"]),
                          "final": v2.train_flops(net, fin["unroll_per_step"], cfg["batch_size"])}
                    tfs = [v2.train_flops(net, r["unroll_per_step"], cfg["batch_size"]) for r in sweep]
                    tf["sweep"] = {kk: sum(t[kk] for t in tfs) for kk in tfs[0]}
                    runs = sweep + [chk, fin]
                    n_ck = sum(len(r["checkpoints"]) for r in runs)
                    summary = {
                        "variant": cfg["variant"], "approach": ap, "case": "fisher_kpp", "coarsening": k, "setup": s,
                        "nu": nu, "rho": rho, "hidden": net.conv1.out_channels, "n_intervals": net.conv1.out_channels - 2,
                        "device": dev, "dtype": "float32", "weights": relpath(wpath), "config": cfg["config_files"],
                        "seed_init": cfg["seed_init_approach5"] if ap == 5 else None, "seed_batch": cfg["seed_batch"],
                        "init": f"src.build.coarsening_wsp.make_fisher_kpp_net(nu, rho, {k}) (closed form, float64 "
                                f"cast to float32)" if ap == 4 else
                                f"fisher_kpp_wsp.build_model(coarsening_wsp.fk_intervals(rho, {k})) PyTorch default "
                                f"init, torch.manual_seed({cfg['seed_init_approach5']})",
                        "batch_size": cfg["batch_size"], "lr": lr, "readout_lr_factor": factor,
                        "readout_check": {"lr": lr, "factor": rc["readout_lr_factor"],
                                          "val_rollout_factor1": ref["best_trained_val_nrmse_rollout"],
                                          "val_rollout_factor": chk["best_trained_val_nrmse_rollout"],
                                          "helps_this_approach": helps, "decision_from_approach4": decision4},
                        "sweep": [v2.strip(r) for r in sweep], "readout_check_run": v2.strip(chk),
                        "final": v2.strip(fin), "selected_step": fin["best_step"], "val": val,
                        "approach3_untrained_val_float32": base,
                        "steps": {"sweep": sum(r["steps_done"] for r in sweep), "readout_check": chk["steps_done"],
                                  "final": fin["steps_done"]},
                        "train_flops": tf, "eval_flops_checkpointing": v2.flops_fwd_per_sample_step(net)
                        * u_val.shape[0] * s["n_steps"] * n_ck, "n_checkpoint_evals": n_ck,
                        "wall_s": {"sweep_train": sum(r["wall_train_s"] for r in sweep),
                                   "readout_check_train": chk["wall_train_s"], "final_train": fin["wall_train_s"],
                                   "checkpoint_evals": sum(r["wall_eval_s"] for r in runs)},
                        "params_total": total, "params_nonzero": nonzero,
                        "n_train_trajectories": int(u_train.shape[0]), "n_val_trajectories": int(u_val.shape[0]),
                        "max_rss_mb": max_rss_mb(), "mps_driver_allocated_mb": mps_mb(),
                        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    spath.write_text(json.dumps(summary, indent=1))
                    log(json.dumps({"k": k, "approach": ap, "pair": [nu, rho], "lr": lr, "readout_factor": factor,
                                    "selected_step": fin["best_step"], "val_step": val["nrmse_step"],
                                    "val_rollout": val["nrmse_rollout"], "a3_val_rollout": base["nrmse_rollout"],
                                    "wall_final_s": round(fin["wall_train_s"], 1), "diverged_at": fin["diverged_at"]}))
                log(json.dumps({"k": k, "pair": [nu, rho], "pair_wall_s": time.perf_counter() - t_pair}))


# ================================================================ Gray-Scott
def gs_setup(case: str, k: int) -> dict:
    """Coarse setup of a Gray-Scott variant: grid, dx, dt, sub-steps per snapshot, box, constructors."""
    if case == "gt":
        s = dict(cw.gs_setup(k))
        s["make_net"] = lambda f, kill, dtype=torch.float64: cw.make_gray_scott_net(f, kill, k, dtype=dtype)
        s["build_model"] = lambda: cw.gs_build_model(k)
        s["init_text"] = f"src.build.coarsening_wsp.make_gray_scott_net(f, kill, {k})"
        s["arch_text"] = f"src.build.coarsening_wsp.gs_build_model({k})"
    else:
        s = dict(cw.gs_setup(k, "grid-only"))
        s["make_net"] = lambda f, kill, dtype=torch.float64: cw.make_gray_scott_net(f, kill, k, dtype=dtype,
                                                                                    variant="grid-only")
        s["build_model"] = lambda: cw.gs_build_model(k, "grid-only")
        s["init_text"] = f"src.build.coarsening_wsp.make_gray_scott_net(f, kill, {k}, variant='grid-only')"
        s["arch_text"] = f"src.build.coarsening_wsp.gs_build_model({k}, 'grid-only')"
    s["box"] = tuple(tuple(float(v) for v in b) for b in s["box"])
    return s


def gs_public(s: dict) -> dict:
    return {kk: v for kk, v in s.items() if not callable(v)}


@contextlib.contextmanager
def gs_ctx(s: dict, hidden_total: int):
    n = s["grid"]
    chunk = max(1, min(50, int(1.2e9 // (hidden_total * n * n * 4))))      # plain-module states per call
    with patched(pg, SUB=s["substeps"], N=n, A_RANGE=s["box"][0], B_RANGE=s["box"][1], CHUNK_MODULE=chunk,
                 fused_step=hinge_mps_split.fused_step):
        yield


def gs_data(split: str, regime: str, k: int) -> np.ndarray:
    if split not in ("train", "val"):
        raise RuntimeError("this session only reads train and val (test is held out for the evaluation session)")
    with np.load(pg.DATA / split / f"{regime}.npz") as z:
        u = z["u"][..., ::2 * k, ::2 * k]
        meta = json.loads(str(z["meta"]))
    assert meta["regime"] == regime and (meta["f"], meta["k"]) == gsw.REGIMES[regime] and meta["split"] == split, meta
    u = np.ascontiguousarray(u, dtype=np.float32)
    assert u.shape[1:] == (pg.N_LEVELS, 2, 64 // k, 64 // k), u.shape
    return u


def gs_initial(s: dict, ap: int, regime: str, seed: int) -> gsw.GrayScottNet:
    f, kill = gsw.REGIMES[regime]
    if ap == 4:
        net = s["make_net"](f, kill, dtype=torch.float64)
    else:
        torch.manual_seed(seed)
        net = s["build_model"]()
    return net.to(DTYPE)


def gs_load(s: dict, ap: int, case: str, k: int, regime: str) -> gsw.GrayScottNet:
    net = s["build_model"]().to(DTYPE)
    net.load_state_dict(torch.load(model_dir(ap, case, k) / f"{regime}.pt"))
    return net


@torch.no_grad()
def gs_drift(s: dict, case: str, k: int, regime: str) -> dict:
    """pg.drift at the coarse dx, dt and box (compact)."""
    f, kill = gsw.REGIMES[regime]
    dt, dx, box = s["dt"], s["dx"], s["box"]
    a = s["make_net"](f, kill, dtype=torch.float64)
    b = gs_load(s, 4, case, k, regime).double()
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())

    def rel(x, y):
        nx = float(torch.linalg.norm(x))
        return float(torch.linalg.norm(y - x)) / nx if nx > 0 else None

    r = gsw.derived_ranges(*box)
    m_b, m = cw.gs_lattices(k, "grid-only") if case == "go" else cw.gs_lattices(k)
    ra, rb = gsw.D_A * dt / dx**2, gsw.D_B * dt / dx**2
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    centre = (lap == -4).double()
    wl = b.lin.weight
    wsq_a, wsq_b = a.sq.weight[:, :, 0, 0], b.sq.weight[:, :, 0, 0]
    bp_a, bp_b = -a.sq.bias[2:] / wsq_a[2:, 1], -b.sq.bias[2:] / wsq_b[2:, 1]
    wp_a, wp_b = a.prod.weight[:, :, 0, 0], b.prod.weight[:, :, 0, 0]
    own = (wp_a[:, 1] != 0).long()                              # input each prod hinge reads (s: 0, d: 1)
    ar = torch.arange(wp_a.shape[0])
    bpp_a, bpp_b = -a.prod.bias / wp_a[ar, own], -b.prod.bias / wp_b[ar, own]

    def const_err(alo, ahi, blo, bhi, n=41):
        A, B = torch.meshgrid(torch.linspace(alo, ahi, n, dtype=torch.float64),
                              torch.linspace(blo, bhi, n, dtype=torch.float64), indexing="ij")
        A, B = A.reshape(-1), B.reshape(-1)
        x = torch.stack([A, B], 1)[:, :, None, None].expand(-1, 2, 3, 3).contiguous()
        ex = torch.stack([dt * (f * (1 - A) - A * B**2), dt * (A * B**2 - (f + kill) * B)], 1)
        ea, eb = (a(x) - x)[:, :, 1, 1] - ex, (b(x) - x)[:, :, 1, 1] - ex
        return {"approach3_max_abs_err": float(ea.abs().max()), "approach4_max_abs_err": float(eb.abs().max()),
                "approach4_rms_err_rel_to_rms_update": float(eb.pow(2).mean().sqrt() / ex.pow(2).mean().sqrt())}

    return {
        "rel_change_all_params": rel(torch.cat([p.flatten() for p in a.parameters()]),
                                     torch.cat([p.flatten() for p in b.parameters()])),
        "rel_change_per_tensor": {nm: rel(pa[nm], pb[nm]) for nm in pa},
        "lin_trained_A_from_A_over_r_A": ((wl[0, 0] + dt * f * centre) / ra).tolist(),
        "lin_trained_B_from_B_over_r_B": ((wl[1, 1] + dt * (f + kill) * centre) / rb).tolist(),
        "lin_cross_kernels_max_abs_over_r_A": float(torch.cat([wl[0, 1].flatten(), wl[1, 0].flatten()]).abs().max() / ra),
        "lin_bias_trained": b.lin.bias.tolist(), "lin_bias_exact": a.lin.bias.tolist(),
        "B_breakpoint_shift_over_h_B": {"max": float(((bp_b - bp_a).abs() * m_b).max()),
                                        "mean": float(((bp_b - bp_a).abs() * m_b).mean())},
        "B_hinges_weight_on_A_max_abs": float(wsq_b[2:, 0].abs().max()),
        "B_hinge_sign_flips": int((torch.sign(wsq_b[2:, 1]) != torch.sign(wsq_a[2:, 1])).sum()),
        "sd_breakpoint_shift_over_h": {"max": float(((bpp_b - bpp_a).abs() * m).max()),
                                       "mean": float(((bpp_b - bpp_a).abs() * m).mean())},
        "prod_sign_flips": int((torch.sign(wp_b[ar, own]) != torch.sign(wp_a[ar, own])).sum()),
        "prod_cross_input_weight_max_abs": float(wp_b[ar, 1 - own].abs().max()),
        "lattice_densities": {"m_B": m_b, "m_sd": m},
        "pointwise_on_constant_fields": {"box": const_err(box[0][0], box[0][1], box[1][0], box[1][1]),
                                         "A_B_in_0_1": const_err(0.0, 1.0, 0.0, 1.0)},
    }



# ---------------------------------------------------------------- Gray-Scott selection and training loop
def sel_key(c: dict) -> tuple:
    """Selection order. Primary: the phase 2 metric (mean 30-snapshot VRMSE over all validation trajectories, inf if
    any is non-finite), so the phase 2 rule is unchanged whenever it is finite. Tie-break among non-finite values
    (unstable coarse scheme): fewer diverged validation trajectories, then the mean VRMSE of the finite ones, then
    more snapshots before divergence (mean over trajectories)."""
    return (c["val_vrmse_rollout30"], c["n_diverged"], c["vrmse_finite_traj_mean"], -c["mean_finite_snapshots"])


@torch.no_grad()
def val_select(net, u_val_t: torch.Tensor, ref30: np.ndarray) -> dict:
    pred = pg.rollout(lambda z: pg.fused_step(net, z), u_val_t[:, 0], pg.VAL_SNAPS)
    with np.errstate(all="ignore"):
        v = metrics.vrmse_per_time(pred, ref30)                    # (n_traj, 30)
    isf = np.isfinite(v)
    fin = isf.all(1)
    survived = np.where(fin, v.shape[1], np.argmin(isf, axis=1))     # leading finite snapshots per trajectory
    return {"val_vrmse_rollout30": pg.finite_mean(v), "n_diverged": int((~fin).sum()),
            "vrmse_finite_traj_mean": pg.finite_mean(v[fin]) if fin.any() else float("inf"),
            "mean_finite_snapshots": float(survived.mean())}


def gs_train_run(init, u_train: torch.Tensor, u_val_t: torch.Tensor, ref30: np.ndarray, lr: float, steps: int,
                 every: int, cfg: dict, dev: str, log, tagline: str) -> dict:
    """posttrain_gray_scott.train_run with the selection key above (identical loss, optimizer, schedule, batch
    sequence, skip rule and checkpoint schedule)."""
    batch, cur = cfg["batch_size"], cfg["unroll_curriculum"]
    net = copy.deepcopy(init).to(dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    ii, tt = pg.batch_indices(u_train.shape[0], steps, batch, cfg["seed_batch"])
    ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
    ms = [pg.unroll_at(s, steps, cur) for s in range(steps)]
    ckpts, best, hist = [], None, []
    acc, n_acc, skipped = 0.0, 0, []
    wall_train = wall_eval = 0.0
    steps_done, diverged_at = 0, None

    def checkpoint(s):
        nonlocal best, wall_eval
        pg.sync()
        t0 = time.perf_counter()
        c = {"step": s, **val_select(net, u_val_t, ref30)}
        wall_eval += time.perf_counter() - t0
        ckpts.append(c)
        if best is None or sel_key(c) < sel_key(best):
            best = {**c, "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
        log(json.dumps({"run": tagline, "lr": lr, "ckpt": c, "wall_train_s": round(wall_train, 1)}))

    checkpoint(0)
    t_log = time.perf_counter()
    for s in range(steps):
        m = ms[s]
        pg.sync()
        t0 = time.perf_counter()
        start = (tt[s] * (pg.N_LEVELS - m)) // (pg.N_LEVELS - 1)
        idx = start[:, None] + torch.arange(m + 1, device=dev)[None, :]
        traj = u_train[ii[s][:, None], idx]
        x = traj[:, 0]
        loss = 0.0
        for kk in range(1, m + 1):
            for _ in range(pg.SUB):
                x = pg.fused_step(net, x)
            loss = loss + torch.mean((x - traj[:, kk]) ** 2)
        loss = loss / m
        opt.zero_grad(set_to_none=True)
        loss.backward()
        ok = torch.stack([torch.isfinite(loss)] + [torch.isfinite(p.grad).all() for p in net.parameters()]).all()
        if bool(ok):
            opt.step()
            acc, n_acc = acc + float(loss.detach()), n_acc + 1
        else:
            skipped.append(s + 1)
        sched.step()
        steps_done = s + 1
        pg.sync()
        wall_train += time.perf_counter() - t0
        if steps_done % 50 == 0:
            hist.append({"step": steps_done, "m": m, "loss": acc / n_acc if n_acc else None, "n_skipped": len(skipped)})
            if steps_done % 100 == 0:
                log(json.dumps({"run": tagline, "lr": lr, **hist[-1], "s_per_step_recent":
                                round((time.perf_counter() - t_log) / 100, 3)}))
                t_log = time.perf_counter()
            acc, n_acc = 0.0, 0
        if steps_done % every == 0 or steps_done == steps:
            checkpoint(steps_done)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                diverged_at = steps_done
                break
    net.load_state_dict(best["state"])
    best_trained = min((c for c in ckpts if c["step"] > 0), key=sel_key)
    return {"net": net, "lr": lr, "steps_planned": steps, "steps_done": steps_done, "diverged_at": diverged_at,
            "unroll_per_step": ms[:steps_done], "skipped_steps": skipped,
            "best_step": best["step"], "best_val_vrmse_rollout30": best["val_vrmse_rollout30"],
            "best_ckpt": {k: v for k, v in best.items() if k != "state"},
            "best_trained_step": best_trained["step"],
            "best_trained_val_vrmse_rollout30": best_trained["val_vrmse_rollout30"],
            "best_trained_ckpt": best_trained,
            "checkpoints": ckpts, "loss_history_every50": hist, "wall_train_s": wall_train, "wall_eval_s": wall_eval}

def gs_run(case: str, ks: list[int], only: list[str] | None):
    cfg = load_cfg(case)
    dev = pg.device()
    log = lambda x: print(x, flush=True)
    for k in ks:
        s = gs_setup(case, k)
        probe = s["build_model"]()
        hidden_total = probe.sq.out_channels + probe.prod.out_channels
        del probe
        with gs_ctx(s, hidden_total):
            for regime in cfg["regimes"]:
                if only and regime not in only:
                    continue
                f, kill = gsw.REGIMES[regime]
                t_reg = time.perf_counter()
                u_train = torch.as_tensor(gs_data("train", regime, k), device=dev)
                u_val = gs_data("val", regime, k)
                u_val_t = torch.as_tensor(u_val, device=dev)
                ref30 = u_val[:, 1:pg.VAL_SNAPS + 1].astype(np.float64)
                for ap in cfg["approaches"]:
                    model_dir(ap, case, k).mkdir(parents=True, exist_ok=True)
                base_path = model_dir(4, case, k) / f"{regime}_approach3_val.json"
                if base_path.exists():
                    base = json.loads(base_path.read_text())
                else:
                    base = pg.evaluate_val(gs_initial(s, 4, regime, 0), u_val, dev, "module")
                    base_path.write_text(json.dumps(base, indent=1))
                log(json.dumps({"case": case, "k": k, "regime": regime, "approach3_untrained_val_float32": {
                    kk: base[kk] for kk in ("vrmse_step", "vrmse_rollout", "nrmse_rollout", "stable_horizon")}}))
                for ap in cfg["approaches"]:
                    out_dir = model_dir(ap, case, k)
                    spath = out_dir / f"{regime}_summary.json"
                    if spath.exists():
                        log(json.dumps({"skip_existing": relpath(spath)}))
                        continue
                    init = gs_initial(s, ap, regime, cfg["seed_init_approach5"])
                    sweep = []
                    for lr in cfg["lr_grid"]:
                        cpath = out_dir / f"{regime}_sweep_lr{lr_tag(lr)}.json"
                        if cpath.exists():
                            sweep.append(json.loads(cpath.read_text()))
                            continue
                        res = gs_train_run(init, u_train, u_val_t, ref30, lr, cfg["sweep_steps"],
                                           cfg["eval_every_sweep"], cfg, dev, log, f"{case}{k}-a{ap}-{regime}-sweep")
                        tf = pg.train_flops(res["net"], res["unroll_per_step"], cfg["batch_size"])
                        rec = {**pg.strip(res), "train_flops": tf}
                        cpath.write_text(json.dumps(rec, indent=1))
                        sweep.append(rec)
                        log(json.dumps({"case": case, "k": k, "approach": ap, "regime": regime, "sweep_lr": lr,
                                        "best_trained": res["best_trained_ckpt"],
                                        "wall": round(res["wall_train_s"], 1)}))
                    lr = min(sweep, key=lambda r: sel_key(r["best_trained_ckpt"]))["lr"]
                    fin = gs_train_run(init, u_train, u_val_t, ref30, lr, cfg["final_steps"], cfg["eval_every_final"],
                                       cfg, dev, log, f"{case}{k}-a{ap}-{regime}-final")
                    net = fin["net"]
                    wpath = out_dir / f"{regime}.pt"
                    torch.save({kk: v.detach().cpu() for kk, v in net.state_dict().items()}, wpath)
                    val = pg.evaluate_val(net, u_val, dev, "module")
                    st = self_test(net.to(dev), u_val_t[:2, 50])
                    total, nonzero = gsw.count_params(net)
                    tf_final = pg.train_flops(net, fin["unroll_per_step"], cfg["batch_size"])
                    tf_sweep = {kk: sum(r["train_flops"][kk] for r in sweep) for kk in sweep[0]["train_flops"]}
                    n_ck = sum(len(r["checkpoints"]) for r in sweep) + len(fin["checkpoints"])
                    summary = {
                        "variant": cfg["variant"], "approach": ap, "case": "gray_scott", "coarsening": k,
                        "setup": gs_public(s), "regime": regime, "f": f, "k": kill,
                        "hidden_sq": net.sq.out_channels, "hidden_prod": net.prod.out_channels, "device": dev,
                        "dtype": "float32", "weights": relpath(wpath), "config": cfg["config_files"],
                        "seed_init": cfg["seed_init_approach5"] if ap == 5 else None, "seed_batch": cfg["seed_batch"],
                        "init": f"{s['init_text']} (closed form in float64, cast to float32)" if ap == 4
                                else f"{s['arch_text']} PyTorch default init, torch.manual_seed("
                                     f"{cfg['seed_init_approach5']})",
                        "batch_size": cfg["batch_size"], "lr": lr, "sweep": sweep, "final": pg.strip(fin),
                        "selected_step": fin["best_step"], "selection_metric_fused": fin["best_val_vrmse_rollout30"],
                        "selected_ckpt": fin["best_ckpt"], "selection_rule": sel_key.__doc__,
                        "selection_metric_module": val["vrmse_rollout"], "val": val,
                        "approach3_untrained_val_float32": base, "fused_vs_module_selftest": st,
                        "steps": {"sweep": sum(r["steps_done"] for r in sweep), "final": fin["steps_done"]},
                        "train_flops": {"sweep": tf_sweep, "final": tf_final},
                        "eval_flops_checkpointing": pg.fwd_flops_per_sample_substep(net) * u_val.shape[0]
                        * pg.VAL_SNAPS * pg.SUB * n_ck, "n_checkpoint_evals": n_ck,
                        "wall_s": {"sweep_train": sum(r["wall_train_s"] for r in sweep),
                                   "final_train": fin["wall_train_s"],
                                   "checkpoint_evals": sum(r["wall_eval_s"] for r in sweep) + fin["wall_eval_s"],
                                   "final_val_eval_module": val["eval_wall_s"]},
                        "params_total": total, "params_nonzero": nonzero,
                        "n_train_trajectories": int(u_train.shape[0]), "n_val_trajectories": int(u_val.shape[0]),
                        "max_rss_mb": max_rss_mb(), "mps_driver_allocated_mb": mps_mb(),
                        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    spath.write_text(json.dumps(summary, indent=1))
                    log(json.dumps({"case": case, "k": k, "approach": ap, "regime": regime, "lr": lr,
                                    "selected_step": fin["best_step"], "sel": fin["best_ckpt"],
                                    "val_vrmse_rollout": val["vrmse_rollout"], "val_vrmse_step": val["vrmse_step"],
                                    "a3_vrmse_rollout": base["vrmse_rollout"], "box30": val["box_rollout_30"]["inside_box"],
                                    "wall_final_s": round(fin["wall_train_s"], 1),
                                    "skipped": len(fin["skipped_steps"])}))
                log(json.dumps({"case": case, "k": k, "regime": regime, "regime_wall_s": time.perf_counter() - t_reg}))


# ================================================================ timing
def cmd_time(cases: list[str], ks: list[int], n: int):
    """Seconds per optimizer step at the smallest and largest unroll, approaches 4 and 5, random data in the
    data's shape (no data read)."""
    out = []
    dev = pg.device()
    for case in cases:
        for k in ks:
            if case == "fk":
                cfg = load_cfg("fk")
                with fk_ctx(k) as s:
                    u = torch.rand(1000, s["n_steps"] + 1, s["grid"], device=dev)
                    uv = torch.rand(100, s["n_steps"] + 1, s["grid"], device=dev)
                    ref = uv[:, 1:].cpu().double().numpy()
                    for ap in (4, 5):
                        for m in (1, 20):
                            c = dict(cfg, unroll_curriculum=[[0, m]], eval_every=10**9)
                            init = fk_initial(ap, 1e-3, 10.0, k, 0)
                            r = v2.train_v2(init, u, uv, ref, 1e-6, 1.0, n, c, dev)
                            out.append({"case": case, "k": k, "approach": ap, "m": m, "rho": 10.0,
                                        "s_per_step": r["wall_train_s"] / n, "val_rollout_s": r["wall_eval_s"] / 2})
            else:
                cfg = load_cfg(case)
                s = gs_setup(case, k)
                probe = s["build_model"]()
                ht = probe.sq.out_channels + probe.prod.out_channels
                with gs_ctx(s, ht):
                    g = s["grid"]
                    u = torch.rand(50, pg.N_LEVELS, 2, g, g, device=dev) * 0.5
                    uv = torch.rand(10, pg.N_LEVELS, 2, g, g, device=dev) * 0.5
                    ref30 = uv[:, 1:pg.VAL_SNAPS + 1].cpu().double().numpy()
                    for ap in (4, 5):
                        init = gs_initial(s, ap, "maze", 0)
                        for m in (1, 4):
                            c = dict(cfg, unroll_curriculum=[[0, m]])
                            r = gs_train_run(init, u, uv, ref30, 1e-6, n, 10**9, c, dev, lambda x: None, "time")
                            out.append({"case": case, "k": k, "approach": ap, "m": m, "hidden_total": ht,
                                        "s_per_step": r["wall_train_s"] / n, "val_select_s": r["wall_eval_s"] / 2})
            print(json.dumps(out[-1]), flush=True)
    print("TIMING " + json.dumps(out), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--cases", default="fk,gt")
    t.add_argument("--ks", default="2,4,8")
    t.add_argument("--n", type=int, default=20)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True, choices=list(CASES))
    r.add_argument("--ks", default="2,4,8")
    r.add_argument("--only", default=None, help="comma list of pair tags (nu..._rho...) or regimes")
    rc = sub.add_parser("record")
    rc.add_argument("--case", required=True, choices=list(CASES))
    rc.add_argument("--ks", default="2,4,8")
    rc.add_argument("--meta", default="{}")
    rc.add_argument("--no-runs", action="store_true", help="detail file only, no results/runs.jsonl records")
    p.add_argument("--dry", default=None, help="pipeline dry run: tiny budgets, models under this directory")
    a = p.parse_args()
    if a.dry:
        global DRY
        DRY = True
        for ap in MODELS:
            MODELS[ap] = Path(a.dry) / MODELS[ap].name
    torch.set_num_threads(4)
    ks = [int(x) for x in a.ks.split(",")]
    if a.cmd == "time":
        cmd_time(a.cases.split(","), ks, a.n)
    elif a.cmd == "run":
        only = a.only.split(",") if a.only else None
        fk_run(ks, only) if a.case == "fk" else gs_run(a.case, ks, only)
    else:
        from src.train.posttrain_coarsening_record import cmd_record
        cmd_record(a.case, ks, json.loads(a.meta), not a.no_runs)


if __name__ == "__main__":
    main()
