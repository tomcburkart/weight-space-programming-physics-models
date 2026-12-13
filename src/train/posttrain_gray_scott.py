"""Approaches 4 and 5 for Gray-Scott 2D at 64 x 64 (brief: briefs/posttrain_gray_scott.md).

Approach 4: the weight-space programmed GrayScottNet of approach 3 (src.build.gray_scott_wsp.make_net(f, k), closed
form, cast to float32) post-trained by gradient descent. Approach 5: the same architecture (same lattice sizes,
107,307 parameters) from PyTorch's default initialisation, torch.manual_seed(0). Same method for both, as in the
Fisher-KPP v2 runs (src/train/posttrain_fisher_kpp_v2.py), now in 2D:

- loss: unrolled MSE against the Exponax reference snapshots (data/gray_scott/{train,val}, 64 x 64 = u[..., ::2, ::2]):
  from a true snapshot at level j, 10 sub-steps (net calls, dt = 1) per snapshot for m snapshots, MSE at each of
  the m snapshots, averaged; curriculum m = 1 -> 2 -> 4;
- selection: validation rollout from t = 0 over 30 snapshots, mean VRMSE (src.eval.metrics.vrmse_per_time), at
  regular intervals including step 0, best checkpoint kept;
- LR: sweep over {1e-3, 1e-4, 1e-5, 1e-6} per (approach, regime), chosen on the same validation metric;
- budget: same number of optimizer steps, batch size, data order and selection for approaches 4 and 5.

Speed: training and selection rollouts use the fused Metal kernels of src/train/hinge_mps.py (same parameters, same
function as GrayScottNet.forward, about 20x faster on MPS because the 8,499 + 12,954 hidden channels are never
materialised). The reported validation metrics use the plain GrayScottNet module. The test split is never opened
(load_split refuses it).

Usage (repo root):
  uv run python -m src.train.posttrain_gray_scott time
  uv run python -m src.train.posttrain_gray_scott run [--regimes maze,spots] [--approaches 4,5]
  uv run python -m src.train.posttrain_gray_scott inspect
  uv run python -m src.train.posttrain_gray_scott record [--meta JSON] [--regimes maze,spots]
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

from src.build.gray_scott_wsp import (A_RANGE, B_RANGE, D_A, D_B, DT, DX, N, REGIMES, GrayScottNet, bank,
                                      build_model, choose_lattices, count_params, derived_ranges, flops_per_point,
                                      make_net, memory_mb)
from src.eval import metrics
from src.train.hinge_mps import fused_step, self_test

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gray_scott"
CONFIG = ROOT / "src" / "train" / "configs" / "posttrain_gray_scott.json"
MODELS = {4: ROOT / "data" / "models" / "approach4_gs", 5: ROOT / "data" / "models" / "approach5_gs"}
DTYPE = torch.float32
SUB = 10                 # sub-steps (net calls) per stored snapshot
N_LEVELS = 101           # snapshots t = 0, 10, ..., 1000
VAL_SNAPS = 30           # selection / rollout metric horizon (snapshots)
LONG_SNAPS = 100         # long rollout to t = 1000
CHUNK_MODULE = 5         # states per call of the plain module (hidden activations ~350 MB per state)


def load_cfg() -> dict:
    return json.loads(CONFIG.read_text())


def set_config(path: str | None):
    """Alternative config (used for the pipeline dry run); its "models_suffix" redirects the weight directories."""
    global CONFIG
    if path:
        CONFIG = Path(path).resolve()
        suffix = load_cfg().get("models_suffix", "")
        for ap in MODELS:
            MODELS[ap] = MODELS[ap].with_name(MODELS[ap].name + suffix)


def device() -> str:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required (fused kernels)")
    return "mps"


def sync():
    torch.mps.synchronize()


def load_split(split: str, regime: str) -> np.ndarray:
    if split not in ("train", "val"):
        raise RuntimeError("this session only reads train and val (test is held out for the evaluation session)")
    with np.load(DATA / split / f"{regime}.npz") as z:
        u = z["u"][..., ::2, ::2]
        meta = json.loads(str(z["meta"]))
    assert meta["regime"] == regime and (meta["f"], meta["k"]) == REGIMES[regime] and meta["split"] == split, meta
    u = np.ascontiguousarray(u, dtype=np.float32)
    assert u.shape[1:] == (N_LEVELS, 2, N, N), u.shape
    return u


def initial_net(ap: int, regime: str, seed_init: int) -> GrayScottNet:
    f, k = REGIMES[regime]
    if ap == 4:
        net = make_net(f, k, dtype=torch.float64)        # closed form in float64, then cast
    else:
        torch.manual_seed(seed_init)
        net = build_model(*choose_lattices(DT))           # PyTorch default init, same widths
    return net.to(DTYPE)


def load_trained(ap: int, regime: str) -> GrayScottNet:
    net = build_model(*choose_lattices(DT)).to(DTYPE)
    net.load_state_dict(torch.load(MODELS[ap] / f"{regime}.pt"))
    return net


def unroll_at(step: int, steps: int, curriculum: list) -> int:
    m = curriculum[0][1]
    for frac, mm in curriculum:
        if step >= frac * steps:
            m = mm
    return m


# ---------------------------------------------------------------- rollouts and validation metrics
@torch.no_grad()
def rollout(step_fn, x0: torch.Tensor, n_snap: int, track: bool = False):
    """x0: (n, 2, N, N) on device. Returns predictions (n, n_snap, 2, N, N) float64 numpy and, with track, per
    sub-step channel minima / maxima and the number of grid values outside the hinge box."""
    x, out, mins, maxs, n_out = x0, [], [], [], []
    for _ in range(n_snap):
        for _ in range(SUB):
            x = step_fn(x)
            if track:
                mins.append(x.amin(dim=(0, 2, 3)))
                maxs.append(x.amax(dim=(0, 2, 3)))
                a, b = x[:, 0], x[:, 1]
                n_out.append(((a < A_RANGE[0]) | (a > A_RANGE[1]) | (b < B_RANGE[0]) | (b > B_RANGE[1])).sum())
        out.append(x.cpu().double().numpy())
    pred = np.stack(out, 1)
    if not track:
        return pred
    return pred, torch.stack(mins).cpu().numpy(), torch.stack(maxs).cpu().numpy(), torch.stack(n_out).cpu().numpy()


def chunked(step_fn, chunk: int):
    def f(x):
        return torch.cat([step_fn(x[i:i + chunk]) for i in range(0, x.shape[0], chunk)], 0)
    return f


def finite_mean(a) -> float:
    r = float(np.mean(a))
    return r if math.isfinite(r) else float("inf")


@torch.no_grad()
def val_select(net: GrayScottNet, u_val_t: torch.Tensor, ref30: np.ndarray) -> float:
    """Selection metric: mean VRMSE of the 30-snapshot rollout from t = 0 (fused kernels)."""
    pred = rollout(lambda z: fused_step(net, z), u_val_t[:, 0], VAL_SNAPS)
    with np.errstate(all="ignore"):
        return finite_mean(metrics.vrmse_per_time(pred, ref30))


@torch.no_grad()
def evaluate_val(net: GrayScottNet, u_val: np.ndarray, dev: str, impl: str = "module") -> dict:
    """The Gray-Scott evaluation protocol (docs/PLAN.md) on the validation split."""
    net = net.to(dev).eval()
    step_fn = chunked(net, CHUNK_MODULE) if impl == "module" else (lambda z: fused_step(net, z))
    ut = torch.as_tensor(u_val, device=dev)
    n = ut.shape[0]
    ref = u_val.astype(np.float64)
    t0 = time.perf_counter()
    # one-step (teacher-forced) from every level 0..99
    x = ut[:, :-1].reshape(-1, 2, N, N)
    one = []
    for i in range(0, x.shape[0], 50):
        z = x[i:i + 50]
        for _ in range(SUB):
            z = step_fn(z)
        one.append(z.cpu().double().numpy())
    one = np.concatenate(one).reshape(n, N_LEVELS - 1, 2, N, N)
    with np.errstate(all="ignore"):
        n_step = metrics.nrmse_per_time(one, ref[:, 1:])
        v_step = metrics.vrmse_per_time(one, ref[:, 1:])
    # rollout from t = 0 to t = 1000, box tracking at every sub-step
    pred, mins, maxs, n_out = rollout(step_fn, ut[:, 0], LONG_SNAPS, track=True)
    with np.errstate(all="ignore"):
        n_roll = metrics.nrmse_per_time(pred, ref[:, 1:])
        v_roll = metrics.vrmse_per_time(pred, ref[:, 1:])
    nm = np.nan_to_num(n_roll[:, :VAL_SNAPS].mean(0), nan=np.inf)
    vm = np.nan_to_num(v_roll[:, :VAL_SNAPS].mean(0), nan=np.inf)
    over_v = np.nonzero(vm > 1.0)[0]
    s30 = VAL_SNAPS * SUB
    pts = n * N * N
    finite = bool(np.isfinite(pred).all())

    def box(lo_sl, hi_sl, cnt):
        return {"A_range": [float(lo_sl[:, 0].min()), float(hi_sl[:, 0].max())],
                "B_range": [float(lo_sl[:, 1].min()), float(hi_sl[:, 1].max())],
                "inside_box": bool(finite and lo_sl[:, 0].min() >= A_RANGE[0] and hi_sl[:, 0].max() <= A_RANGE[1]
                                   and lo_sl[:, 1].min() >= B_RANGE[0] and hi_sl[:, 1].max() <= B_RANGE[1]),
                "substeps_with_points_outside": int((cnt > 0).sum()),
                "max_fraction_points_outside": float(cnt.max() / pts),
                "first_substep_outside": int(np.nonzero(cnt > 0)[0][0] + 1) if (cnt > 0).any() else None}

    return {
        "impl": impl, "n_trajectories": n,
        "nrmse_step": finite_mean(n_step), "vrmse_step": finite_mean(v_step),
        "nrmse_step_t0": finite_mean(n_step[:, 0]), "vrmse_step_t0": finite_mean(v_step[:, 0]),
        "nrmse_rollout": finite_mean(n_roll[:, :VAL_SNAPS]), "vrmse_rollout": finite_mean(v_roll[:, :VAL_SNAPS]),
        "vrmse_rollout_1_5": finite_mean(v_roll[:, 0:5]), "vrmse_rollout_6_12": finite_mean(v_roll[:, 5:12]),
        "vrmse_rollout_13_30": finite_mean(v_roll[:, 12:30]),
        "stable_horizon": metrics.stable_horizon(nm), "vrmse_horizon": int(over_v[0]) if over_v.size else VAL_SNAPS,
        "vrmse_per_snapshot_1_30": [float(v) for v in vm],
        "long_finite": finite, "nrmse_t1000": finite_mean(n_roll[:, -1]), "vrmse_t1000": finite_mean(v_roll[:, -1]),
        "vrmse_rollout_31_100": finite_mean(v_roll[:, VAL_SNAPS:]),
        "box_rollout_30": box(mins[:s30], maxs[:s30], n_out[:s30]),
        "box_rollout_100": box(mins, maxs, n_out),
        "eval_wall_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------- training
def batch_indices(n_traj: int, steps: int, batch: int, seed: int):
    g = np.random.default_rng(seed)
    return g.integers(0, n_traj, (steps, batch)), g.integers(0, N_LEVELS - 1, (steps, batch))


def train_run(init: GrayScottNet, u_train: torch.Tensor, u_val_t: torch.Tensor, ref30: np.ndarray, lr: float,
              steps: int, every: int, cfg: dict, dev: str, log, tagline: str) -> dict:
    batch, cur = cfg["batch_size"], cfg["unroll_curriculum"]
    net = copy.deepcopy(init).to(dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    ii, tt = batch_indices(u_train.shape[0], steps, batch, cfg["seed_batch"])
    ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
    ms = [unroll_at(s, steps, cur) for s in range(steps)]
    ckpts, best, hist = [], None, []
    acc, n_acc, skipped = 0.0, 0, []
    wall_train = wall_eval = 0.0
    steps_done, diverged_at = 0, None

    def checkpoint(s):
        nonlocal best, wall_eval
        sync()
        t0 = time.perf_counter()
        r = val_select(net, u_val_t, ref30)
        wall_eval += time.perf_counter() - t0
        ckpts.append({"step": s, "val_vrmse_rollout30": r})
        if best is None or r < best["val_vrmse_rollout30"]:
            best = {"step": s, "val_vrmse_rollout30": r,
                    "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
        log(json.dumps({"run": tagline, "lr": lr, "ckpt_step": s, "val_vrmse_rollout30": r,
                        "wall_train_s": round(wall_train, 1)}))
        return r

    checkpoint(0)
    t_log = time.perf_counter()
    for s in range(steps):
        m = ms[s]
        sync()
        t0 = time.perf_counter()
        start = (tt[s] * (N_LEVELS - m)) // (N_LEVELS - 1)
        idx = start[:, None] + torch.arange(m + 1, device=dev)[None, :]
        traj = u_train[ii[s][:, None], idx]                     # (batch, m + 1, 2, N, N)
        x = traj[:, 0]
        loss = 0.0
        for kk in range(1, m + 1):
            for _ in range(SUB):
                x = fused_step(net, x)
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
        sync()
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
    trained = [c for c in ckpts if c["step"] > 0]
    best_trained = min(trained, key=lambda c: c["val_vrmse_rollout30"])
    return {"net": net, "lr": lr, "steps_planned": steps, "steps_done": steps_done, "diverged_at": diverged_at,
            "unroll_per_step": ms[:steps_done], "skipped_steps": skipped,
            "best_step": best["step"], "best_val_vrmse_rollout30": best["val_vrmse_rollout30"],
            "best_trained_step": best_trained["step"],
            "best_trained_val_vrmse_rollout30": best_trained["val_vrmse_rollout30"],
            "checkpoints": ckpts, "loss_history_every50": hist, "wall_train_s": wall_train, "wall_eval_s": wall_eval}


def fwd_flops_per_sample_substep(net: GrayScottNet) -> int:
    return flops_per_point(net)["dense"] * N * N


def train_flops(net: GrayScottNet, unrolls: list[int], batch: int) -> dict:
    """Exact sum over optimizer steps of the analytic per-step cost with that step's unroll length m."""
    fwd = fwd_flops_per_sample_substep(net)
    total, _ = count_params(net)
    sum_m = int(sum(unrolls))
    fw = fwd * batch * SUB * sum_m
    loss = 3 * 2 * N * N * batch * sum_m              # difference, square, accumulate per predicted value
    adam = 12 * total * len(unrolls)
    return {"forward": fw, "backward_est": 2 * fw, "loss": loss, "adam_est": adam, "total": 3 * fw + loss + adam,
            "sum_unroll_snapshots": sum_m, "n_steps": len(unrolls)}


def strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("net", "unroll_per_step")}


def relpath(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}"


# ---------------------------------------------------------------- commands
def cmd_time(n: int = 20):
    cfg = load_cfg()
    dev = device()
    u = torch.rand(50, N_LEVELS, 2, N, N, device=dev) * 0.5
    uv = torch.rand(10, N_LEVELS, 2, N, N, device=dev) * 0.5
    ref30 = uv[:, 1:VAL_SNAPS + 1].cpu().double().numpy()
    out = {}
    for ap in (4, 5):
        init = initial_net(ap, "maze", 0)
        for m in (1, 2, 4):
            c = dict(cfg, unroll_curriculum=[[0, m]])
            r = train_run(init, u, uv, ref30, 1e-5, n, 10 ** 9, c, dev, lambda s: None, "time")
            out[f"approach{ap}_m{m}_s_per_step"] = r["wall_train_s"] / n
        out[f"approach{ap}_val_select_s"] = r["wall_eval_s"] / 2
    print(json.dumps(out, indent=1))


def cmd_run(regimes: list[str], approaches: list[int]):
    cfg = load_cfg()
    dev = device()
    torch.set_num_threads(cfg["torch_num_threads"])
    log = lambda s: print(s, flush=True)
    for regime in regimes:
        f, k = REGIMES[regime]
        t_reg = time.perf_counter()
        u_train = torch.as_tensor(load_split("train", regime), device=dev)
        u_val = load_split("val", regime)
        u_val_t = torch.as_tensor(u_val, device=dev)
        ref30 = u_val[:, 1:VAL_SNAPS + 1].astype(np.float64)
        base_path = MODELS[4] / f"{regime}_approach3_val.json"
        MODELS[4].mkdir(parents=True, exist_ok=True)
        if base_path.exists():
            base = json.loads(base_path.read_text())
        else:
            base = evaluate_val(initial_net(4, regime, 0), u_val, dev, "module")
            base_path.write_text(json.dumps(base, indent=1))
        log(json.dumps({"regime": regime, "approach3_untrained_val_float32": {
            kk: base[kk] for kk in ("vrmse_step", "vrmse_rollout", "nrmse_rollout", "stable_horizon")}}))
        for ap in approaches:
            out_dir = MODELS[ap]
            out_dir.mkdir(parents=True, exist_ok=True)
            spath = out_dir / f"{regime}_summary.json"
            if spath.exists():
                log(json.dumps({"skip_existing": relpath(spath)}))
                continue
            init = initial_net(ap, regime, cfg["seed_init_approach5"])
            sweep = []
            for lr in cfg["lr_grid"]:
                cpath = out_dir / f"{regime}_sweep_lr{lr_tag(lr)}.json"
                if cpath.exists():
                    sweep.append(json.loads(cpath.read_text()))
                    continue
                res = train_run(init, u_train, u_val_t, ref30, lr, cfg["sweep_steps"], cfg["eval_every_sweep"],
                                cfg, dev, log, f"a{ap}-{regime}-sweep")
                tf = train_flops(res["net"], res["unroll_per_step"], cfg["batch_size"])
                rec = {**strip(res), "train_flops": tf}
                cpath.write_text(json.dumps(rec, indent=1))
                sweep.append(rec)
                log(json.dumps({"approach": ap, "regime": regime, "sweep_lr": lr, "best_trained": [
                    res["best_trained_step"], res["best_trained_val_vrmse_rollout30"]],
                    "wall": round(res["wall_train_s"], 1)}))
            lr = min(sweep, key=lambda r: r["best_trained_val_vrmse_rollout30"])["lr"]
            log(json.dumps({"approach": ap, "regime": regime, "lr_chosen": lr}))
            fin = train_run(init, u_train, u_val_t, ref30, lr, cfg["final_steps"], cfg["eval_every_final"], cfg, dev,
                            log, f"a{ap}-{regime}-final")
            net = fin["net"]
            wpath = out_dir / f"{regime}.pt"
            torch.save({kk: v.detach().cpu() for kk, v in net.state_dict().items()}, wpath)
            val = evaluate_val(net, u_val, dev, "module")
            sel_module = val["vrmse_rollout"]
            st = self_test(net.to(dev), u_val_t[:2, 50])
            total, nonzero = count_params(net)
            tf_final = train_flops(net, fin["unroll_per_step"], cfg["batch_size"])
            tf_sweep = {kk: sum(r["train_flops"][kk] for r in sweep) for kk in sweep[0]["train_flops"]}
            n_ck = sum(len(r["checkpoints"]) for r in sweep) + len(fin["checkpoints"])
            summary = {
                "variant": cfg["variant"], "approach": ap, "regime": regime, "f": f, "k": k,
                "hidden_sq": net.sq.out_channels, "hidden_prod": net.prod.out_channels, "device": dev,
                "dtype": "float32", "weights": relpath(wpath), "config": relpath(CONFIG),
                "seed_init": cfg["seed_init_approach5"] if ap == 5 else None, "seed_batch": cfg["seed_batch"],
                "init": "src.build.gray_scott_wsp.make_net(f, k) (closed form in float64, cast to float32)" if ap == 4
                        else f"build_model(*choose_lattices(1.0)) PyTorch default init, "
                             f"torch.manual_seed({cfg['seed_init_approach5']})",
                "batch_size": cfg["batch_size"], "lr": lr,
                "sweep": [{kk: v for kk, v in r.items()} for r in sweep], "final": strip(fin),
                "selected_step": fin["best_step"],
                "selection_metric_fused": fin["best_val_vrmse_rollout30"],
                "selection_metric_module": sel_module,
                "val": val, "approach3_untrained_val_float32": base, "fused_vs_module_selftest": st,
                "steps": {"sweep": sum(r["steps_done"] for r in sweep), "final": fin["steps_done"]},
                "train_flops": {"sweep": tf_sweep, "final": tf_final},
                "eval_flops_checkpointing": fwd_flops_per_sample_substep(net) * u_val.shape[0] * VAL_SNAPS * SUB * n_ck,
                "n_checkpoint_evals": n_ck,
                "wall_s": {"sweep_train": sum(r["wall_train_s"] for r in sweep), "final_train": fin["wall_train_s"],
                           "checkpoint_evals": sum(r["wall_eval_s"] for r in sweep) + fin["wall_eval_s"],
                           "final_val_eval_module": val["eval_wall_s"]},
                "params_total": total, "params_nonzero": nonzero, "n_train_trajectories": int(u_train.shape[0]),
                "n_val_trajectories": int(u_val.shape[0]),
                "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                "mps_driver_allocated_mb": torch.mps.driver_allocated_memory() / 2**20,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            spath.write_text(json.dumps(summary, indent=1))
            log(json.dumps({"approach": ap, "regime": regime, "lr": lr, "selected_step": fin["best_step"],
                            "sel_fused": fin["best_val_vrmse_rollout30"], "val_vrmse_rollout": val["vrmse_rollout"],
                            "val_vrmse_step": val["vrmse_step"], "a3_vrmse_rollout": base["vrmse_rollout"],
                            "stable_horizon": val["stable_horizon"], "box30": val["box_rollout_30"]["inside_box"],
                            "wall_final_s": round(fin["wall_train_s"], 1), "skipped": len(fin["skipped_steps"])}))
        log(json.dumps({"regime": regime, "regime_wall_s": time.perf_counter() - t_reg}))


# ---------------------------------------------------------------- inspection (approach 4 vs approach 3)
@torch.no_grad()
def drift(regime: str) -> dict:
    f, k = REGIMES[regime]
    m_b, m = choose_lattices(DT)
    r = derived_ranges()
    a = make_net(f, k, dtype=torch.float64)
    b = load_trained(4, regime).double()
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())

    def rel(x, y):
        nx = float(torch.linalg.norm(x))
        return float(torch.linalg.norm(y - x)) / nx if nx > 0 else None

    per_tensor = {n: {"rel_change": rel(pa[n], pb[n]), "max_abs_change": float((pb[n] - pa[n]).abs().max()),
                      "handbuilt_norm": float(torch.linalg.norm(pa[n]))} for n in pa}
    ra, rb = D_A * DT / DX**2, D_B * DT / DX**2
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    centre = (lap == -4).double()
    wl = b.lin.weight
    # hinge banks: breakpoint = -bias / weight on the bank's own input, shift in units of the lattice spacing
    sg_b, t_b, _ = bank(*r["B"], m_b)
    sg_s, _, _ = bank(*r["s"], m)
    k_s = sg_s.size
    wsq_a, wsq_b = a.sq.weight[:, :, 0, 0], b.sq.weight[:, :, 0, 0]
    bp_a = -a.sq.bias[2:] / wsq_a[2:, 1]
    bp_b = -b.sq.bias[2:] / wsq_b[2:, 1]
    wp_a, wp_b = a.prod.weight[:, :, 0, 0], b.prod.weight[:, :, 0, 0]
    own = torch.cat([torch.zeros(k_s, dtype=torch.long), torch.ones(wp_a.shape[0] - k_s, dtype=torch.long)])
    ar = torch.arange(wp_a.shape[0])
    bpp_a = -a.prod.bias / wp_a[ar, own]
    bpp_b = -b.prod.bias / wp_b[ar, own]
    # pointwise dynamics on constant fields (Laplacian of a constant is 0): net(c) - c vs the coarse scheme
    def const_err(alo, ahi, blo, bhi, n=41):
        A, B = torch.meshgrid(torch.linspace(alo, ahi, n, dtype=torch.float64),
                              torch.linspace(blo, bhi, n, dtype=torch.float64), indexing="ij")
        A, B = A.reshape(-1), B.reshape(-1)
        x = torch.stack([A, B], 1)[:, :, None, None].expand(-1, 2, 3, 3).contiguous()
        ex = torch.stack([DT * (f * (1 - A) - A * B**2), DT * (A * B**2 - (f + k) * B)], 1)
        ea = (a(x) - x)[:, :, 1, 1] - ex
        eb = (b(x) - x)[:, :, 1, 1] - ex
        return {"max_abs_update": float(ex.abs().max()),
                "approach3_max_abs_err": float(ea.abs().max()), "approach4_max_abs_err": float(eb.abs().max()),
                "approach4_rms_err": float(eb.pow(2).mean().sqrt()),
                "approach4_rms_err_rel_to_rms_update": float(eb.pow(2).mean().sqrt() / ex.pow(2).mean().sqrt())}

    return {
        "regime": regime,
        "rel_change_all_params": rel(torch.cat([p.flatten() for p in a.parameters()]),
                                     torch.cat([p.flatten() for p in b.parameters()])),
        "per_tensor": per_tensor,
        "lin": {
            "exact_A_from_A_over_r_A": ((a.lin.weight[0, 0] + DT * f * centre) / ra).tolist(),
            "trained_A_from_A_over_r_A": ((wl[0, 0] + DT * f * centre) / ra).tolist(),
            "exact_B_from_B_over_r_B": ((a.lin.weight[1, 1] + DT * (f + k) * centre) / rb).tolist(),
            "trained_B_from_B_over_r_B": ((wl[1, 1] + DT * (f + k) * centre) / rb).tolist(),
            "rel_change_A_from_A": rel(a.lin.weight[0, 0], wl[0, 0]),
            "rel_change_B_from_B": rel(a.lin.weight[1, 1], wl[1, 1]),
            "cross_kernels_max_abs_over_r_A": float(torch.cat([wl[0, 1].flatten(), wl[1, 0].flatten()]).abs().max() / ra),
            "kernel_sums_trained": [float(wl[0, 0].sum()), float(wl[1, 1].sum())],
            "kernel_sums_exact": [-DT * f, -DT * (f + k)],
            "bias_trained": b.lin.bias.tolist(), "bias_exact": a.lin.bias.tolist(),
        },
        "sq": {
            "A_pair_weights_trained": wsq_b[:2].tolist(), "A_pair_bias_trained": b.sq.bias[:2].tolist(),
            "B_hinge_weight_max_abs_dev_from_handbuilt": float((wsq_b[2:, 1] - wsq_a[2:, 1]).abs().max()),
            "B_hinges_weight_on_A_max_abs": float(wsq_b[2:, 0].abs().max()),
            "B_hinges_weight_on_A_mean_abs": float(wsq_b[2:, 0].abs().mean()),
            "B_hinge_sign_flips": int((torch.sign(wsq_b[2:, 1]) != torch.sign(wsq_a[2:, 1])).sum()),
            "B_breakpoint_shift_over_h_B_max": float(((bp_b - bp_a).abs() * m_b).max()),
            "B_breakpoint_shift_over_h_B_mean": float(((bp_b - bp_a).abs() * m_b).mean()),
            "h_B": 1.0 / m_b,
        },
        "mix": {"rel_change": rel(a.mix.weight, b.mix.weight), "bias_trained": b.mix.bias.tolist()},
        "prod": {
            "own_input_weight_max_abs_dev": float((wp_b[ar, own] - wp_a[ar, own]).abs().max()),
            "cross_input_weight_max_abs": float(wp_b[ar, 1 - own].abs().max()),
            "sign_flips": int((torch.sign(wp_b[ar, own]) != torch.sign(wp_a[ar, own])).sum()),
            "breakpoint_shift_over_h_max": float(((bpp_b - bpp_a).abs() * m).max()),
            "breakpoint_shift_over_h_mean": float(((bpp_b - bpp_a).abs() * m).mean()),
            "h": 1.0 / m,
        },
        "out": {"rel_change": rel(a.out.weight, b.out.weight), "bias_trained": b.out.bias.tolist()},
        "pointwise_on_constant_fields": {
            "box": const_err(A_RANGE[0], A_RANGE[1], B_RANGE[0], B_RANGE[1]),
            "unit_square_A_B_in_0_1": const_err(0.0, 1.0, 0.0, 1.0),
        },
    }


def cmd_inspect(regimes=None) -> list:
    cfg = load_cfg()
    regimes = regimes or [g for g in cfg["regimes"] if (MODELS[4] / f"{g}.pt").exists()]
    out = [drift(g) for g in regimes]
    print(json.dumps(out, indent=1))
    return out


def sanitize(obj, path: str = "", found: list | None = None):
    """Non-finite floats (diverged rollouts) -> None, so runs.jsonl stays strict JSON; their paths are listed."""
    if isinstance(obj, float) and not math.isfinite(obj):
        found.append({"field": path, "value": str(obj)})
        return None
    if isinstance(obj, dict):
        return {k: sanitize(v, f"{path}.{k}" if path else k, found) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v, f"{path}[{i}]", found) for i, v in enumerate(obj)]
    return obj


def cmd_record(meta: dict, regimes: list[str] | None = None):
    from src.eval.records import append, hardware

    cfg = load_cfg()
    regimes = regimes or cfg["regimes"]
    done = [g for g in regimes if all((MODELS[ap] / f"{g}_summary.json").exists() for ap in cfg["approaches"])]
    drifts = {d["regime"]: d for d in cmd_inspect(done)}
    for regime in done:
        for ap in cfg["approaches"]:
            sp = MODELS[ap] / f"{regime}_summary.json"
            if not sp.exists():
                print(json.dumps({"not_trained": [ap, regime]}))
                continue
            s = json.loads(sp.read_text())
            net = load_trained(ap, regime)
            total, nonzero = count_params(net)
            fl = flops_per_point(net)
            v, b = s["val"], s["approach3_untrained_val_float32"]
            tf = s["train_flops"]
            steps_total = s["steps"]["sweep"] + s["steps"]["final"]
            wall_train = s["wall_s"]["sweep_train"] + s["wall_s"]["final_train"]
            keys = ("nrmse_step", "vrmse_step", "nrmse_step_t0", "vrmse_step_t0", "nrmse_rollout", "vrmse_rollout",
                    "vrmse_rollout_1_5", "vrmse_rollout_6_12", "vrmse_rollout_13_30", "stable_horizon",
                    "vrmse_horizon", "long_finite", "vrmse_t1000", "nrmse_t1000")
            rec = {
                "approach": ap, "variant": cfg["variant"],
                "label": ("approach 3 (weight-space programmed) post-trained by gradient descent, rollout objective"
                          if ap == 4 else "approach 3's architecture from PyTorch default random init, rollout objective"),
                "test_case": "gray_scott_2d", "params": {"regime": regime, "f": s["f"], "k": s["k"], "d_A": D_A,
                                                         "d_B": D_B},
                "grid": N, "dt": DT, "coarsening": 1, "substeps_per_snapshot": SUB,
                "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                "note": "test-set metrics left to the evaluation session; val_* fields are on the validation split "
                        "(10 trajectories, seed 1000 r + 1), computed with the plain GrayScottNet module in float32",
                **{f"val_{kk}": v[kk] for kk in keys},
                "val_box_rollout_30": v["box_rollout_30"], "val_box_rollout_100": v["box_rollout_100"],
                "val_metric_definition": "Gray-Scott evaluation protocol of docs/PLAN.md on the validation split: "
                                         "one step = one snapshot = 10 sub-steps; step metrics teacher-forced from "
                                         "levels 0..99; rollout metrics from t = 0 over 30 snapshots; long rollout "
                                         "to t = 1000; box = hinge approximation box A in [-0.5, 1.7], B in "
                                         "[-0.7, 2.2], tracked at every sub-step",
                "approach3_untrained_val_float32": {kk: b[kk] for kk in keys},
                "selected_checkpoint_step": s["selected_step"],
                "selection_metric": {"fused_kernels": s["selection_metric_fused"],
                                     "plain_module": s["selection_metric_module"],
                                     "definition": cfg["selection"]},
                "checkpoints_final_run": s["final"]["checkpoints"],
                "architecture": f"x + Conv2d(2,2,3,circular)(x) + Conv2d({s['hidden_prod']},2,1)(ReLU(Conv2d(2,"
                                f"{s['hidden_prod']},1)(Conv2d({s['hidden_sq']},2,1)(ReLU(Conv2d(2,"
                                f"{s['hidden_sq']},1)(x)))))) (src.build.gray_scott_wsp.GrayScottNet)",
                "init": s["init"],
                "lr_sweep": [{"lr": x["lr"], "steps": x["steps_done"], "best_trained_step": x["best_trained_step"],
                              "val_vrmse_rollout30_best_trained": x["best_trained_val_vrmse_rollout30"],
                              "checkpoints": x["checkpoints"], "skipped_steps": len(x["skipped_steps"])}
                             for x in s["sweep"]],
                "lr_chosen": s["lr"],
                "params_total": total, "params_nonzero": nonzero,
                "flops_per_time_unit": fl["dense"] * N * N * round(1 / DT),
                "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * N * N * round(1 / DT),
                "flops_method": "analytic per grid point per sub-step (src.build.gray_scott_wsp.flops_per_point) x "
                                "4096 points x 1 sub-step per time unit; same architecture as approach 3",
                "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                                   "training_process_max_rss": s["max_rss_mb"],
                                   "training_mps_driver_allocated": s["mps_driver_allocated_mb"],
                                   "note": "inference analytic as in approach 3 (plain module); training: max RSS / "
                                           "MPS driver memory of the training process (fused kernels store no "
                                           "hidden activations; several models trained in one process)"},
                "wallclock_s_per_time_unit": None,
                "wallclock_note": "inference timing left to the evaluation session (machine shared with a JAX "
                                  "training session)",
                "build_cost": None,
                "training_cost": {
                    "steps_total": steps_total, "steps_lr_sweep": s["steps"]["sweep"],
                    "steps_final": s["steps"]["final"], "batch_size": s["batch_size"],
                    "lr_sweep": f"{len(cfg['lr_grid'])} x {cfg['sweep_steps']} steps, lr in {cfg['lr_grid']}, "
                                f"chosen per (approach, regime)",
                    "lr": s["lr"],
                    "unroll_curriculum": cfg["unroll_curriculum"], "unroll_curriculum_note": cfg["unroll_curriculum_note"],
                    "optimizer": cfg["optimizer"], "schedule": cfg["schedule"], "loss": cfg["loss"],
                    "sampling": cfg["sampling"], "selection": cfg["selection"], "nonfinite_rule": cfg["nonfinite_rule"],
                    "skipped_steps_final": len(s["final"]["skipped_steps"]),
                    "flops_by_phase": tf, "flops_total": tf["sweep"]["total"] + tf["final"]["total"],
                    "flops_checkpoint_evals": s["eval_flops_checkpointing"],
                    "n_checkpoint_evals": s["n_checkpoint_evals"],
                    "flops_method": "analytic model FLOPs, summed exactly over optimizer steps with each step's "
                                    "unroll m: forward = dense FLOPs per point x 4096 x batch x 10 sub-steps x m; "
                                    "backward = 2 x forward (one GEMM-equivalent each for input and weight "
                                    "gradients); loss = 3 FLOPs per predicted value; Adam = 12 FLOPs per parameter "
                                    "per step. Validation-selection rollouts (10 x 300 sub-steps, forward only) "
                                    "listed separately. The fused kernels recompute the hidden pre-activations "
                                    "in the backward pass; executed FLOPs are therefore somewhat higher than the "
                                    "model count",
                    "wallclock_s_train": wall_train, "wallclock_s_by_phase": s["wall_s"],
                    "wallclock_s_total_incl_evals": wall_train + s["wall_s"]["checkpoint_evals"]
                                                    + s["wall_s"]["final_val_eval_module"],
                    "device": f"{s['device']} ({hardware()}), torch {torch.__version__}",
                    "implementation": cfg["implementation"], "fused_vs_module_selftest": s["fused_vs_module_selftest"],
                    "dtype": "float32", "torch_num_threads": cfg["torch_num_threads"],
                    "n_train_trajectories": s["n_train_trajectories"],
                    "n_train_windows_m1": s["n_train_trajectories"] * (N_LEVELS - 1),
                    "n_val_trajectories_for_selection": s["n_val_trajectories"],
                    "budget_rule": "identical for approaches 4 and 5: same steps incl. sweep, batch, optimizer, "
                                   "schedule, unroll curriculum, LR grid, batch sequence and selection rule",
                    "loss_history_every50_final": s["final"]["loss_history_every50"],
                },
                "llm_settings": meta.get("llm_settings"),
                "provenance": {"seed": {"init": s["seed_init"], "batch": s["seed_batch"]},
                               "config": s["config"], "weights": s["weights"] + " (gitignored)",
                               "script": "src/train/posttrain_gray_scott.py", "kernels": "src/train/hinge_mps.py"},
            }
            if ap == 4:
                rec["weight_drift_vs_approach3"] = drifts[regime]
            found = []
            rec = sanitize(rec, "", found)
            if found:
                rec["nonfinite_fields"] = {"note": "non-finite values (diverged rollouts: inf / nan) stored as null; "
                                                   "originals listed here", "fields": found}
            append(rec)
            print(json.dumps({"appended": [ap, regime]}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--n", type=int, default=20)
    r = sub.add_parser("run")
    r.add_argument("--regimes", default=None)
    r.add_argument("--approaches", default="4,5")
    sub.add_parser("inspect")
    rc = sub.add_parser("record")
    rc.add_argument("--meta", default="{}")
    rc.add_argument("--regimes", default=None, help="comma list; only regimes with both approaches finished")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    set_config(a.config)
    if a.cmd == "time":
        cmd_time(a.n)
    elif a.cmd == "run":
        regs = a.regimes.split(",") if a.regimes else load_cfg()["regimes"]
        cmd_run(regs, [int(x) for x in a.approaches.split(",")])
    elif a.cmd == "inspect":
        cmd_inspect()
    else:
        cmd_record(json.loads(a.meta), a.regimes.split(",") if a.regimes else None)


if __name__ == "__main__":
    main()
