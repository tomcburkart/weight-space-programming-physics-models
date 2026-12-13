"""Approaches 4 and 5 for Fisher-KPP 1D, v2: rollout objective (brief: briefs/posttrain_fisher_kpp_v2.md).

Changes against v1 (src/train/posttrain_fisher_kpp.py, reused wherever possible), applied identically to approaches
4 and 5:
- loss: unrolled (autoregressive) MSE over m steps with gradients through the rollout, curriculum m = 1 -> 5 -> 20;
- model selection: validation 200-step rollout nRMSE every 500 steps including step 0, best checkpoint kept;
- LR sweep over {1e-3, 1e-4, 1e-5, 1e-6} (1,000-step runs, ranked on validation rollout), plus one readout-LR check
  (readout layer at 0.1 x LR); approach 4 decides the parameter-group rule, approach 5 uses the same rule;
- same batch size and batch-index sequence as v1; FLOPs counted per step with the unroll length.
The test split is never opened (load_split from v1 refuses it).

Usage (repo root):
  uv run python -m src.train.posttrain_fisher_kpp_v2 run [--pairs i,j] [--approaches 4,5]
  uv run python -m src.train.posttrain_fisher_kpp_v2 inspect
  uv run python -m src.train.posttrain_fisher_kpp_v2 record --meta JSON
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

from src.build.fisher_kpp_wsp import DT, N_STEPS, NX, FisherKPPNet, build_model, choose_intervals, count_params, \
    flops_per_point, make_net, memory_mb
from src.eval import metrics
from src.train import posttrain_fisher_kpp as v1
from src.train.posttrain_fisher_kpp import DTYPE, batch_indices, device, evaluate, initial_net, load_split, sync, tag

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src" / "train" / "configs" / "posttrain_fisher_kpp_v2.json"
MODELS = {4: ROOT / "data" / "models" / "approach4_v2", 5: ROOT / "data" / "models" / "approach5_v2"}


def load_cfg() -> dict:
    return json.loads(CONFIG.read_text())


def unroll_at(step: int, steps: int, curriculum: list) -> int:
    m = curriculum[0][1]
    for frac, mm in curriculum:
        if step >= frac * steps:
            m = mm
    return m


@torch.no_grad()
def val_rollout(net: FisherKPPNet, u_val_t: torch.Tensor, u_val_ref: np.ndarray) -> float:
    """Mean 200-step rollout nRMSE from t = 0 over all validation trajectories (selection metric)."""
    x = u_val_t[:, 0][:, None, :]
    roll = []
    for _ in range(N_STEPS):
        x = net(x)
        roll.append(x[:, 0])
    roll = torch.stack(roll, 1).cpu().double().numpy()
    r = float(metrics.nrmse_per_time(roll, u_val_ref).mean())
    return r if math.isfinite(r) else float("inf")


def make_opt(net: FisherKPPNet, lr: float, readout_factor: float, steps: int):
    opt = torch.optim.Adam([{"params": [net.conv1.weight, net.conv1.bias], "lr": lr},
                            {"params": [net.conv2.weight, net.conv2.bias], "lr": lr * readout_factor}])
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)


def train_v2(init: FisherKPPNet, u_train: torch.Tensor, u_val_t: torch.Tensor, u_val_ref: np.ndarray, lr: float,
             readout_factor: float, steps: int, cfg: dict, dev: str) -> dict:
    """Unrolled-MSE training with validation-rollout checkpointing every eval_every steps (step 0 included)."""
    batch, every, cur = cfg["batch_size"], cfg["eval_every"], cfg["unroll_curriculum"]
    net = copy.deepcopy(init).to(dev).train()
    opt, sched = make_opt(net, lr, readout_factor, steps)
    ii, tt = batch_indices(u_train.shape[0], steps, batch, cfg["seed_batch"])
    ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
    ms = [unroll_at(s, steps, cur) for s in range(steps)]
    ckpts, best, hist, acc, n_acc = [], None, [], torch.zeros((), device=dev), 0
    wall_train = wall_eval = 0.0
    steps_done, diverged_at = 0, None

    def checkpoint(s):
        nonlocal best, wall_eval
        sync(dev)
        t0 = time.perf_counter()
        r = val_rollout(net.eval(), u_val_t, u_val_ref)
        net.train()
        wall_eval += time.perf_counter() - t0
        ckpts.append({"step": s, "val_nrmse_rollout": r})
        if best is None or r < best["val_nrmse_rollout"]:
            best = {"step": s, "val_nrmse_rollout": r,
                    "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
        return r

    checkpoint(0)
    for s in range(steps):
        m = ms[s]
        sync(dev)
        t0 = time.perf_counter()
        start = (tt[s] * (N_STEPS + 1 - m)) // N_STEPS
        idx = start[:, None] + torch.arange(m + 1, device=dev)[None, :]
        traj = u_train[ii[s][:, None], idx]                      # (batch, m + 1, NX)
        x = traj[:, 0][:, None, :]
        loss = 0.0
        for k in range(1, m + 1):
            x = net(x)
            loss = loss + torch.mean((x[:, 0] - traj[:, k]) ** 2)
        loss = loss / m
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        acc, n_acc = acc + loss.detach(), n_acc + 1
        steps_done = s + 1
        if steps_done % 100 == 0:
            hist.append({"step": steps_done, "m": m, "loss": float(acc) / n_acc})
            acc, n_acc = torch.zeros((), device=dev), 0
        sync(dev)
        wall_train += time.perf_counter() - t0
        if steps_done % every == 0 or steps_done == steps:
            r = checkpoint(steps_done)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                diverged_at = steps_done      # parameters non-finite: nothing left to train, stop the run
                break
    net.load_state_dict(best["state"])
    best_trained = min((c for c in ckpts if c["step"] > 0), key=lambda c: c["val_nrmse_rollout"])
    return {"net": net, "lr": lr, "readout_factor": readout_factor, "steps_planned": steps,
            "steps_done": steps_done, "diverged_at": diverged_at, "unroll_per_step": ms[:steps_done],
            "best_step": best["step"], "best_val_nrmse_rollout": best["val_nrmse_rollout"],
            "best_trained_step": best_trained["step"], "best_trained_val_nrmse_rollout": best_trained["val_nrmse_rollout"],
            "checkpoints": ckpts, "loss_history_every100": hist, "wall_train_s": wall_train, "wall_eval_s": wall_eval}


def flops_fwd_per_sample_step(net: FisherKPPNet) -> int:
    return flops_per_point(net)["dense"] * NX


def train_flops(net: FisherKPPNet, unrolls: list[int], batch: int) -> dict:
    """Exact sum over optimizer steps of the analytic per-step cost with that step's unroll length."""
    fwd = flops_fwd_per_sample_step(net)
    total, _ = count_params(net)
    sum_m = int(sum(unrolls))
    fw = fwd * batch * sum_m
    loss = 3 * NX * batch * sum_m                       # difference, square, accumulate per predicted point
    adam = 12 * total * len(unrolls)
    return {"forward": fw, "backward_est": 2 * fw, "loss": loss, "adam_est": adam, "total": 3 * fw + loss + adam,
            "sum_unroll": sum_m, "n_steps": len(unrolls)}


def eval_flops(net: FisherKPPNet, n_val: int, n_checkpoints: int) -> int:
    return flops_fwd_per_sample_step(net) * n_val * N_STEPS * n_checkpoints


def strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("net", "unroll_per_step")}


# ---------------------------------------------------------------- run
def cmd_run(pair_ids: list[int], approaches: list[int]):
    cfg = load_cfg()
    dev = device()
    for pi in pair_ids:
        nu, rho = cfg["pairs"][pi]
        t_pair = time.perf_counter()
        u_train = torch.as_tensor(load_split("train", nu, rho), device=dev)
        u_val = load_split("val", nu, rho)
        u_val_t, u_val_ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
        base = evaluate(make_net(nu, rho, dtype=torch.float64).to(DTYPE), u_val, dev)
        print(json.dumps({"pair": [nu, rho], "approach3_untrained_val_float32": {
            "step": base["nrmse_step"], "rollout": base["nrmse_rollout"]}}), flush=True)
        decision4 = None
        for ap in approaches:
            init = initial_net(ap, nu, rho, cfg["seed_init_approach5"])
            sweep = []
            for lr in cfg["lr_grid"]:
                res = train_v2(init, u_train, u_val_t, u_val_ref, lr, 1.0, cfg["sweep_steps"], cfg, dev)
                sweep.append(res)
                print(json.dumps({"approach": ap, "pair": [nu, rho], "sweep_lr": lr,
                                  "best_trained": [res["best_trained_step"], res["best_trained_val_nrmse_rollout"]],
                                  "ckpts": [round(c["val_nrmse_rollout"], 6) for c in res["checkpoints"]],
                                  "wall": round(res["wall_train_s"], 1)}), flush=True)
            lr = min(sweep, key=lambda r: r["best_trained_val_nrmse_rollout"])["lr"]
            rc = cfg["readout_check"]
            ref = next(r for r in sweep if r["lr"] == lr)
            chk = train_v2(init, u_train, u_val_t, u_val_ref, lr, rc["readout_lr_factor"], rc["steps"], cfg, dev)
            helps = chk["best_trained_val_nrmse_rollout"] < ref["best_trained_val_nrmse_rollout"]
            if ap == 4:
                decision4 = helps
            if decision4 is None:
                raise RuntimeError("approach 5 needs approach 4's readout decision: run approaches 4,5 together")
            factor = rc["readout_lr_factor"] if decision4 else 1.0
            print(json.dumps({"approach": ap, "pair": [nu, rho], "lr": lr, "readout_check": [
                ref["best_trained_val_nrmse_rollout"], chk["best_trained_val_nrmse_rollout"]], "helps": helps,
                "readout_factor_used": factor}), flush=True)
            fin = train_v2(init, u_train, u_val_t, u_val_ref, lr, factor, cfg["final_steps"], cfg, dev)
            net = fin["net"]
            val = evaluate(net, u_val, dev)
            out_dir = MODELS[ap]
            out_dir.mkdir(parents=True, exist_ok=True)
            wpath = out_dir / f"{tag(nu, rho)}.pt"
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, wpath)
            total, nonzero = count_params(net)
            runs = sweep + [chk, fin]
            tf = {name: train_flops(net, r["unroll_per_step"], cfg["batch_size"]) for name, r in
                  [("sweep", None), ("readout_check", chk), ("final", fin)] if r is not None}
            tfs = [train_flops(net, r["unroll_per_step"], cfg["batch_size"]) for r in sweep]
            tf["sweep"] = {k: sum(t[k] for t in tfs) for k in tfs[0]}
            n_ck = sum(len(r["checkpoints"]) for r in runs)
            summary = {
                "variant": cfg["variant"], "approach": ap, "nu": nu, "rho": rho, "hidden": net.conv1.out_channels,
                "n_intervals": net.conv1.out_channels - 2, "device": dev, "dtype": "float32",
                "weights": str(wpath.relative_to(ROOT)), "config": str(CONFIG.relative_to(ROOT)),
                "seed_init": cfg["seed_init_approach5"] if ap == 5 else None, "seed_batch": cfg["seed_batch"],
                "init": "src.build.fisher_kpp_wsp.make_net (closed form, cast to float32)" if ap == 4
                        else f"build_model(K) PyTorch default init, torch.manual_seed({cfg['seed_init_approach5']})",
                "batch_size": cfg["batch_size"], "lr": lr, "readout_lr_factor": factor,
                "readout_check": {"lr": lr, "factor": rc["readout_lr_factor"],
                                  "val_rollout_factor1": ref["best_trained_val_nrmse_rollout"],
                                  "val_rollout_factor": chk["best_trained_val_nrmse_rollout"],
                                  "helps_this_approach": helps, "decision_from_approach4": decision4},
                "sweep": [strip(r) for r in sweep], "readout_check_run": strip(chk), "final": strip(fin),
                "selected_step": fin["best_step"], "val": val, "approach3_untrained_val_float32": base,
                "steps": {"sweep": sum(r["steps_done"] for r in sweep), "readout_check": chk["steps_done"],
                          "final": fin["steps_done"]},
                "train_flops": tf, "eval_flops_checkpointing": eval_flops(net, u_val.shape[0], n_ck),
                "n_checkpoint_evals": n_ck,
                "wall_s": {"sweep_train": sum(r["wall_train_s"] for r in sweep), "readout_check_train":
                           chk["wall_train_s"], "final_train": fin["wall_train_s"],
                           "checkpoint_evals": sum(r["wall_eval_s"] for r in runs)},
                "params_total": total, "params_nonzero": nonzero, "n_train_trajectories": int(u_train.shape[0]),
                "n_val_trajectories": int(u_val.shape[0]),
                "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                "mps_driver_allocated_mb": torch.mps.driver_allocated_memory() / 2**20 if dev == "mps" else None,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            (out_dir / f"{tag(nu, rho)}_summary.json").write_text(json.dumps(summary, indent=1))
            print(json.dumps({"approach": ap, "pair": [nu, rho], "lr": lr, "readout_factor": factor,
                              "selected_step": fin["best_step"], "val_step": val["nrmse_step"],
                              "val_rollout": val["nrmse_rollout"], "stable_horizon": val["stable_horizon"],
                              "range": val["rollout_range"], "wall_final_s": round(fin["wall_train_s"], 1),
                              "diverged_at": fin["diverged_at"]}), flush=True)
        print(json.dumps({"pair": [nu, rho], "pair_wall_s": time.perf_counter() - t_pair}), flush=True)


# ---------------------------------------------------------------- inspect / record
@contextlib.contextmanager
def v2_models():
    """Point v1's weight loader (used by v1.drift) at the v2 weight directories."""
    old = v1.MODELS
    v1.MODELS = MODELS
    try:
        yield
    finally:
        v1.MODELS = old


def cmd_inspect() -> list:
    cfg = load_cfg()
    with v2_models():
        out = [v1.drift(nu, rho) for nu, rho in cfg["pairs"]]
    print(json.dumps(out, indent=1))
    return out


def load_v1_summary(ap: int, nu: float, rho: float) -> dict | None:
    p = v1.MODELS[ap] / f"{tag(nu, rho)}_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_record(meta: dict):
    from src.eval.records import append, hardware

    cfg = load_cfg()
    drifts = {(d["nu"], d["rho"]): d for d in cmd_inspect()}
    for nu, rho in cfg["pairs"]:
        for ap in cfg["approaches"]:
            s = json.loads((MODELS[ap] / f"{tag(nu, rho)}_summary.json").read_text())
            with v2_models():
                net = v1.load_trained(ap, nu, rho)
            total, nonzero = count_params(net)
            fl = flops_per_point(net)
            v, b = s["val"], s["approach3_untrained_val_float32"]
            s1 = load_v1_summary(ap, nu, rho)
            steps_total = sum(s["steps"].values())
            tf = s["train_flops"]
            flops_total = sum(t["total"] for t in tf.values())
            wall_train = s["wall_s"]["sweep_train"] + s["wall_s"]["readout_check_train"] + s["wall_s"]["final_train"]
            rec = {
                "approach": ap, "variant": cfg["variant"],
                "label": ("approach 3 (weight-space programmed) post-trained by gradient descent, rollout objective"
                          if ap == 4 else "approach 3's architecture from PyTorch default random init, rollout objective"),
                "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho},
                "grid": NX, "dt": DT, "coarsening": 1,
                "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                "note": "test-set nrmse_step / nrmse_rollout / stable_horizon left to the evaluation session; val_* "
                        "fields are on the validation split (100 traj.); v1 records (one-step loss) stay as they are",
                "val_nrmse_step": v["nrmse_step"], "val_nrmse_step_t0": v["nrmse_step_t0"],
                "val_nrmse_rollout": v["nrmse_rollout"],
                "val_nrmse_rollout_t0.25": v["nrmse_rollout_t0.25"], "val_nrmse_rollout_t0.5": v["nrmse_rollout_t0.5"],
                "val_nrmse_rollout_t1.0": v["nrmse_rollout_t1.0"], "val_stable_horizon": v["stable_horizon"],
                "val_rollout_finite": v["finite"], "val_rollout_range": v["rollout_range"],
                "val_metric_definition": "as v1: nrmse_step teacher-forced one-step nRMSE over all 200 levels; "
                                         "nrmse_rollout 200-step rollout from t = 0, mean over trajectories and steps",
                "approach3_untrained_val_float32": {k: b[k] for k in ("nrmse_step", "nrmse_step_t0", "nrmse_rollout",
                                                                       "nrmse_rollout_t1.0", "stable_horizon")},
                "v1_val": None if s1 is None else {"lr": s1["lr"], "val_nrmse_step": s1["val"]["nrmse_step"],
                                                   "val_nrmse_rollout": s1["val"]["nrmse_rollout"]},
                "selected_checkpoint_step": s["selected_step"],
                "checkpoints_final_run": s["final"]["checkpoints"],
                "architecture": f"u + Conv1d({s['hidden']},1,1)(ReLU(Conv1d(1,{s['hidden']},3,circular)(u)))",
                "init": s["init"],
                "lr_sweep": [{"lr": x["lr"], "steps": x["steps_done"], "best_trained_step": x["best_trained_step"],
                              "val_nrmse_rollout_best_trained": x["best_trained_val_nrmse_rollout"],
                              "checkpoints": x["checkpoints"]} for x in s["sweep"]],
                "lr_chosen": s["lr"], "readout_lr_factor": s["readout_lr_factor"], "readout_check": s["readout_check"],
                "params_total": total, "params_nonzero": nonzero,
                "flops_per_time_unit": fl["dense"] * NX * round(1 / DT),
                "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * NX * round(1 / DT),
                "flops_method": "analytic per grid point per step (src.build.fisher_kpp_wsp.flops_per_point) x 256 "
                                "points x 200 steps; same architecture as approach 3",
                "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                                   "training_process_max_rss": s["max_rss_mb"],
                                   "training_mps_driver_allocated": s["mps_driver_allocated_mb"],
                                   "note": "inference analytic as in approach 3; training: max RSS / MPS driver "
                                           "memory of the training process (models trained in one process)"},
                "wallclock_s_per_time_unit": None,
                "wallclock_note": "inference timing skipped in the training session (machine under load from other "
                                  "sessions); the evaluation session times inference",
                "build_cost": None,
                "training_cost": {
                    "steps_total": steps_total, "steps_lr_sweep": s["steps"]["sweep"],
                    "steps_readout_check": s["steps"]["readout_check"], "steps_final": s["steps"]["final"],
                    "batch_size": s["batch_size"],
                    "lr_sweep": f"{len(cfg['lr_grid'])} x {cfg['sweep_steps']} steps, lr in {cfg['lr_grid']}, "
                                f"plus 1 x {cfg['readout_check']['steps']} readout-LR check",
                    "unroll_curriculum": cfg["unroll_curriculum"], "unroll_curriculum_note": cfg["unroll_curriculum_note"],
                    "optimizer": cfg["optimizer"], "schedule": cfg["schedule"], "loss": cfg["loss"],
                    "sampling": cfg["sampling"], "selection": cfg["selection"],
                    "readout_rule": cfg["readout_check"]["rule"],
                    "flops_by_phase": tf, "flops_total": flops_total,
                    "flops_checkpoint_evals": s["eval_flops_checkpointing"],
                    "n_checkpoint_evals": s["n_checkpoint_evals"],
                    "flops_method": "analytic, summed over optimizer steps with each step's unroll m: forward = "
                                    "dense FLOPs per point x 256 x batch x m; backward = 2 x forward (standard "
                                    "estimate); loss = 3 FLOPs per predicted point; Adam = 12 FLOPs per parameter "
                                    "per step. Checkpoint evaluations (val rollouts, 100 x 200 steps forward) "
                                    "listed separately in flops_checkpoint_evals",
                    "wallclock_s_train": wall_train, "wallclock_s_by_phase": s["wall_s"],
                    "wallclock_s_total_incl_evals": wall_train + s["wall_s"]["checkpoint_evals"],
                    "device": f"{s['device']} ({hardware()})", "dtype": "float32",
                    "n_train_trajectories": s["n_train_trajectories"],
                    "n_val_trajectories_for_selection": s["n_val_trajectories"],
                    "budget_rule": "identical for approaches 4 and 5: same steps incl. sweep and readout check, "
                                   "batch, optimizer, schedule, unroll curriculum, LR grid, batch sequence and "
                                   "selection rule",
                    "loss_history_every100_final": s["final"]["loss_history_every100"],
                },
                "llm_settings": meta.get("llm_settings"),
                "provenance": {"seed": {"init": s["seed_init"], "batch": s["seed_batch"]},
                               "config": s["config"], "weights": s["weights"] + " (gitignored)",
                               "script": "src/train/posttrain_fisher_kpp_v2.py"},
            }
            if ap == 4:
                rec["weight_drift_vs_approach3"] = drifts[(nu, rho)]
            append(rec)
            print(json.dumps({"appended": [ap, nu, rho]}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pairs", default="0,1,2,3")
    r.add_argument("--approaches", default="4,5")
    sub.add_parser("inspect")
    rc = sub.add_parser("record")
    rc.add_argument("--meta", default="{}")
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run([int(x) for x in a.pairs.split(",")], [int(x) for x in a.approaches.split(",")])
    elif a.cmd == "inspect":
        cmd_inspect()
    else:
        cmd_record(json.loads(a.meta))


if __name__ == "__main__":
    main()
