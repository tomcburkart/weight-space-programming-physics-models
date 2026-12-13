"""Phase 5 D3: training the partly programmed reaction networks (brief: briefs/phase5_D3_train.md).

Systems S0 (Fisher-KPP), S1 (spruce budworm), S2 (sine variant) of src/reference/reactions.py; networks of
src/build/reaction_wsp.py (make_net(system, setup)):
  setup 2  diffusion + known summand programmed, learned bank readout trained (starts at zero = known-only model)
  setup 3  diffusion programmed, learned bank readout trained (starts at zero = diffusion only)
  setup 4  setup 3's shapes from PyTorch default init (seed 0), all parameters trained
  setup 5  APEBench FNO and U-Net (approach 6 recipe of phase 1 / C), CPU JAX
For S0 setups 4 and 5 are the C runs at (nu, rho) = (1e-3, 1) (data/models/phase5/a{5,6fno,6unet}_nu0.001_rho1.0_data-N*),
not retrained. Setup 1 needs no training (D2).

Recipe as C (src/train/phase5_budget_data.py, imported): v2 rollout MSE with unroll curriculum m = 1/5/20, Adam +
cosine to 0, batch 32, seed_batch 1, 100,000 steps, validation 200-step rollout nRMSE every 1,000 steps incl. step 0,
best checkpoint kept; float32 on MPS, torch threads 2. LR (no sweep): 1e-3 for every setup (C's approach 5 LR at
(1e-3, 1)); readout factor 1 for setups 2/3 (only the readout trains), 0.1 for setup 4 (as C approach 5 at (1e-3, 1)).
Training subsets: S0 the C subsets of the 1,000 Fisher-KPP trajectories; S1/S2 (100 training trajectories) nested
subsets np.sort(default_rng(subset_seed).permutation(100)[:N]). The test split is never opened.

Usage (repo root):
  uv run python -m src.train.phase5_pp_train time                     # MPS step timing per system and setup
  uv run python -m src.train.phase5_pp_train schedule                 # write results/phase5/schedule_d.json
  uv run python -m src.train.phase5_pp_train queue --name mps         # MPS queue (setups 2-4)
  scripts/run_limited.sh uv run python -m src.train.phase5_pp_train queue --name cpu   # CPU queue (setup 5)
  uv run python -m src.train.phase5_pp_train record | plot         # runs.jsonl records, read-out figures
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import time
import traceback
from pathlib import Path

import numpy as np

from src.reference.reactions import N_STEPS, SYSTEMS
from src.train import phase5_budget_data as pbd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src" / "train" / "configs" / "phase5_pp.json"
SCHEDULE = ROOT / "results" / "phase5" / "schedule_d.json"
OUT = ROOT / "data" / "models" / "phase5_pp"
NX = 256
S0_PAIR = (0.001, 1.0)
LR = 1e-3
FACTOR = {2: 1.0, 3: 1.0, 4: 0.1}
BC_SLOWDOWN = 1.6   # B+C: MPS runs took ~1.6x the timing estimate (CPU job beside it, data gather, evals)


def load_cfg() -> dict:
    return json.loads(CONFIG.read_text())


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def load_split(system: str, split: str) -> np.ndarray:
    """(n, 201, 256) float32; train and val only."""
    if split not in ("train", "val"):
        raise RuntimeError("training session: the test split is never opened")
    if system == "S0":
        from src.train import posttrain_fisher_kpp as v1
        return v1.load_split(split, *S0_PAIR)
    with np.load(ROOT / "data" / SYSTEMS[system].data_file.format(split=split)) as z:
        u = z["u"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    assert meta["system"] == system and meta["split"] == split and u.shape[1:] == (N_STEPS + 1, NX), (meta, u.shape)
    return u


def subset(system: str, n: int, seed: int) -> np.ndarray:
    if system == "S0":
        return pbd.subset(n, seed)                      # C's subsets of the 1,000 Fisher-KPP trajectories
    if n >= 100:
        return np.arange(100)
    return np.sort(np.random.default_rng(seed).permutation(100)[:n])


# ---------------------------------------------------------------- setups 2, 3, 4 (PyTorch, MPS)
def build(system: str, setup: int):
    import torch
    from src.build.reaction_wsp import make_net
    return make_net(system, setup, dtype=torch.float64, seed=0 if setup == 4 else None).to(torch.float32)


def make_opt(net, lr: float, factor: float, steps: int):
    import torch
    body = [p for n, p in net.named_parameters() if p.requires_grad and ".readout." not in n]
    head = [p for n, p in net.named_parameters() if p.requires_grad and ".readout." in n]
    groups = ([{"params": body, "lr": lr}] if body else []) + [{"params": head, "lr": lr * factor}]
    opt = torch.optim.Adam(groups)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)


def train_step(net, opt, sched, u_train, ii_s, tt_s, m: int):
    import torch
    start = (tt_s * (N_STEPS + 1 - m)) // N_STEPS
    ix = start[:, None] + torch.arange(m + 1, device=u_train.device)[None, :]
    traj = u_train[ii_s[:, None], ix]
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
    return loss.detach()


def train_flops(net, unrolls, batch: int) -> dict:
    from src.build.reaction_wsp import flops_per_point
    fwd = flops_per_point(net) * NX
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    sum_m = int(sum(unrolls))
    fw = fwd * batch * sum_m
    loss = 3 * NX * batch * sum_m
    adam = 12 * n_tr * len(unrolls)
    return {"forward": fw, "backward_est": 2 * fw, "loss": loss, "adam_est": adam, "total": 3 * fw + loss + adam,
            "sum_unroll": sum_m, "n_steps": len(unrolls), "params_trainable": n_tr}


def function_readout(net, system: str, setup: int, u_train: np.ndarray) -> dict:
    from src.build.reaction_wsp import read_reaction
    net = net.cpu().double()
    sysm = SYSTEMS[system]
    lo, hi = float(u_train.min()), float(u_train.max())
    u = np.linspace(-0.1, 1.1, 241)
    _, learned = read_reaction(net, "learned", u)
    _, total = read_reaction(net, "total", u)
    target = sysm.R_unknown if setup == 2 else sysm.R_full
    uv = np.linspace(lo, hi, 2001)
    err = read_reaction(net, "learned", uv)[1] - target(uv)
    u01 = np.linspace(0.0, 1.0, 2001)
    err01 = read_reaction(net, "learned", u01)[1] - target(u01)
    return {"u": u.tolist(), "learned": learned.tolist(), "total": total.tolist(),
            "target_of_learned_bank": "R_unknown" if setup == 2 else "R_full",
            "train_u_range": [lo, hi], "train_u_percentiles_1_99": np.percentile(u_train, [1, 99]).tolist(),
            "err_on_visited_range": {"max_abs": float(np.abs(err).max()), "rms": float(np.sqrt(np.mean(err**2)))},
            "err_on_[0,1]": {"max_abs": float(np.abs(err01).max()), "rms": float(np.sqrt(np.mean(err01**2)))}}


def run_net(spec: dict, cfg: dict) -> dict:
    import torch
    from src.build.fisher_kpp_wsp import count_params
    from src.build.reaction_wsp import flops_per_point
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    c2 = v2.load_cfg()
    dev = v1.device()
    d = OUT / spec["id"]
    d.mkdir(parents=True, exist_ok=True)
    system, setup, steps = spec["system"], spec["setup"], spec["steps"]
    idx = subset(system, spec["n_train"], cfg["subset_seed"])
    u_np = load_split(system, "train")[idx]
    u_train = torch.as_tensor(u_np, device=dev)
    u_val = load_split(system, "val")
    u_val_t, u_val_ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
    net = build(system, setup).to(dev).train()
    opt, sched = make_opt(net, spec["lr"], spec["readout_lr_factor"], steps)
    batch, every, save_every, cur = c2["batch_size"], cfg["eval_every"], cfg["save_every"], c2["unroll_curriculum"]
    ii, tt = v1.batch_indices(len(idx), steps, batch, c2["seed_batch"])
    ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
    ms = [v2.unroll_at(s, steps, cur) for s in range(steps)]
    ck = d / "ckpt.pt"
    if ck.exists():
        z = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        sched.load_state_dict(z["sched"])
        st = z["state"]
        st["resumed_at"].append(st["step"])
        print(json.dumps({"resume": spec["id"], "step": st["step"]}), flush=True)
    else:
        st = {"step": 0, "ckpts": [], "best": None, "hist": [], "wall_train": 0.0, "wall_eval": 0.0,
              "diverged_at": None, "resumed_at": [], "started": now()}

    def checkpoint(s):
        v1.sync(dev)
        t0 = time.perf_counter()
        r = v2.val_rollout(net.eval(), u_val_t, u_val_ref)
        net.train()
        st["wall_eval"] += time.perf_counter() - t0
        st["ckpts"].append({"step": s, "val_nrmse_rollout": r})
        if st["best"] is None or r < st["best"]["val_nrmse_rollout"]:
            st["best"] = {"step": s, "val_nrmse_rollout": r,
                          "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}

    def save():
        tmp = d / "ckpt.pt.tmp"
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": st}, tmp)
        tmp.replace(ck)

    if st["step"] == 0 and not st["ckpts"]:
        checkpoint(0)
    acc, n_acc = torch.zeros((), device=dev), 0
    for s in range(st["step"], steps):
        v1.sync(dev)
        t0 = time.perf_counter()
        acc, n_acc = acc + train_step(net, opt, sched, u_train, ii[s], tt[s], ms[s]), n_acc + 1
        done = s + 1
        if done % 100 == 0:
            st["hist"].append({"step": done, "m": ms[s], "loss": float(acc) / n_acc})
            acc, n_acc = torch.zeros((), device=dev), 0
        v1.sync(dev)
        st["wall_train"] += time.perf_counter() - t0
        st["step"] = done
        if done % every == 0 or done == steps:
            checkpoint(done)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                st["diverged_at"] = done
                save()
                break
        if done % save_every == 0 or done == steps:
            save()
            print(json.dumps({"id": spec["id"], "step": done, "val": st["ckpts"][-1]["val_nrmse_rollout"],
                              "best": [st["best"]["step"], st["best"]["val_nrmse_rollout"]],
                              "wall_train": round(st["wall_train"])}), flush=True)
    net.load_state_dict(st["best"]["state"])
    val = v1.evaluate(net, u_val, dev)
    wpath = d / "weights.pt"
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, wpath)
    total, nonzero = count_params(net)
    tf = train_flops(net, ms[:st["step"]], batch)
    fwd = flops_per_point(net) * NX
    trained = [c for c in st["ckpts"] if c["step"] > 0]
    return {
        **{k: spec[k] for k in ("id", "system", "setup", "approach", "variant", "n_train", "steps", "lr",
                                "readout_lr_factor")},
        "train_indices": idx.tolist(), "subset_seed": cfg["subset_seed"],
        "n_hinges_per_bank": net.banks["learned"].hinge.out_channels, "banks": list(net.banks),
        "device": dev, "dtype": "float32", "weights": pbd.rel(wpath), "config": [pbd.rel(CONFIG), pbd.rel(v2.CONFIG)],
        "seed_init": 0 if setup == 4 else None, "seed_batch": c2["seed_batch"], "batch_size": batch,
        "unroll_curriculum": cur, "steps_done": st["step"], "diverged_at": st["diverged_at"],
        "selected_step": st["best"]["step"], "selected_val_nrmse_rollout": st["best"]["val_nrmse_rollout"],
        "best_trained_step": min(trained, key=lambda c: c["val_nrmse_rollout"])["step"] if trained else None,
        "checkpoints": st["ckpts"], "loss_history_every100": st["hist"], "val": val,
        "read_reaction": function_readout(net, system, setup, u_np),
        "train_flops": tf, "eval_flops_checkpointing": fwd * u_val.shape[0] * N_STEPS * len(st["ckpts"]),
        "flops_per_point_step": flops_per_point(net),
        "n_checkpoint_evals": len(st["ckpts"]), "wall_train_s": st["wall_train"], "wall_eval_s": st["wall_eval"],
        "params_total": total, "params_nonzero": nonzero, "n_val_trajectories": int(u_val.shape[0]),
        "resumed_at": st["resumed_at"], "started": st["started"], "finished": now(),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }


# ---------------------------------------------------------------- setup 5 (FNO / U-Net, CPU JAX): C's run_6
def run_fno_unet(spec: dict, cfg: dict) -> dict:
    from src.train import baselines_fisher_kpp as bl
    system = spec["system"]
    pbd.OUT, pbd.CONFIG = OUT, CONFIG
    pbd.subset = lambda n, seed: subset(system, n, seed)
    bl.load_split = lambda split, nu, rho, k=1: load_split(system, split)[:, :, None, :]
    s = pbd.run_6(spec, cfg)
    s.update(system=system, setup=5)
    return s


# ---------------------------------------------------------------- queue
def run_one(spec: dict, cfg: dict) -> None:
    d = OUT / spec["id"]
    if (d / "DONE.json").exists():
        return
    t0 = time.perf_counter()
    print(json.dumps({"start": spec["id"], "time": now()}), flush=True)
    s = run_net(spec, cfg) if spec["setup"] in (2, 3, 4) else run_fno_unet(spec, cfg)
    s["wall_script_s_last_session"] = time.perf_counter() - t0
    pbd.atomic_json(d / "summary.json", s)
    pbd.atomic_json(d / "DONE.json", {"id": spec["id"], "finished": now(), "val_nrmse_rollout": s["val"]["nrmse_rollout"]})
    for f in ("ckpt.pt", "ckpt.eqx"):
        if (d / f).exists():
            (d / f).unlink()
    print(json.dumps({"done": spec["id"], "val_rollout": s["val"]["nrmse_rollout"], "selected_step": s["selected_step"],
                      "wall_train_s": round(s["wall_train_s"])}), flush=True)


def cmd_queue(name: str) -> None:
    cfg = load_cfg()
    sch = json.loads(SCHEDULE.read_text())
    stop = dt.datetime.fromisoformat(sch["stop_starting_after"])
    for spec in sch["queues"][name]:
        if (OUT / spec["id"] / "DONE.json").exists():
            continue
        if dt.datetime.now() > stop and not (OUT / spec["id"]).exists():
            print(json.dumps({"skipped_deadline": spec["id"], "time": now()}), flush=True)
            continue
        try:
            run_one(spec, cfg)
        except Exception:
            print(json.dumps({"failed": spec["id"], "time": now()}), flush=True)
            traceback.print_exc()
    print(json.dumps({"queue_finished": name, "time": now()}), flush=True)


# ---------------------------------------------------------------- timing and schedule
TIMING = ROOT / "results" / "phase5" / "logs" / "d_timing.json"
MPS_COMBOS = [("S0", 2), ("S0", 3), ("S1", 2), ("S1", 3), ("S1", 4), ("S2", 2), ("S2", 3), ("S2", 4)]


def cmd_time(n: int) -> None:
    """The real train_step on real training data (N = 100 subset), per unroll m; plus one validation rollout."""
    import torch
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    cfg, c2, dev = load_cfg(), v2.load_cfg(), v1.device()
    out = {}
    for system, setup in MPS_COMBOS:
        u = torch.as_tensor(load_split(system, "train")[subset(system, 100, cfg["subset_seed"])], device=dev)
        u_val = load_split(system, "val")
        u_val_t, ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
        net = build(system, setup).to(dev).train()
        opt, sched = make_opt(net, LR, FACTOR[setup], 10**6)
        ii, tt = v1.batch_indices(100, n + 3, c2["batch_size"], 0)
        ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
        row = {}
        for m in (1, 5, 20):
            ts = []
            for r in range(n + 3):
                v1.sync(dev)
                t0 = time.perf_counter()
                train_step(net, opt, sched, u, ii[r], tt[r], m)
                v1.sync(dev)
                ts.append(time.perf_counter() - t0)
            row[f"m{m}"] = float(np.median(ts[3:]))
        ts = []
        for _ in range(3):
            v1.sync(dev)
            t0 = time.perf_counter()
            v2.val_rollout(net.eval(), u_val_t, ref)
            ts.append(time.perf_counter() - t0)
        net.train()
        row["val_eval"] = float(np.median(ts))
        row["s_per_100k_train"] = 1e5 * (0.2 * row["m1"] + 0.3 * row["m5"] + 0.5 * row["m20"])
        out[f"{system}_s{setup}"] = row
        print(json.dumps({f"{system}_s{setup}": row}), flush=True)
    TIMING.write_text(json.dumps({"measured": now(), "device": dev, "n_reps": n, "timing": out}, indent=1))


def cmd_schedule(hours: float) -> None:
    cfg = load_cfg()
    tm = json.loads(TIMING.read_text())["timing"]
    steps = cfg["steps"]
    n_ev = steps // cfg["eval_every"] + 1
    launch = dt.datetime.now()
    mps, t = [], 0.0
    for system in ("S1", "S0", "S2"):
        order = [(s, n) for s in (2, 3) for n in (1, 10, 100)] + ([] if system == "S0" else [(4, n) for n in (1, 10, 100)])
        for setup, n in order:
            row = tm[f"{system}_s{setup}"]
            est = BC_SLOWDOWN * (row["s_per_100k_train"] * steps / 1e5 + n_ev * row["val_eval"])
            t += est
            mps.append({"id": f"{system}_s{setup}_N{n}", "system": system, "setup": setup,
                        "approach": 5 if setup == 4 else 4, "variant": f"pp-setup{setup}-N{n}", "n_train": n,
                        "steps": steps, "lr": LR, "readout_lr_factor": FACTOR[setup],
                        "est_s": round(est), "est_end_h": round(t / 3600, 2)})
    bc = json.loads(pbd.SCHEDULE.read_text())["timing"]["cpu"]
    cpu, t = [], 0.0
    for system in ("S1", "S2"):
        for model, key in (("FNO", "fno"), ("U-Net", "unet")):
            for n in (1, 10, 100):
                est = bc[key]["s_per_step"] * steps + n_ev * bc[key]["s_per_val_eval"]
                t += est
                cpu.append({"id": f"{system}_s5{key}_N{n}", "system": system, "setup": 5, "approach": 6,
                            "model": model, "variant": f"pp-setup5-N{n}", "pair": list(S0_PAIR), "n_train": n,
                            "steps": steps, "base_config": f"src/train/configs/fisher_kpp/{key}_nu0.001_rho1.0.json",
                            "est_s": round(est), "est_end_h": round(t / 3600, 2)})
    sch = {
        "created": launch.isoformat(timespec="seconds"),
        "stop_starting_after": (launch + dt.timedelta(hours=hours)).isoformat(timespec="seconds"),
        "target_wallclock_h": hours, "priority": "S1 > S0 > S2; within a system setups 2 and 3 (N = 1, 10, 100) "
        "before setup 4; S0 setups 4 and 5 reuse the C runs (not queued)",
        "subset_seed": cfg["subset_seed"], "eval_every": cfg["eval_every"], "save_every": cfg["save_every"],
        "estimate_rule": f"MPS: measured s per step (curriculum-weighted 0.2 m1 + 0.3 m5 + 0.5 m20) x steps + "
                         f"{n_ev} validation evaluations, times {BC_SLOWDOWN} (B+C runs took ~1.6x their estimate); "
                         "CPU: per-step and per-eval times measured in B+C (same FNO/U-Net, same data shapes)",
        "timing_mps": tm, "timing_cpu_from_bc": bc,
        "mps_total_est_h": mps[-1]["est_end_h"], "cpu_total_est_h": cpu[-1]["est_end_h"],
        "launch": {"mps": "nohup uv run python -m src.train.phase5_pp_train queue --name mps > results/phase5/logs/d_mps.log",
                   "cpu": "nohup scripts/run_limited.sh uv run python -m src.train.phase5_pp_train queue --name cpu "
                          "> results/phase5/logs/d_cpu.log"},
        "queues": {"mps": mps, "cpu": cpu},
    }
    pbd.atomic_json(SCHEDULE, sch)
    print(json.dumps({"stop_starting_after": sch["stop_starting_after"], "mps_total_est_h": sch["mps_total_est_h"],
                      "cpu_total_est_h": sch["cpu_total_est_h"],
                      "mps_beyond_deadline": [q["id"] for q in mps if q["est_end_h"] - q["est_s"] / 3600 > hours]}))


# ---------------------------------------------------------------- records, read-out figures
DETAIL = ROOT / "results" / "phase5" / "D3_train.jsonl"
FIGDIR = ROOT / "docs" / "findings" / "figures"
LLM_SETTINGS = {
    "role": "phase 5 D3 training session (Claude Code subagent) wrote the training code and ran it; setups 2/3 start "
            "from the closed-form D2 build (src/build/reaction_wsp.py), no LLM-written weights in training",
    "model": "claude-opus-5-5", "effort": "not recorded", "max_tokens": "not recorded",
    "claude_code_version": "not recorded", "plan": "subscription", "tools": "enabled",
}
LABEL = {2: "diffusion + known summand programmed, unknown summand learned (hinge-bank readout) by gradient descent",
         3: "diffusion programmed, whole reaction learned (hinge-bank readout) by gradient descent",
         4: "setup 3 architecture (diffusion conv + one hinge bank) from PyTorch default random init, all trained",
         5: "trained by us (APEBench/pdequinox, trainax one-step supervised, phase 1 recipe)"}


def summaries() -> list[dict]:
    sch = json.loads(SCHEDULE.read_text())
    return [json.loads((OUT / q["id"] / "summary.json").read_text()) for qs in sch["queues"].values() for q in qs
            if (OUT / q["id"] / "DONE.json").exists()]


def modified_target(system: str, setup: int, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """True target of the learned bank and its explicit-Euler modified-equation shift (dt/2) R R'."""
    sysm = SYSTEMS[system]
    f = sysm.R_unknown if setup == 2 else sysm.R_full
    e = 1e-6
    rp = (sysm.R_full(u + e) - sysm.R_full(u - e)) / (2 * e)
    return f(u), 0.5 * 0.005 * sysm.R_full(u) * rp


def time_step_share(s: dict) -> dict:
    """RMS of (learned - true) and of (learned - true - (dt/2) R R') on the visited range."""
    import torch
    from src.build.reaction_wsp import read_reaction
    net = build(s["system"], s["setup"]).double()
    net.load_state_dict({k: v.double() if v.is_floating_point() else v
                         for k, v in torch.load(ROOT / s["weights"], map_location="cpu").items()})
    lo, hi = s["read_reaction"]["train_u_range"]
    u = np.linspace(lo, hi, 2001)
    learned = read_reaction(net, "learned", u)[1]
    true, shift = modified_target(s["system"], s["setup"], u)
    d = learned - true
    return {"rms_learned_minus_true": float(np.sqrt(np.mean(d**2))),
            "rms_learned_minus_true_minus_euler_shift": float(np.sqrt(np.mean((d - shift) ** 2))),
            "rms_euler_shift": float(np.sqrt(np.mean(shift**2))),
            "corr_diff_vs_shift": float(np.corrcoef(d, shift)[0, 1])}


def record_net(s: dict, cfg: dict) -> dict:
    from src.build.reaction_wsp import memory_mb
    from src.eval.records import hardware
    from src.reference.reactions import DT
    sysm = SYSTEMS[s["system"]]
    net = build(s["system"], s["setup"])
    tf = s["train_flops"]
    fn = None
    if s["setup"] in (2, 3):
        fn = {k: s["read_reaction"][k] for k in ("target_of_learned_bank", "train_u_range", "err_on_visited_range",
                                                 "err_on_[0,1]")}
        fn["time_step_share"] = time_step_share(s)
    return {
        "approach": s["approach"], "phase": 5, "variant": s["variant"], "run_id": s["id"],
        "label": f"{sysm.label}: {LABEL[s['setup']]}, {s['steps']:,} steps, {s['n_train']} training trajectories",
        "test_case": f"partial_physics_{s['system']}",
        "params": {**sysm.params, "system": sysm.label, "R_known": sysm.known_formula, "R_unknown": sysm.unknown_formula},
        "grid": NX, "dt": DT, "coarsening": 1, "setup": s["setup"], "n_train_trajectories": s["n_train"],
        "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
        "note": "test fields null: the phase 5 evaluation session runs test once; val_* on the validation split",
        **{f"val_{k}": v for k, v in pbd._val_fields(s["val"]).items()},
        "val_nrmse_rollout_step0_checkpoint": s["checkpoints"][0]["val_nrmse_rollout"],
        "learned_function": fn,
        "selection": cfg["selection"], "selected_checkpoint_step": s["selected_step"],
        "params_total": s["params_total"], "params_nonzero": s["params_nonzero"],
        "params_trainable": tf["params_trainable"],
        "flops_per_time_unit": s["flops_per_point_step"] * NX * round(1 / DT),
        "flops_method": "analytic per grid point per step (src.build.reaction_wsp.flops_per_point, dense) x 256 x 200",
        "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                           "training_process_max_rss": s["max_rss_mb"]},
        "wallclock_s_per_time_unit": None, "wallclock_note": "inference timing left to the evaluation session",
        "build_cost": None,
        "training_cost": {
            "steps": s["steps_done"], "steps_planned": s["steps"], "lr_sweep": "none (LR 1e-3, C approach 5 at (1e-3, 1))",
            "lr": s["lr"], "readout_lr_factor": s["readout_lr_factor"], "batch_size": s["batch_size"],
            "unroll_curriculum": s["unroll_curriculum"], "optimizer": "Adam, cosine to 0 (as C)",
            "loss": "unrolled rollout MSE (as C / posttrain_fisher_kpp_v2)",
            "flops_total": tf["total"], "flops_breakdown": tf, "flops_checkpoint_evals": s["eval_flops_checkpointing"],
            "n_checkpoint_evals": s["n_checkpoint_evals"],
            "wallclock_s_train": s["wall_train_s"], "wallclock_s_checkpoint_evals": s["wall_eval_s"],
            "device": f"{s['device']} ({hardware()}), torch threads 2; CPU FNO/U-Net queue ran beside it for the first ~3 h",
            "dtype": "float32", "n_train_trajectories": s["n_train"], "subset_seed": s["subset_seed"],
            "train_indices": s["train_indices"], "n_val_trajectories_for_selection": s["n_val_trajectories"],
        },
        "llm_settings": {**LLM_SETTINGS, "date": s["finished"][:10]},
        "provenance": {"seed": {"init": s["seed_init"], "batch": s["seed_batch"], "subset": s["subset_seed"]},
                       "config": s["config"], "schedule": pbd.rel(SCHEDULE), "weights": s["weights"] + " (gitignored)",
                       "script": "src/train/phase5_pp_train.py", "detail": pbd.rel(DETAIL), "resumed_at": s["resumed_at"]},
    }


def record_cnn(s: dict, cfg: dict) -> dict:
    sysm = SYSTEMS[s["system"]]
    r = pbd.record_6(s, cfg)
    r.update({"variant": s["variant"], "test_case": f"partial_physics_{s['system']}", "setup": 5,
              "params": {**sysm.params, "system": sysm.label, "R_known": sysm.known_formula,
                         "R_unknown": sysm.unknown_formula},
              "label": f"{sysm.label}: {s['model']} {LABEL[5]}, {s['steps']:,} steps, {s['n_train']} training trajectories",
              "val_nrmse_rollout_step0_checkpoint": s["checkpoints"][0]["val_nrmse_rollout"],
              "selection": cfg["selection"],
              "llm_settings": {**LLM_SETTINGS, "date": s["finished"][:10]}})
    r["provenance"].update(schedule=pbd.rel(SCHEDULE), script="src/train/phase5_pp_train.py", detail=pbd.rel(DETAIL))
    return r


def cmd_record() -> None:
    from src.eval.records import RUNS, append
    cfg = load_cfg()
    seen = {json.loads(x).get("run_id") for x in RUNS.read_text().splitlines()} if RUNS.exists() else set()
    for s in summaries():
        if s["id"] in seen:
            continue
        rec = record_net(s, cfg) if s["setup"] in (2, 3, 4) else record_cnn(s, cfg)
        append(rec)
        with DETAIL.open("a") as fh:
            fh.write(json.dumps({"run_id": s["id"], "summary": s}) + "\n")
        print(json.dumps({"appended": s["id"], "val_rollout": s["val"]["nrmse_rollout"],
                          "fn": (rec.get("learned_function") or {}).get("time_step_share")}), flush=True)


THEMES = {
    "light": {"bg": "#fbfaf7", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "axis": "#c3c2b7", "shade": "#ecebe5", "N": {1: "#86b6ef", 10: "#3987e5", 100: "#1c5cab"}},
    "dark": {"bg": "#16181a", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "axis": "#383835", "shade": "#24272a", "N": {1: "#256abf", 10: "#5598e7", 100: "#9ec5f4"}},
}


def cmd_plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = {(s["system"], s["setup"], s["n_train"]): s for s in summaries() if s["setup"] in (2, 3)}
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for system in ("S0", "S1", "S2"):
        sysm = SYSTEMS[system]
        for theme, th in THEMES.items():
            plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                 "text.color": th["ink"], "axes.labelcolor": th["ink2"], "xtick.color": th["muted"],
                                 "ytick.color": th["muted"], "axes.edgecolor": th["axis"]})
            fig, axs = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
            fig.patch.set_facecolor(th["bg"])
            for j, setup in enumerate((2, 3)):
                top, bot = axs[0, j], axs[1, j]
                for ax in (top, bot):
                    ax.set_facecolor(th["bg"])
                    ax.grid(True, color=th["grid"], lw=0.6)
                    ax.set_axisbelow(True)
                lo, hi = runs[(system, setup, 1)]["read_reaction"]["train_u_range"]
                for ax in (top, bot):
                    ax.axvspan(lo, hi, color=th["shade"], lw=0, zorder=0)
                u = np.linspace(0.0, 1.0, 1001)
                true, shift = modified_target(system, setup, u)
                top.plot(u, true, color=th["ink"], lw=1.5, ls=(0, (4, 3)), zorder=3)
                bot.plot(u, shift, color=th["muted"], lw=1.5, ls=(0, (1, 2)), zorder=3)
                bot.axhline(0, color=th["axis"], lw=1)
                for n in (1, 10, 100):
                    rr = runs[(system, setup, n)]["read_reaction"]
                    ug, lg = np.asarray(rr["u"]), np.asarray(rr["learned"])
                    m = (ug >= 0) & (ug <= 1)
                    t_g, _ = modified_target(system, setup, ug[m])
                    top.plot(ug[m], lg[m], color=th["N"][n], lw=2, zorder=2)
                    bot.plot(ug[m], lg[m] - t_g, color=th["N"][n], lw=2, zorder=2)
                what = f"unknown summand {sysm.unknown_formula}" if setup == 2 else "full reaction R(u)"
                top.set_title(f"setup {setup}: learned {what}", loc="left", color=th["ink"], fontsize=10)
                top.set_ylabel("R(u)")
                bot.set_ylabel("learned - true")
                bot.set_xlabel("u")
                bot.set_xlim(0, 1)
            handles = ([Line2D([], [], color=th["N"][n], lw=2, label=f"N = {n}") for n in (1, 10, 100)]
                       + [Line2D([], [], color=th["ink"], lw=1.5, ls=(0, (4, 3)), label="true term"),
                          Line2D([], [], color=th["muted"], lw=1.5, ls=(0, (1, 2)),
                                 label="Euler shift (dt/2) R R'"),
                          matplotlib.patches.Patch(color=th["shade"], label="u-range visited by training data")])
            fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8,
                       labelcolor=th["ink2"])
            fig.suptitle(f"{system} {sysm.label}: learned reaction read from the weights (selected checkpoint, "
                         f"validation selection)", x=0.01, ha="left", color=th["ink"], fontsize=11)
            fig.tight_layout(rect=(0, 0.05, 1, 0.97))
            fig.savefig(FIGDIR / f"phase5_pp_readout_{system}_{theme}.png", dpi=150, facecolor=th["bg"])
            plt.close(fig)
    print("ok")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("time").add_argument("--n", type=int, default=20)
    sub.add_parser("schedule").add_argument("--hours", type=float, default=14.0)
    sub.add_parser("queue").add_argument("--name", required=True)
    sub.add_parser("record")
    sub.add_parser("plot")
    a = p.parse_args()
    if a.cmd == "time":
        cmd_time(a.n)
    elif a.cmd == "schedule":
        cmd_schedule(a.hours)
    elif a.cmd == "record":
        cmd_record()
    elif a.cmd == "plot":
        cmd_plot()
    else:
        cmd_queue(a.name)


if __name__ == "__main__":
    main()
