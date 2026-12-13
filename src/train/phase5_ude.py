"""Phase 5 E: differentiable solver + learned correction (UDE / Solver-in-the-Loop), brief briefs/phase5_E_ude_overnight.md.

Same coarse scheme as setups 2/3 (explicit Euler, dx = 1/256, dt = 0.005, periodic), written as an ordinary differentiable
solver: S(u) = u + dt (nu L u + R_known(u)), three-point stencil and known summand by formula (src/reference/reactions.py),
plus a small learned part, all trained with the D3 recipe (src/train/phase5_pp_train.py: rollout MSE, curriculum
m = 1/5/20, Adam + cosine, batch 32, 100,000 steps, validation 200-step rollout nRMSE every 1,000 steps incl. step 0, best
checkpoint kept). Validation only; the test split is never opened (ppt.load_split / v1.load_split refuse it).

  ude-unknown (E-A)  u_next = S(u) + dt f_theta(u)                 f_theta pointwise MLP 1-32-32-1 tanh, last layer zero
  ude-full    (E-B)  u_next = u + dt (nu L u + f_theta(u))         R_known dropped
  sitl        (E-C)  u_next = S(u) + dt c_theta(u)                 c_theta CNN 1-16-16-1 ch, kernel 5, circular, tanh
  euler+mlp   (E-D)  Fisher-KPP (nu, rho) = (1e-3, 10), S = full explicit Euler, + dt f_theta(u)  (C data and subsets)
  euler+cnn   (E-D)  same with c_theta

LR sweep {1e-3, 3e-3, 1e-2} for ude-unknown, ude-full, sitl on S1 N = 100 (reused as S1 N = 100); winner by validation
rollout nRMSE; euler+mlp takes ude-unknown's lr, euler+cnn takes sitl's.

Usage (repo root):
  uv run python -m src.train.phase5_ude time --device cpu|mps --out FILE     # step timing of every model kind
  uv run python -m src.train.phase5_ude schedule --device cpu --slots 4    # results/phase5/schedule_ude.json
  nohup scripts/run_limited.sh uv run python -m src.train.phase5_ude queue > results/phase5/logs/e_driver.log 2>&1 &
  uv run python -m src.train.phase5_ude record | plot | check_ed           # morning: records, figures, E-D check
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from src.reference.reactions import DT, DX, N_STEPS, NU, SYSTEMS
from src.train import phase5_budget_data as pbd
from src.train import phase5_pp_train as ppt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "models" / "phase5_ude"
LOGS = ROOT / "results" / "phase5" / "logs"
SCHEDULE = ROOT / "results" / "phase5" / "schedule_ude.json"
DRIVER_LOG = LOGS / "e_driver.log"
NO_END_AFTER = dt.datetime(2026, 12, 9, 7, 45)
NX = 256
FK10 = (0.001, 10.0)                       # E-D Fisher-KPP pair (C data)
SWEEP_LRS = {"1e-3": 1e-3, "3e-3": 3e-3, "1e-2": 1e-2}
SWEEP_VARIANTS = ("ude-unknown", "sitl", "ude-full")       # priority order
LR_FROM = {"ude-unknown": "ude-unknown", "ude-full": "ude-full", "sitl": "sitl", "euler+mlp": "ude-unknown",
           "euler+cnn": "sitl"}
NET_KIND = {"ude-unknown": "mlp", "ude-full": "mlp", "sitl": "cnn", "euler+mlp": "mlp", "euler+cnn": "cnn"}
EXPERIMENT = {"ude-unknown": "E-A", "ude-full": "E-B", "sitl": "E-C", "euler+mlp": "E-D", "euler+cnn": "E-D"}
FOLLOW = ([("ude-unknown", s, n) for s in ("S0", "S1", "S2") for n in (1, 10, 100)]
          + [("sitl", s, n) for s in ("S0", "S1", "S2") for n in (1, 10, 100)]
          + [(v, "FK10", n) for v in ("euler+mlp", "euler+cnn") for n in (1, 10, 100)]
          + [("ude-full", s, n) for s in ("S0", "S1", "S2") for n in (1, 10, 100)])
FOLLOW = [f for f in FOLLOW if not (f[1] == "S1" and f[2] == 100)]   # S1 N = 100 is the sweep run of the chosen lr
SLOWDOWN = 1.25                           # safety factor on the concurrent step timing (evals, data gather, other load)


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def log(obj) -> None:
    print(json.dumps({**obj, "time": now()}), flush=True)


# ---------------------------------------------------------------- models
def known_reaction(system: str):
    """(R_known as a torch function, its stored constants, analytic flop count per point)."""
    import torch
    if system == "FK10":
        rho = FK10[1]
        return (lambda u: rho * u * (1.0 - u)), [rho], 3
    p = SYSTEMS[system].params
    if system == "S0":
        return (lambda u: p["rho"] * u), [p["rho"]], 1
    if system == "S1":
        return (lambda u: p["rho"] * u * (1.0 - u)), [p["rho"]], 3
    if system == "S2":
        return (lambda u: p["rho"] * torch.sin(0.5 * math.pi * u)), [p["rho"], 0.5 * math.pi], 3   # sin counted as 1
    raise KeyError(system)


def nu_of(system: str) -> float:
    return FK10[0] if system == "FK10" else NU


def make_model(variant: str, system: str, seed: int = 0):
    import torch
    from torch import nn

    class Correction(nn.Module):
        def __init__(self, kind: str):
            super().__init__()
            k, pad, ch = (1, 0, 32) if kind == "mlp" else (5, 2, 16)
            mk = lambda i, o: nn.Conv1d(i, o, k, padding=pad, padding_mode="circular")
            self.l1, self.l2, self.l3 = mk(1, ch), mk(ch, ch), mk(ch, 1)
            with torch.no_grad():
                self.l3.weight.zero_()
                self.l3.bias.zero_()

        def forward(self, u):
            return self.l3(torch.tanh(self.l2(torch.tanh(self.l1(u)))))

    class Solver(nn.Module):
        """u_next = u + stencil * u + dt (R_known(u) + correction(u)); stencil = nu dt / dx^2 [1, -2, 1] (buffer)."""

        def __init__(self):
            super().__init__()
            r = nu_of(system) * DT / DX**2
            self.register_buffer("stencil", torch.tensor([r, -2 * r, r]))
            self.register_buffer("dt", torch.tensor(DT))
            self.use_known = variant != "ude-full"
            fk, consts, self.known_flops = known_reaction(system)
            self.R_known = fk if self.use_known else None
            self.register_buffer("known_consts", torch.tensor(consts if self.use_known else [], dtype=torch.float32))
            self.correction = Correction(NET_KIND[variant])

        def diffusion(self, u):
            w = self.stencil
            return w[0] * torch.roll(u, 1, -1) + w[1] * u + w[2] * torch.roll(u, -1, -1)

        def reaction(self, u):
            c = self.correction(u)
            return c + self.R_known(u) if self.use_known else c

        def forward(self, u):
            return u + self.diffusion(u) + self.dt * self.reaction(u)

    torch.manual_seed(seed)
    return Solver()


def flops_per_point(net) -> int:
    """Per grid point per step, same convention as src.build.reaction_wsp.flops_per_point (MAC = 2, bias/act/add/mul = 1,
    tanh and sin counted as 1): stencil 3 MAC, known term, correction layers, + known, x dt, + diffusion, + u."""
    f = 6
    for layer in (net.correction.l1, net.correction.l2, net.correction.l3):
        o, i, k = layer.weight.shape
        f += 2 * o * i * k + o + (o if layer is not net.correction.l3 else 0)   # MAC + bias + tanh
    if net.use_known:
        f += net.known_flops + 1
    return f + 1 + 2


# ---------------------------------------------------------------- data
def load_split(system: str, split: str) -> np.ndarray:
    if system == "FK10":
        from src.train import posttrain_fisher_kpp as v1
        return v1.load_split(split, *FK10)               # refuses test
    return ppt.load_split(system, split)                 # refuses test


def subset(system: str, n: int, seed: int) -> np.ndarray:
    return pbd.subset(n, seed) if system == "FK10" else ppt.subset(system, n, seed)


# ---------------------------------------------------------------- specs
def sweep_spec(variant: str, tag: str) -> dict:
    return {"id": f"S1_{variant}-lr{tag}", "variant": f"{variant}-lr{tag}", "model": variant, "system": "S1",
            "n_train": 100, "lr": SWEEP_LRS[tag], "lr_tag": tag, "sweep": True}


def follow_spec(variant: str, system: str, n: int, lr: float | None) -> dict:
    return {"id": f"{system}_{variant}-N{n}", "variant": f"{variant}-N{n}", "model": variant, "system": system,
            "n_train": n, "lr": lr, "sweep": False}


def all_specs() -> list[dict]:
    return [sweep_spec(v, t) for v in SWEEP_VARIANTS for t in SWEEP_LRS] + [follow_spec(*f, None) for f in FOLLOW]


# ---------------------------------------------------------------- one run (child process)
def readout(net, spec: dict, u_np: np.ndarray) -> dict:
    """The learned pointwise function (MLP variants) on a fine u grid, its target, and for E-D the exact-step fix."""
    import torch
    if NET_KIND[spec["model"]] != "mlp":
        return {"train_u_range": [float(u_np.min()), float(u_np.max())]}
    net = net.cpu().double()
    u = np.linspace(-0.1, 1.1, 2401)
    with torch.no_grad():
        f = net.correction(torch.as_tensor(u)[None, None, :])[0, 0].numpy()
    out = {"u": u.tolist(), "learned": f.tolist(), "train_u_range": [float(u_np.min()), float(u_np.max())],
           "train_u_percentiles_1_99": np.percentile(u_np, [1, 99]).tolist()}
    if spec["system"] in SYSTEMS:
        sysm = SYSTEMS[spec["system"]]
        target = sysm.R_unknown if spec["model"] == "ude-unknown" else sysm.R_full
        out["target"] = "R_unknown" if spec["model"] == "ude-unknown" else "R_full"
        lo, hi = out["train_u_range"]
        m = (u >= lo) & (u <= hi)
        e = f[m] - target(u[m])
        out["err_on_visited_range"] = {"max_abs": float(np.abs(e).max()), "rms": float(np.sqrt(np.mean(e**2)))}
    else:   # E-D: exact logistic reaction step g(u) vs explicit Euler, (g - u_Euler) / dt
        rho = FK10[1]
        g = u * math.exp(rho * DT) / (1 - u + u * math.exp(rho * DT))
        out["target"] = "(g(u) - u_Euler(u)) / dt, g exact logistic step"
        out["exact_step_fix"] = ((g - (u + DT * rho * u * (1 - u))) / DT).tolist()
    return out


def train_flops(net, unrolls, batch: int) -> dict:
    fwd = flops_per_point(net) * NX
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    sum_m = int(sum(unrolls))
    fw = fwd * batch * sum_m
    loss = 3 * NX * batch * sum_m
    adam = 12 * n_tr * len(unrolls)
    return {"forward": fw, "backward_est": 2 * fw, "loss": loss, "adam_est": adam, "total": 3 * fw + loss + adam,
            "sum_unroll": sum_m, "n_steps": len(unrolls), "params_trainable": n_tr}


def run(spec: dict, device: str) -> dict:
    import torch
    from src.build.fisher_kpp_wsp import count_params
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    cfg, c2 = ppt.load_cfg(), v2.load_cfg()
    dev = device
    d = OUT / spec["id"]
    d.mkdir(parents=True, exist_ok=True)
    system, steps = spec["system"], cfg["steps"]
    idx = subset(system, spec["n_train"], cfg["subset_seed"])
    u_np = load_split(system, "train")[idx]
    u_train = torch.as_tensor(u_np, device=dev)
    u_val = load_split(system, "val")
    u_val_t, u_val_ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
    net = make_model(spec["model"], system).to(dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=spec["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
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
        log({"resume": spec["id"], "step": st["step"]})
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
        acc, n_acc = acc + ppt.train_step(net, opt, sched, u_train, ii[s], tt[s], ms[s]), n_acc + 1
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
            log({"id": spec["id"], "step": done, "val": st["ckpts"][-1]["val_nrmse_rollout"],
                 "best": [st["best"]["step"], st["best"]["val_nrmse_rollout"]], "wall_train": round(st["wall_train"])})
    net.load_state_dict(st["best"]["state"])
    val = v1.evaluate(net, u_val, dev)
    wpath = d / "weights.pt"
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, wpath)
    total, nonzero = count_params(net)
    trained = [c for c in st["ckpts"] if c["step"] > 0]
    return {
        **spec, "experiment": EXPERIMENT[spec["model"]], "net_kind": NET_KIND[spec["model"]],
        "pde": ({"system": "Fisher-KPP", "nu": FK10[0], "rho": FK10[1]} if system == "FK10"
                else {"system": SYSTEMS[system].label, **SYSTEMS[system].params}),
        "train_indices": idx.tolist(), "subset_seed": cfg["subset_seed"], "device": dev, "dtype": "float32",
        "weights": pbd.rel(wpath), "config": [pbd.rel(ppt.CONFIG), pbd.rel(v2.CONFIG)], "seed_init": 0,
        "seed_batch": c2["seed_batch"], "batch_size": batch, "steps": steps, "unroll_curriculum": cur,
        "steps_done": st["step"], "diverged_at": st["diverged_at"], "selected_step": st["best"]["step"],
        "selected_val_nrmse_rollout": st["best"]["val_nrmse_rollout"],
        "best_trained_step": min(trained, key=lambda c: c["val_nrmse_rollout"])["step"] if trained else None,
        "checkpoints": st["ckpts"], "loss_history_every100": st["hist"], "val": val,
        "read_function": readout(net, spec, u_np), "train_flops": train_flops(net, ms[:st["step"]], batch),
        "flops_per_point_step": flops_per_point(net), "flops_per_time_unit": flops_per_point(net) * NX * round(1 / DT),
        "eval_flops_checkpointing": flops_per_point(net) * NX * u_val.shape[0] * N_STEPS * len(st["ckpts"]),
        "n_checkpoint_evals": len(st["ckpts"]), "wall_train_s": st["wall_train"], "wall_eval_s": st["wall_eval"],
        "params_total": total, "params_nonzero": nonzero,
        "params_breakdown": {n: t.numel() for n, t in list(net.named_parameters()) + list(net.named_buffers())},
        "n_val_trajectories": int(u_val.shape[0]), "resumed_at": st["resumed_at"], "started": st["started"],
        "finished": now(), "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }


def cmd_run(spec: dict, device: str) -> None:
    d = OUT / spec["id"]
    if (d / "DONE.json").exists():
        return
    try:
        t0 = time.perf_counter()
        log({"start": spec["id"], "lr": spec["lr"], "device": device})
        s = run(spec, device)
        s["wall_script_s_last_session"] = time.perf_counter() - t0
        pbd.atomic_json(d / "summary.json", s)
        pbd.atomic_json(d / "DONE.json", {"id": spec["id"], "finished": now(), "val_nrmse_rollout": s["val"]["nrmse_rollout"]})
        if (d / "ckpt.pt").exists():
            (d / "ckpt.pt").unlink()
        log({"done": spec["id"], "val_rollout": s["val"]["nrmse_rollout"], "selected_step": s["selected_step"],
             "wall_train_s": round(s["wall_train_s"])})
    except Exception:
        log({"failed": spec["id"]})
        traceback.print_exc()
        sys.exit(1)


# ---------------------------------------------------------------- timing
TIME_KINDS = [("ude-unknown", "S1"), ("ude-full", "S1"), ("sitl", "S1"), ("euler+mlp", "FK10"), ("euler+cnn", "FK10")]


def cmd_time(device: str, out: Path, n: int, kinds: list[str] | None) -> None:
    import torch
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    batch = v2.load_cfg()["batch_size"]
    res = {"device": device, "started": now(), "n_reps": n, "timing": {}}
    for variant, system in TIME_KINDS:
        if kinds and variant not in kinds:
            continue
        u = torch.as_tensor(load_split(system, "train")[:50], device=device)
        u_val = load_split(system, "val")
        net = make_model(variant, system).to(device).train()
        with torch.no_grad():                       # nonzero last layer so timing includes the full graph
            net.correction.l3.weight.normal_(0, 0.01)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10**6)
        row = {}
        for m in (1, 5, 20):
            ts = []
            for rep in range(n + 3):
                ii = torch.randint(0, 50, (batch,), device=device)
                tt = torch.randint(0, N_STEPS, (batch,), device=device)
                v1.sync(device)
                t0 = time.perf_counter()
                ppt.train_step(net, opt, sched, u, ii, tt, m)
                v1.sync(device)
                if rep >= 3:
                    ts.append(time.perf_counter() - t0)
            row[f"m{m}"] = float(np.median(ts))
        t0 = time.perf_counter()
        v2.val_rollout(net.eval(), torch.as_tensor(u_val, device=device), u_val[:, 1:].astype(np.float64))
        row["val_eval"] = time.perf_counter() - t0
        row["s_per_100k_train"] = 1e5 * (0.2 * row["m1"] + 0.3 * row["m5"] + 0.5 * row["m20"])
        row["est_s_run"] = row["s_per_100k_train"] + 101 * row["val_eval"]
        res["timing"][variant] = row
        print(json.dumps({variant: row}), flush=True)
    res["finished"] = now()
    out.write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- schedule and queue
def simulate(specs: list[dict], est: dict, slots: int, t0: dt.datetime) -> list[dict]:
    """Greedy slot simulation in priority order; follow-ups of a variant wait for its sweep (lr choice)."""
    free = [t0] * slots
    sweep_end: dict[str, dt.datetime] = {}
    out = []
    for s in specs:
        i = min(range(slots), key=lambda j: free[j])
        start = free[i]
        if not s["sweep"]:
            start = max(start, sweep_end.get(LR_FROM[s["model"]], start))
        end = start + dt.timedelta(seconds=est[s["model"]])
        ok = end <= NO_END_AFTER
        out.append({**s, "est_s": round(est[s["model"]]), "est_start": start.isoformat(timespec="minutes"),
                    "est_end": end.isoformat(timespec="minutes"), "will_run": ok})
        if ok:
            free[i] = end
            if s["sweep"]:
                sweep_end[s["model"]] = max(sweep_end.get(s["model"], end), end)
    return out


def cmd_schedule(timing_files: list[Path], device: dict, slots: int) -> None:
    tims = {}
    for f in timing_files:
        t = json.loads(f.read_text())
        tims[t["device"] + ("_concurrent" if "concurrent" in f.name else "")] = t
    est = {}
    for v in LR_FROM:
        key = device[NET_KIND[v]] + "_concurrent"
        src = tims.get(key) or tims[device[NET_KIND[v]]]
        est[v] = SLOWDOWN * src["timing"][v]["est_s_run"]
    plan = simulate(all_specs(), est, slots, dt.datetime.now())
    sch = {"created": now(), "brief": "briefs/phase5_E_ude_overnight.md", "no_run_ends_after": NO_END_AFTER.isoformat(),
           "slots": slots, "device": device, "torch_threads_per_process": 2,
           "rule": "a run starts only if now + its estimate <= no_run_ends_after; estimate = est_s (concurrent step timing "
                   f"x {SLOWDOWN}), replaced by the max measured wall-clock of finished runs of the same model",
           "priority": "sweep (ude-unknown, sitl, ude-full), E-A, E-C, E-D (euler+mlp, euler+cnn), E-B",
           "lr_rule": "lowest validation rollout nRMSE (val.nrmse_rollout of the selected checkpoint) over the sweep; "
                      "euler+mlp uses ude-unknown's lr, euler+cnn sitl's; if every sweep run is non-finite, lr 1e-3 (logged)",
           "timing": tims, "est_s_per_run": est, "runs": plan,
           "planned_skips": [p["id"] for p in plan if not p["will_run"]],
           "est_end": max(p["est_end"] for p in plan if p["will_run"]),
           "launch": "nohup scripts/run_limited.sh uv run python -m src.train.phase5_ude queue > results/phase5/logs/e_driver.log 2>&1 &"}
    pbd.atomic_json(SCHEDULE, sch)
    print(json.dumps({"est_s": {k: round(v) for k, v in est.items()}, "est_end": sch["est_end"],
                      "planned_skips": sch["planned_skips"]}))


def summary(rid: str) -> dict | None:
    d = OUT / rid
    return json.loads((d / "summary.json").read_text()) if (d / "DONE.json").exists() else None


def chosen_lr(variant: str) -> float | None:
    """None while the sweep of this variant is incomplete."""
    res = {}
    for t in SWEEP_LRS:
        sp = sweep_spec(variant, t)
        s = summary(sp["id"])
        if s is None and not (OUT / sp["id"] / "FAILED").exists():
            return None
        res[t] = float("inf") if s is None else s["val"]["nrmse_rollout"]
    ok = {t: r for t, r in res.items() if math.isfinite(r)}
    best = min(ok, key=ok.get) if ok else "1e-3"
    return SWEEP_LRS[best], best, res


def spawn(spec: dict, device: str) -> subprocess.Popen:
    fh = (LOGS / f"e_{spec['id']}.log").open("a")
    return subprocess.Popen([sys.executable, "-m", "src.train.phase5_ude", "run", "--spec", json.dumps(spec),
                             "--device", device], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)


def cmd_queue() -> None:
    sch = json.loads(SCHEDULE.read_text())
    slots, device = sch["slots"], sch["device"]
    est = dict(sch["est_s_per_run"])
    todo = [{k: v for k, v in r.items() if k not in ("est_s", "est_start", "est_end", "will_run")} for r in sch["runs"]]
    lrs: dict[str, float] = {}
    running: dict[str, tuple] = {}
    log({"queue_start": len(todo), "slots": slots, "device": device, "no_run_ends_after": NO_END_AFTER.isoformat()})
    while todo or running:
        for rid, (p, spec) in list(running.items()):
            if p.poll() is None:
                continue
            del running[rid]
            s = summary(rid)
            log({"exit": rid, "code": p.returncode, "val_rollout": None if s is None else s["val"]["nrmse_rollout"]})
            if s is None:
                (OUT / rid).mkdir(parents=True, exist_ok=True)
                (OUT / rid / "FAILED").write_text(now())
            else:
                est[spec["model"]] = max(est[spec["model"]] if spec["model"] in est else 0,
                                         s["wall_train_s"] + s["wall_eval_s"])
        for v in SWEEP_VARIANTS:
            if v not in lrs:
                c = chosen_lr(v)
                if c is not None:
                    lrs[v] = c[0]
                    log({"chosen_lr": v, "lr": c[0], "tag": c[1], "sweep": c[2], "S1_N100_reuses": f"S1_{v}-lr{c[1]}"})
        i = 0
        while i < len(todo) and len(running) < slots:
            spec = todo[i]
            if spec["sweep"]:
                lr = spec["lr"]
            elif LR_FROM[spec["model"]] in lrs:
                lr = lrs[LR_FROM[spec["model"]]]
            else:
                i += 1
                continue
            todo.pop(i)
            spec = {**spec, "lr": lr}
            if summary(spec["id"]) is not None:
                continue
            if dt.datetime.now() + dt.timedelta(seconds=est[spec["model"]]) > NO_END_AFTER:
                log({"skipped_deadline": spec["id"], "est_s": round(est[spec["model"]])})
                continue
            dev = device[NET_KIND[spec["model"]]]
            log({"start": spec["id"], "lr": lr, "device": dev, "est_s": round(est[spec["model"]])})
            running[spec["id"]] = (spawn(spec, dev), spec)
        if not running and todo and all(not s["sweep"] and LR_FROM[s["model"]] not in lrs for s in todo):
            log({"stuck": [s["id"] for s in todo]})
            break
        time.sleep(20)
    log({"queue_finished": "phase5_ude"})


# ---------------------------------------------------------------- records, read-out figures, E-D check (morning)
DETAIL = ROOT / "results" / "phase5" / "E_ude_train.jsonl"
ED_CHECK = ROOT / "results" / "phase5" / "E_ude_ed_check.json"
FIGDIR = ROOT / "docs" / "findings" / "figures"
LABEL = {"ude-unknown": "explicit-Euler solver with diffusion and known summand by formula + pointwise MLP 1-32-32-1 "
                        "(tanh) learning the unknown summand",
         "ude-full": "explicit-Euler solver with diffusion by formula + pointwise MLP 1-32-32-1 (tanh) learning the "
                     "whole reaction",
         "sitl": "explicit-Euler solver with diffusion and known summand by formula + CNN correction 1-16-16-1 "
                 "(kernel 5, circular, tanh), Solver-in-the-Loop",
         "euler+mlp": "full explicit-Euler solver + pointwise MLP 1-32-32-1 (tanh) correction",
         "euler+cnn": "full explicit-Euler solver + CNN correction 1-16-16-1 (kernel 5, circular, tanh)"}


def summaries() -> list[dict]:
    return [s for s in (summary(r["id"]) for r in all_specs()) if s is not None]


def chosen_tags() -> dict:
    return {v: chosen_lr(v)[1] for v in SWEEP_VARIANTS}


def record(s: dict, tags: dict) -> dict:
    from src.eval.records import hardware
    m, system = s["model"], s["system"]
    fk = system == "FK10"
    net = make_model(m, system)
    tf = s["train_flops"]
    rf = s["read_function"]
    lr_tag = tags[LR_FROM[m]]
    used_as = (f"S1 N = 100 run of {m} (chosen lr)" if s["sweep"] and s["lr_tag"] == lr_tag else
               "lr sweep only" if s["sweep"] else None)
    return {
        "approach": 4, "phase": 5, "variant": s["variant"], "run_id": s["id"], "experiment": s["experiment"],
        "approach_note": "phase 5 E (UDE / Solver-in-the-Loop): ordinary differentiable solver (stencil and known terms "
                         "by formula, no hinge banks) + small learned component, trained by gradient descent; counterpart "
                         "of the phase 5 setups 2/3 (E-A, E-C: setup 2; E-B: setup 3), not a weight-space programmed net",
        "label": f"{s['pde']['system']}: {LABEL[m]}, {s['steps']:,} steps, {s['n_train']} training trajectories, lr {s['lr']:g}",
        "test_case": "fisher_kpp_1d" if fk else f"partial_physics_{system}",
        "params": ({"nu": FK10[0], "rho": FK10[1]} if fk else
                   {**SYSTEMS[system].params, "system": SYSTEMS[system].label,
                    "R_known": SYSTEMS[system].known_formula, "R_unknown": SYSTEMS[system].unknown_formula}),
        "grid": NX, "dt": DT, "coarsening": 1, "n_train_trajectories": s["n_train"], "used_as": used_as,
        "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
        "note": "test fields null: validation only (training session); val_* on the validation split",
        **{f"val_{k}": v for k, v in pbd._val_fields(s["val"]).items()},
        "val_nrmse_rollout_step0_checkpoint": s["checkpoints"][0]["val_nrmse_rollout"],
        "learned_function": {k: rf[k] for k in ("target", "train_u_range", "err_on_visited_range") if k in rf} or None,
        "selection": ppt.load_cfg()["selection"], "selected_checkpoint_step": s["selected_step"],
        "params_total": s["params_total"], "params_nonzero": s["params_nonzero"],
        "params_trainable": tf["params_trainable"], "params_breakdown": s["params_breakdown"],
        "flops_per_time_unit": s["flops_per_time_unit"],
        "flops_method": "analytic per grid point per step (src.train.phase5_ude.flops_per_point: MAC = 2, bias/tanh/sin/"
                        "add/mul = 1, as src.build.reaction_wsp.flops_per_point) x 256 x 200",
        "peak_memory_mb": {"inference_analytic_batch1_float32": (s["params_total"] + NX * (2 + 2 * max(
                               net.correction.l1.out_channels, 1))) * 4 / 2**20,
                           "training_process_max_rss": s["max_rss_mb"]},
        "wallclock_s_per_time_unit": None, "wallclock_note": "inference timing left to the evaluation session",
        "build_cost": None, "setup_session_tokens": None,
        "training_cost": {
            "steps": s["steps_done"], "steps_planned": s["steps"],
            "lr_sweep": f"{{1e-3, 3e-3, 1e-2}} on S1 N = 100 for {LR_FROM[m]}, chosen {lr_tag} (validation rollout nRMSE)",
            "lr": s["lr"], "batch_size": s["batch_size"], "unroll_curriculum": s["unroll_curriculum"],
            "optimizer": "Adam, cosine to 0 (as D3 / C)", "loss": "unrolled rollout MSE (as D3)",
            "flops_total": tf["total"], "flops_breakdown": tf, "flops_checkpoint_evals": s["eval_flops_checkpointing"],
            "n_checkpoint_evals": s["n_checkpoint_evals"], "wallclock_s_train": s["wall_train_s"],
            "wallclock_s_checkpoint_evals": s["wall_eval_s"],
            "device": f"{s['device']} ({hardware()}), torch threads 2, 4 processes sharing the GPU", "dtype": "float32",
            "n_train_trajectories": s["n_train"], "subset_seed": s["subset_seed"], "train_indices": s["train_indices"],
            "n_val_trajectories_for_selection": s["n_val_trajectories"]},
        "llm_settings": {**ppt.LLM_SETTINGS, "role": "phase 5 E training session (Claude Code subagent) wrote the "
                         "training code and ran it; no LLM-built weights", "date": s["finished"][:10]},
        "provenance": {"seed": {"init": s["seed_init"], "batch": s["seed_batch"], "subset": s["subset_seed"]},
                       "config": s["config"], "schedule": pbd.rel(SCHEDULE), "weights": s["weights"] + " (gitignored)",
                       "script": "src/train/phase5_ude.py", "detail": pbd.rel(DETAIL), "resumed_at": s["resumed_at"]},
    }


def cmd_record() -> None:
    from src.eval.records import RUNS, append
    tags = chosen_tags()
    seen = {json.loads(x).get("run_id") for x in RUNS.read_text().splitlines()} if RUNS.exists() else set()
    for s in summaries():
        if s["id"] in seen:
            continue
        append(record(s, tags))
        slim = {k: v for k, v in s.items() if k not in ("loss_history_every100", "read_function", "train_indices")}
        with DETAIL.open("a") as fh:
            fh.write(json.dumps({"run_id": s["id"], "summary": slim}) + "\n")
        print(json.dumps({"appended": s["id"], "val_rollout": s["val"]["nrmse_rollout"]}), flush=True)


def cmd_check_ed() -> None:
    """E-D: why euler+mlp stays above a3-lie. NumPy float64 rollouts on the validation split of (1e-3, 10)."""
    import torch
    from src.eval import metrics
    u = load_split("FK10", "val").astype(np.float64)
    nu, rho = FK10
    r, a = nu * DT / DX**2, rho * DT
    D = lambda x: r * (np.roll(x, 1, -1) - 2 * x + np.roll(x, -1, -1))
    g = lambda v, a=a: v * math.exp(a) / (1 + v * (math.exp(a) - 1))
    R = lambda x: rho * x * (1 - x)
    out = {"what": "200-step validation rollout nRMSE (100 trajectories), float64 NumPy, (nu, rho) = (1e-3, 10), dt 0.005"}
    nets = {}
    for n in (1, 10, 100):
        net = make_model("euler+mlp", "FK10").double()
        net.load_state_dict({k: v.double() for k, v in torch.load(OUT / f"FK10_euler+mlp-N{n}" / "weights.pt").items()})
        nets[n] = lambda x, net=net: net.correction(torch.as_tensor(x)[:, None, :]).detach().numpy()[:, 0]
    schemes = {
        "euler: u + D u + dt R(u)": lambda x: x + D(x) + DT * R(x),
        "euler + exact pointwise fix in u: u + D u + (g(u) - u)": lambda x: x + D(x) + g(x) - x,
        "reaction at the diffused state, Euler: v + dt R(v), v = u + D u": lambda x: (lambda v: v + DT * R(v))(x + D(x)),
        "a3-lie scheme (exact g): g(u + D u)": lambda x: g(x + D(x)),
        "a3-strang scheme (exact g)": lambda x: (lambda w: g(w + D(w), a / 2))(g(x, a / 2)),
        **{f"euler+mlp N = {n} (learned f, float64)": (lambda x, f=f: x + D(x) + DT * (R(x) + f(x))) for n, f in nets.items()},
    }
    for k, s in schemes.items():
        x, roll = u[:, 0], []
        for _ in range(N_STEPS):
            x = s(x)
            roll.append(x)
        out[k] = float(metrics.nrmse_per_time(np.stack(roll, 1), u[:, 1:]).mean())
    ug = np.linspace(0, 1, 1001)
    fix = (g(ug) - (ug + DT * R(ug))) / DT
    out["rms_exact_fix_on_[0,1]"] = float(np.sqrt(np.mean(fix**2)))
    out["rms_learned_minus_exact_fix_on_[0,1]"] = {n: float(np.sqrt(np.mean((f(ug[None])[0] - fix) ** 2)))
                                                   for n, f in nets.items()}
    ED_CHECK.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _style(plt, th):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "text.color": th["ink"],
                         "axes.labelcolor": th["ink2"], "xtick.color": th["muted"], "ytick.color": th["muted"],
                         "axes.edgecolor": th["axis"]})


def _axes(ax, th):
    ax.set_facecolor(th["bg"])
    ax.grid(True, color=th["grid"], lw=0.6)
    ax.set_axisbelow(True)


def cmd_plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    runs = {(s["model"], s["system"], s["n_train"]): s for s in summaries()
            if s["model"] in ("ude-unknown", "ude-full", "euler+mlp") and (not s["sweep"] or s["lr_tag"] == "1e-2")}
    tags = chosen_tags()
    for (m, sy, n), s in list(runs.items()):            # sweep run of the chosen lr is the S1 N = 100 run
        if s["sweep"] and s["lr_tag"] != tags[m]:
            del runs[(m, sy, n)]
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for theme, th in ppt.THEMES.items():
        _style(plt, th)
        handles_n = [Line2D([], [], color=th["N"][n], lw=2, label=f"N = {n}") for n in (1, 10, 100)]
        for system in ("S0", "S1", "S2"):
            sysm = SYSTEMS[system]
            fig, axs = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
            fig.patch.set_facecolor(th["bg"])
            for j, (m, setup) in enumerate((("ude-unknown", 2), ("ude-full", 3))):
                top, bot = axs[0, j], axs[1, j]
                lo, hi = runs[(m, system, 1)]["read_function"]["train_u_range"]
                for ax in (top, bot):
                    _axes(ax, th)
                    ax.axvspan(lo, hi, color=th["shade"], lw=0, zorder=0)
                u = np.linspace(0.0, 1.0, 1001)
                true, shift = ppt.modified_target(system, setup, u)
                top.plot(u, true, color=th["ink"], lw=1.5, ls=(0, (4, 3)), zorder=3)
                bot.plot(u, shift, color=th["muted"], lw=1.5, ls=(0, (1, 2)), zorder=3)
                bot.axhline(0, color=th["axis"], lw=1)
                for n in (1, 10, 100):
                    rf = runs[(m, system, n)]["read_function"]
                    ug, lg = np.asarray(rf["u"]), np.asarray(rf["learned"])
                    k = (ug >= 0) & (ug <= 1)
                    t_g, _ = ppt.modified_target(system, setup, ug[k])
                    top.plot(ug[k], lg[k], color=th["N"][n], lw=2, zorder=2)
                    bot.plot(ug[k], lg[k] - t_g, color=th["N"][n], lw=2, zorder=2)
                what = f"R_unknown = {sysm.unknown_formula}" if setup == 2 else "full reaction R(u)"
                top.set_title(f"{m}: learned {what}", loc="left", color=th["ink"], fontsize=9)
                top.set_ylabel("R(u)")
                bot.set_ylabel("learned - true")
                bot.set_xlabel("u")
                bot.set_xlim(0, 1)
            fig.legend(handles=handles_n + [
                Line2D([], [], color=th["ink"], lw=1.5, ls=(0, (4, 3)), label="true term"),
                Line2D([], [], color=th["muted"], lw=1.5, ls=(0, (1, 2)), label="Euler shift (dt/2) R R'"),
                Patch(color=th["shade"], label="u-range visited by training data")],
                loc="lower center", ncol=6, frameon=False, fontsize=8, labelcolor=th["ink2"])
            fig.suptitle(f"{system} {sysm.label}: learned MLP f_theta(u) of the solver + MLP models (selected checkpoint, "
                         f"validation selection, lr 1e-2)", x=0.01, ha="left", color=th["ink"], fontsize=11)
            fig.tight_layout(rect=(0, 0.05, 1, 0.97))
            fig.savefig(FIGDIR / f"phase5_ude_readout_{system}_{theme}.png", dpi=150, facecolor=th["bg"])
            plt.close(fig)
        # E-D: euler+mlp vs the exact-step fix (g(u) - u_Euler(u)) / dt
        fig, (top, bot) = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
        fig.patch.set_facecolor(th["bg"])
        rf1 = runs[("euler+mlp", "FK10", 1)]["read_function"]
        ug = np.asarray(rf1["u"])
        k = (ug >= 0) & (ug <= 1)
        fix = np.asarray(rf1["exact_step_fix"])
        lo, hi = rf1["train_u_range"]
        for ax in (top, bot):
            _axes(ax, th)
            ax.axvspan(lo, hi, color=th["shade"], lw=0, zorder=0)
        top.plot(ug[k], fix[k], color=th["ink"], lw=1.5, ls=(0, (4, 3)), zorder=3)
        bot.axhline(0, color=th["axis"], lw=1)
        for n in (1, 10, 100):
            lg = np.asarray(runs[("euler+mlp", "FK10", n)]["read_function"]["learned"])
            top.plot(ug[k], lg[k], color=th["N"][n], lw=2, zorder=2)
            bot.plot(ug[k], lg[k] - fix[k], color=th["N"][n], lw=2, zorder=2)
        top.set_title("euler+mlp: learned f_theta(u) vs exact-step fix (g(u) - u_Euler(u)) / dt", loc="left",
                      color=th["ink"], fontsize=10)
        top.set_ylabel("correction")
        bot.set_ylabel("learned - fix")
        bot.set_xlabel("u")
        bot.set_xlim(0, 1)
        fig.legend(handles=handles_n + [Line2D([], [], color=th["ink"], lw=1.5, ls=(0, (4, 3)),
                                               label="(g(u) - u_Euler(u)) / dt"),
                                        Patch(color=th["shade"], label="u-range visited by training data")],
                   loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=th["ink2"])
        fig.suptitle("Fisher-KPP (nu, rho) = (1e-3, 10), rho dt = 0.05: E-D euler+mlp (lr 1e-2)", x=0.01, ha="left",
                     color=th["ink"], fontsize=11)
        fig.tight_layout(rect=(0, 0.08, 1, 0.97))
        fig.savefig(FIGDIR / f"phase5_ude_eulermlp_fix_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)
    print("ok")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--device", default="cpu")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--n", type=int, default=20)
    t.add_argument("--kinds", nargs="*")
    s = sub.add_parser("schedule")
    s.add_argument("--timing", type=Path, nargs="+", required=True)
    s.add_argument("--mlp-device", default="cpu")
    s.add_argument("--cnn-device", default="cpu")
    s.add_argument("--slots", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--device", default="cpu")
    sub.add_parser("queue")
    sub.add_parser("record")
    sub.add_parser("plot")
    sub.add_parser("check_ed")
    a = p.parse_args()
    if a.cmd == "time":
        cmd_time(a.device, a.out, a.n, a.kinds)
    elif a.cmd == "schedule":
        cmd_schedule(a.timing, {"mlp": a.mlp_device, "cnn": a.cnn_device}, a.slots)
    elif a.cmd == "run":
        cmd_run(json.loads(a.spec), a.device)
    elif a.cmd == "queue":
        cmd_queue()
    elif a.cmd == "record":
        cmd_record()
    elif a.cmd == "plot":
        cmd_plot()
    else:
        cmd_check_ed()


if __name__ == "__main__":
    main()
