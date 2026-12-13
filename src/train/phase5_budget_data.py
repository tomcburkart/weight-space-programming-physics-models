"""Phase 5 B and C: equal-budget and data-efficiency training, Fisher-KPP 1D (brief: briefs/phase5_BC_budget_data.md).

B: approaches 4 and 5 (v2 rollout loss, curriculum, step-0-inclusive validation selection) with 100,000 steps,
   1,000 training trajectories, phase 1 LR and readout factor per pair and approach (no new sweep).
C: approaches 4, 5 and 6 (APEBench FNO / U-Net, phase 1 recipe) on N = 1, 10, 100 training trajectories, nested
   subsets drawn with a fixed recorded seed; validation selection on the full validation split for every model.

Reused code (imported): src.train.posttrain_fisher_kpp (v1 helpers), src.train.posttrain_fisher_kpp_v2 (loss,
curriculum, optimizer, validation rollout, FLOP counts), src.train.baselines_fisher_kpp (approach 6 nets, optimizer,
trainax trainer, evaluation). The approach 6 loop calls trainax's step_fn with trainax's PermutationMixer (the same
batch order trainax's own loop uses) and adds validation checkpointing and resumable checkpoints.

The test split is never opened (both load_split helpers refuse it here).

Usage (repo root):
  uv run python -m src.train.phase5_budget_data time45                 # MPS step timing, approaches 4/5
  scripts/run_limited.sh uv run python -m src.train.phase5_budget_data time6   # CPU step timing, approach 6
  uv run python -m src.train.phase5_budget_data queue --name mps        # run a queue of results/phase5/schedule_bc.json
  uv run python -m src.train.phase5_budget_data record                 # one runs.jsonl record per finished run
  uv run python -m src.train.phase5_budget_data plot                   # figures for the findings note
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import resource
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src" / "train" / "configs" / "phase5_bc.json"
SCHEDULE = ROOT / "results" / "phase5" / "schedule_bc.json"
OUT = ROOT / "data" / "models" / "phase5"
LOGS = ROOT / "results" / "phase5" / "logs"
DETAIL = ROOT / "results" / "phase5" / "phase5_BC_budget_data.jsonl"
N_FULL = 1000


def load_cfg() -> dict:
    return json.loads(CONFIG.read_text())


def subset(n: int, seed: int) -> np.ndarray:
    """Nested subsets: the first n entries of one fixed permutation of the 1,000 training trajectories (sorted)."""
    if n >= N_FULL:
        return np.arange(N_FULL)
    return np.sort(np.random.default_rng(seed).permutation(N_FULL)[:n])


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# ---------------------------------------------------------------- approaches 4 and 5 (PyTorch, MPS)
def run_45(spec: dict, cfg: dict) -> dict:
    import torch
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    c2 = v2.load_cfg()
    dev = v1.device()
    d = OUT / spec["id"]
    d.mkdir(parents=True, exist_ok=True)
    ap, (nu, rho), steps = spec["approach"], spec["pair"], spec["steps"]
    lr, factor = spec["lr"], spec["readout_lr_factor"]
    idx = subset(spec["n_train"], cfg["subset_seed"])
    u_train = torch.as_tensor(v1.load_split("train", nu, rho)[idx], device=dev)
    u_val = v1.load_split("val", nu, rho)
    u_val_t, u_val_ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
    init = v1.initial_net(ap, nu, rho, c2["seed_init_approach5"])
    batch, every, save_every, cur = c2["batch_size"], cfg["eval_every"], cfg["save_every"], c2["unroll_curriculum"]
    net = copy.deepcopy(init).to(dev).train()
    opt, sched = v2.make_opt(net, lr, factor, steps)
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
        os.replace(tmp, ck)

    if st["step"] == 0 and not st["ckpts"]:
        checkpoint(0)
    acc, n_acc = torch.zeros((), device=dev), 0
    for s in range(st["step"], steps):
        m = ms[s]
        v1.sync(dev)
        t0 = time.perf_counter()
        start = (tt[s] * (v1.N_STEPS + 1 - m)) // v1.N_STEPS
        ix = start[:, None] + torch.arange(m + 1, device=dev)[None, :]
        traj = u_train[ii[s][:, None], ix]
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
        done = s + 1
        if done % 100 == 0:
            st["hist"].append({"step": done, "m": m, "loss": float(acc) / n_acc})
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
    total, nonzero = v1.count_params(net)
    unrolls = ms[:st["step"]]
    tf = v2.train_flops(net, unrolls, batch)
    trained = [c for c in st["ckpts"] if c["step"] > 0]
    summary = {
        **{k: spec[k] for k in ("id", "approach", "variant", "pair", "n_train", "steps", "lr", "readout_lr_factor")},
        "train_indices": idx.tolist() if len(idx) < N_FULL else "all 1000", "subset_seed": cfg["subset_seed"],
        "hidden": net.conv1.out_channels, "device": dev, "dtype": "float32", "weights": rel(wpath),
        "config": [rel(CONFIG), rel(v2.CONFIG)],
        "seed_init": c2["seed_init_approach5"] if ap == 5 else None, "seed_batch": c2["seed_batch"],
        "batch_size": batch, "unroll_curriculum": cur, "steps_done": st["step"], "diverged_at": st["diverged_at"],
        "selected_step": st["best"]["step"], "selected_val_nrmse_rollout": st["best"]["val_nrmse_rollout"],
        "best_trained_step": min(trained, key=lambda c: c["val_nrmse_rollout"])["step"] if trained else None,
        "checkpoints": st["ckpts"], "loss_history_every100": st["hist"], "val": val,
        "train_flops": tf, "eval_flops_checkpointing": v2.eval_flops(net, u_val.shape[0], len(st["ckpts"])),
        "n_checkpoint_evals": len(st["ckpts"]), "wall_train_s": st["wall_train"], "wall_eval_s": st["wall_eval"],
        "params_total": total, "params_nonzero": nonzero, "n_val_trajectories": int(u_val.shape[0]),
        "resumed_at": st["resumed_at"], "started": st["started"], "finished": now(),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }
    return summary


# ---------------------------------------------------------------- approach 6 (JAX, CPU)
def run_6(spec: dict, cfg: dict) -> dict:
    import equinox as eqx
    import exponax as ex
    import jax
    import jax.numpy as jnp
    from trainax._mixer import PermutationMixer

    from src.eval import metrics
    from src.train import baselines_fisher_kpp as bl

    d = OUT / spec["id"]
    d.mkdir(parents=True, exist_ok=True)
    (nu, rho), steps = spec["pair"], spec["steps"]
    c6 = bl.load_cfg(ROOT / spec["base_config"])
    a = c6["optim_config"].split(";")
    a[1] = str(steps)
    c6["optim_config"] = ";".join(a)
    idx = subset(spec["n_train"], cfg["subset_seed"])
    u_train = bl.load_split("train", nu, rho)[idx]
    u_val = bl.load_split("val", nu, rho)
    net = bl.make_net(c6, jax.random.PRNGKey(c6["seed_init"]))
    trainer = bl.make_trainer(c6, u_train)
    mixer = PermutationMixer(num_total_samples=trainer.trajectory_sub_stacker.num_total_samples,
                             num_minibatches=steps, batch_size=c6["batch_size"],
                             shuffle_key=jax.random.PRNGKey(c6["seed_batch"]))
    opt_state = trainer.optimizer.init(eqx.filter(net, eqx.is_array))
    update = eqx.filter_jit(trainer.step_fn)

    @eqx.filter_jit
    def val_roll(model, u0):
        return jax.vmap(ex.rollout(model, bl.N_STEPS, include_init=False))(u0)

    u0, ref = jnp.asarray(u_val[:, 0]), u_val[:, 1:].astype(np.float64)
    every, save_every = cfg["eval_every"], cfg["save_every"]
    ck, ckj = d / "ckpt.eqx", d / "ckpt_state.json"
    best_net = net
    if ck.exists() and ckj.exists():
        st = json.loads(ckj.read_text())
        net, opt_state, best_net = eqx.tree_deserialise_leaves(ck, (net, opt_state, net))
        st["resumed_at"].append(st["step"])
        print(json.dumps({"resume": spec["id"], "step": st["step"]}), flush=True)
    else:
        st = {"step": 0, "ckpts": [], "best": None, "hist": [], "wall_train": 0.0, "wall_eval": 0.0,
              "resumed_at": [], "started": now()}

    def checkpoint(s, model):
        nonlocal best_net
        t0 = time.perf_counter()
        pred = np.asarray(val_roll(model, u0)).astype(np.float64)
        r = float(metrics.nrmse_per_time(pred, ref).mean())
        r = r if math.isfinite(r) else float("inf")
        st["wall_eval"] += time.perf_counter() - t0
        st["ckpts"].append({"step": s, "val_nrmse_rollout": r})
        if st["best"] is None or r < st["best"]["val_nrmse_rollout"]:
            st["best"] = {"step": s, "val_nrmse_rollout": r}
            best_net = model

    def save():
        eqx.tree_serialise_leaves(d / "ckpt.eqx.tmp", (net, opt_state, best_net))
        os.replace(d / "ckpt.eqx.tmp", ck)
        atomic_json(ckj, st)

    if st["step"] == 0 and not st["ckpts"]:
        checkpoint(0, net)
    acc, n_acc = jnp.zeros(()), 0
    t0 = time.perf_counter()
    for s in range(st["step"], steps):
        data = trainer.trajectory_sub_stacker(mixer(s))
        net, opt_state, loss = update(net, opt_state, data)
        acc, n_acc = acc + loss, n_acc + 1
        done = s + 1
        if done % 100 == 0:
            st["hist"].append({"step": done, "loss": float(acc) / n_acc})
            acc, n_acc = jnp.zeros(()), 0
        if done % every == 0 or done == steps:
            jax.block_until_ready(net)
            st["wall_train"] += time.perf_counter() - t0
            st["step"] = done
            checkpoint(done, net)
            if done % save_every == 0 or done == steps:
                save()
                print(json.dumps({"id": spec["id"], "step": done, "val": st["ckpts"][-1]["val_nrmse_rollout"],
                                  "best": [st["best"]["step"], st["best"]["val_nrmse_rollout"]],
                                  "wall_train": round(st["wall_train"])}), flush=True)
            t0 = time.perf_counter()
    wpath = d / "weights.eqx"
    eqx.tree_serialise_leaves(wpath, best_net)
    val = bl.evaluate(best_net, u_val)
    total, nonzero = bl.count_params(best_net)
    step_flops = bl.training_step_flops(c6, best_net, bl.make_trainer(c6, u_train[:10]))
    params, static = eqx.partition(best_net, eqx.is_array)
    fwd = bl.cost_of(lambda p, x: jax.vmap(eqx.combine(p, static))(x), params, jnp.asarray(u_val[:1, 0]))["flops"]
    trained = [c for c in st["ckpts"] if c["step"] > 0]
    summary = {
        **{k: spec[k] for k in ("id", "approach", "model", "variant", "pair", "n_train", "steps")},
        "train_indices": idx.tolist() if len(idx) < N_FULL else "all 1000", "subset_seed": cfg["subset_seed"],
        "base_config": spec["base_config"], "network": c6["network"], "optim_config": c6["optim_config"],
        "batch_size": c6["batch_size"], "seed_init": c6["seed_init"], "seed_batch": c6["seed_batch"],
        "n_train_windows": int(trainer.trajectory_sub_stacker.num_total_samples),
        "epochs": steps * c6["batch_size"] / int(trainer.trajectory_sub_stacker.num_total_samples),
        "weights": rel(wpath), "config": [rel(CONFIG), spec["base_config"]],
        "selected_step": st["best"]["step"], "selected_val_nrmse_rollout": st["best"]["val_nrmse_rollout"],
        "best_trained_step": min(trained, key=lambda c: c["val_nrmse_rollout"])["step"] if trained else None,
        "checkpoints": st["ckpts"], "loss_history_every100": st["hist"], "val": val,
        "flops_per_step_xla": step_flops, "train_flops_total_xla": step_flops * steps,
        "eval_flops_checkpointing": fwd * u_val.shape[0] * bl.N_STEPS * len(st["ckpts"]),
        "flops_forward_per_call_xla": fwd, "n_checkpoint_evals": len(st["ckpts"]),
        "wall_train_s": st["wall_train"], "wall_eval_s": st["wall_eval"], "params_total": total,
        "params_nonzero": nonzero, "threads": bl.thread_setting(), "resumed_at": st["resumed_at"],
        "started": st["started"], "finished": now(), "jax": jax.__version__,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }
    return summary


# ---------------------------------------------------------------- queue runner
def run_one(spec: dict, cfg: dict) -> None:
    d = OUT / spec["id"]
    if (d / "DONE.json").exists():
        print(json.dumps({"skip_done": spec["id"]}), flush=True)
        return
    t0 = time.perf_counter()
    print(json.dumps({"start": spec["id"], "time": now()}), flush=True)
    s = run_45(spec, cfg) if spec["approach"] in (4, 5) else run_6(spec, cfg)
    s["wall_script_s_last_session"] = time.perf_counter() - t0
    atomic_json(d / "summary.json", s)
    atomic_json(d / "DONE.json", {"id": spec["id"], "finished": now(), "val_nrmse_rollout": s["val"]["nrmse_rollout"]})
    for f in ("ckpt.pt", "ckpt.eqx"):
        if (d / f).exists():
            (d / f).unlink()   # resumable checkpoint no longer needed once the run is complete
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


# ---------------------------------------------------------------- timing
def cmd_time45(n: int) -> None:
    import torch
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    c2 = v2.load_cfg()
    dev = v1.device()
    out = []
    for nu, rho in [(0.001, 1.0), (0.001, 10.0)]:
        u = torch.as_tensor(v1.load_split("train", nu, rho)[:50], device=dev)
        u_val = v1.load_split("val", nu, rho)
        u_val_t, ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
        net = v1.initial_net(4, nu, rho, 0).to(dev).train()
        opt, _ = v2.make_opt(net, 1e-6, 1.0, 100)
        row = {"pair": [nu, rho], "hidden": net.conv1.out_channels}
        for m in (1, 5, 20):
            ts = []
            for rep in range(n + 3):
                v1.sync(dev)
                t0 = time.perf_counter()
                traj = u[torch.randint(0, 50, (c2["batch_size"],), device=dev)][:, :m + 1]
                x = traj[:, 0][:, None, :]
                loss = 0.0
                for k in range(1, m + 1):
                    x = net(x)
                    loss = loss + torch.mean((x[:, 0] - traj[:, k]) ** 2)
                opt.zero_grad(set_to_none=True)
                (loss / m).backward()
                opt.step()
                v1.sync(dev)
                if rep >= 3:
                    ts.append(time.perf_counter() - t0)
            row[f"s_per_step_m{m}"] = float(np.median(ts))
        t0 = time.perf_counter()
        v2.val_rollout(net.eval(), u_val_t, ref)
        row["s_per_val_eval"] = time.perf_counter() - t0
        cur = c2["unroll_curriculum"]
        row["est_s_per_100k_train"] = 1e5 * (0.2 * row["s_per_step_m1"] + 0.3 * row["s_per_step_m5"]
                                             + 0.5 * row["s_per_step_m20"])
        out.append(row)
        print(json.dumps(row), flush=True)


def cmd_time6(n: int) -> None:
    import equinox as eqx
    import exponax as ex
    import jax
    import jax.numpy as jnp

    from src.train import baselines_fisher_kpp as bl

    for model in ("fno", "unet"):
        for nu, rho in [(0.001, 1.0)]:
            c6 = bl.load_cfg(bl.CONFIGS / f"{model}_nu{nu}_rho{rho}.json")
            u = bl.load_split("train", nu, rho)[:10]
            u_val = bl.load_split("val", nu, rho)
            net = bl.make_net(c6, jax.random.PRNGKey(0))
            trainer = bl.make_trainer(c6, u)
            opt_state = trainer.optimizer.init(eqx.filter(net, eqx.is_array))
            step = eqx.filter_jit(trainer.step_fn)
            data = trainer.trajectory_sub_stacker(jnp.arange(20))
            net, opt_state, loss = step(net, opt_state, data)
            jax.block_until_ready(loss)
            t0 = time.perf_counter()
            for i in range(n):
                data = trainer.trajectory_sub_stacker(jnp.arange(i * 20, (i + 1) * 20) % 2000)
                net, opt_state, loss = step(net, opt_state, data)
            jax.block_until_ready(loss)
            sps = (time.perf_counter() - t0) / n

            @eqx.filter_jit
            def val_roll(model_, u0):
                return jax.vmap(ex.rollout(model_, bl.N_STEPS, include_init=False))(u0)

            val_roll(net, jnp.asarray(u_val[:, 0])).block_until_ready()
            t0 = time.perf_counter()
            val_roll(net, jnp.asarray(u_val[:, 0])).block_until_ready()
            print(json.dumps({"model": model, "pair": [nu, rho], "s_per_step": sps,
                              "s_per_val_eval": time.perf_counter() - t0, "est_s_per_100k_train": sps * 1e5,
                              "threads": bl.thread_setting()}), flush=True)


# ---------------------------------------------------------------- records
LLM_SETTINGS = {
    "role": "phase 5 B/C training session (Claude Code subagent) wrote the training code and ran it; no LLM-built "
            "weights here (approach 4 starts from the closed-form approach 3 net of src/build/fisher_kpp_wsp.py)",
    "model": "claude-opus-5-5", "effort": "not recorded", "max_tokens": "not recorded",
    "claude_code_version": "not recorded", "plan": "subscription", "tools": "enabled",
}


def done_summaries() -> list[dict]:
    sch = json.loads(SCHEDULE.read_text())
    out = []
    for q in sch["queues"].values():
        for spec in q:
            p = OUT / spec["id"] / "summary.json"
            if (OUT / spec["id"] / "DONE.json").exists() and p.exists():
                out.append(json.loads(p.read_text()))
    return out


def _val_fields(v: dict) -> dict:
    keys = ("nrmse_step", "nrmse_step_t0", "nrmse_step_all_levels", "nrmse_rollout", "nrmse_rollout_t0.25",
            "nrmse_rollout_t0.5", "nrmse_rollout_t1.0", "stable_horizon", "finite", "rollout_range")
    return {k: v[k] for k in keys if k in v}


def record_45(s: dict, cfg: dict) -> dict:
    import torch
    from src.build.fisher_kpp_wsp import DT, NX, build_model, choose_intervals, flops_per_point, memory_mb
    from src.eval.records import hardware
    from src.train import posttrain_fisher_kpp_v2 as v2

    c2 = v2.load_cfg()
    nu, rho = s["pair"]
    net = build_model(choose_intervals(rho, DT)).to(torch.float32)
    net.load_state_dict(torch.load(ROOT / s["weights"], map_location="cpu"))
    fl = flops_per_point(net)
    tf = s["train_flops"]
    return {
        "approach": s["approach"], "phase": 5, "variant": s["variant"], "run_id": s["id"],
        "label": ("approach 3 post-trained by gradient descent (v2 rollout objective)" if s["approach"] == 4 else
                  "approach 3's architecture from PyTorch default random init (v2 rollout objective)")
                 + f", {s['steps']:,} steps, {s['n_train']} training trajectories",
        "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho}, "grid": NX, "dt": DT, "coarsening": 1,
        "n_train_trajectories": s["n_train"],
        "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
        "note": "test fields null: the phase 5 evaluation session runs test once; val_* on the validation split",
        **{f"val_{k}": v for k, v in _val_fields(s["val"]).items()},
        "selection": cfg["selection"], "selected_checkpoint_step": s["selected_step"],
        "params_total": s["params_total"], "params_nonzero": s["params_nonzero"],
        "flops_per_time_unit": fl["dense"] * NX * round(1 / DT),
        "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * NX * round(1 / DT),
        "flops_method": "analytic per grid point per step (src.build.fisher_kpp_wsp.flops_per_point) x 256 x 200",
        "peak_memory_mb": {"inference_analytic_batch1_float32": memory_mb(net, 1, 4),
                           "training_process_max_rss": s["max_rss_mb"]},
        "wallclock_s_per_time_unit": None, "wallclock_note": "inference timing left to the evaluation session",
        "build_cost": None,
        "training_cost": {
            "steps": s["steps_done"], "steps_planned": s["steps"], "lr_sweep": "none (phase 1 v2 LR reused)",
            "lr": s["lr"], "readout_lr_factor": s["readout_lr_factor"],
            "lr_source": f"data/models/approach{s['approach']}_v2/nu{nu}_rho{rho}_summary.json (phase 1 v2 selection)",
            "batch_size": s["batch_size"], "unroll_curriculum": s["unroll_curriculum"],
            "optimizer": c2["optimizer"], "schedule": c2["schedule"], "loss": c2["loss"],
            "flops_total": tf["total"], "flops_breakdown": tf, "flops_checkpoint_evals": s["eval_flops_checkpointing"],
            "n_checkpoint_evals": s["n_checkpoint_evals"],
            "flops_method": "as v2: forward = dense FLOPs per point x 256 x batch x m per step; backward = 2 x "
                            "forward; loss 3 per predicted point; Adam 12 per parameter per step",
            "wallclock_s_train": s["wall_train_s"], "wallclock_s_checkpoint_evals": s["wall_eval_s"],
            "device": f"{s['device']} ({hardware()}), torch threads 2; approach 6 CPU job ran beside it",
            "dtype": "float32", "n_train_trajectories": s["n_train"], "subset_seed": s["subset_seed"],
            "train_indices": s["train_indices"], "n_val_trajectories_for_selection": s["n_val_trajectories"],
            "budget_rule": "identical for approaches 4 and 5 (steps, batch, optimizer, schedule, curriculum, batch "
                           "sequence, selection); B and C use 100,000 steps",
        },
        "llm_settings": {**LLM_SETTINGS, "date": s["finished"][:10]},
        "provenance": {"seed": {"init": s["seed_init"], "batch": s["seed_batch"], "subset": s["subset_seed"]},
                       "config": s["config"], "schedule": rel(SCHEDULE), "weights": s["weights"] + " (gitignored)",
                       "script": "src/train/phase5_budget_data.py", "detail": rel(DETAIL), "resumed_at": s["resumed_at"]},
    }


def record_6(s: dict, cfg: dict) -> dict:
    from src.eval.records import hardware

    nu, rho = s["pair"]
    return {
        "approach": 6, "phase": 5, "variant": s["variant"], "run_id": s["id"], "model": s["model"],
        "label": f"{s['model']} trained by us (APEBench/pdequinox {s['network']}, trainax one-step supervised), "
                 f"{s['steps']:,} steps, {s['n_train']} training trajectories",
        "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho}, "grid": 256, "dt": 0.005, "coarsening": 1,
        "n_train_trajectories": s["n_train"],
        "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
        "note": "test fields null: the phase 5 evaluation session runs test once; val_* on the validation split "
                "(val_nrmse_step = first step from the true initial state, as in phase 1 approach 6)",
        **{f"val_{k}": v for k, v in _val_fields(s["val"]).items()},
        "selection": cfg["selection"], "selected_checkpoint_step": s["selected_step"],
        "params_total": s["params_total"], "params_nonzero": s["params_nonzero"],
        "flops_per_time_unit": s["flops_forward_per_call_xla"] * 200,
        "flops_method": "XLA cost_analysis of one network step at batch 1 x 200 steps per time unit (CPU backend)",
        "peak_memory_mb": {"training_process_max_rss": s["max_rss_mb"]},
        "wallclock_s_per_time_unit": None, "wallclock_note": "inference timing left to the evaluation session",
        "build_cost": None,
        "training_cost": {
            "steps": s["steps"], "batch_size": s["batch_size"], "optim_config": s["optim_config"],
            "lr": "warmup_cosine peak 1e-3 (APEBench default, as phase 1)", "unroll": "1 (one-step supervised)",
            "flops_per_step_xla": s["flops_per_step_xla"], "flops_total": s["train_flops_total_xla"],
            "flops_checkpoint_evals": s["eval_flops_checkpointing"], "n_checkpoint_evals": s["n_checkpoint_evals"],
            "wallclock_s_train": s["wall_train_s"], "wallclock_s_checkpoint_evals": s["wall_eval_s"],
            "n_train_trajectories": s["n_train"], "n_train_windows": s["n_train_windows"], "epochs": s["epochs"],
            "subset_seed": s["subset_seed"], "train_indices": s["train_indices"],
            "hardware": f"JAX {s['jax']} CPU, {hardware()}; threads {s['threads']}",
        },
        "llm_settings": {**LLM_SETTINGS, "date": s["finished"][:10]},
        "provenance": {"seed": {"init": s["seed_init"], "batch_order": s["seed_batch"], "subset": s["subset_seed"]},
                       "config": s["config"], "schedule": rel(SCHEDULE), "weights": s["weights"] + " (gitignored)",
                       "script": "src/train/phase5_budget_data.py", "detail": rel(DETAIL), "resumed_at": s["resumed_at"]},
    }


def cmd_record() -> None:
    from src.eval.records import RUNS, append

    cfg = load_cfg()
    seen = set()
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            r = json.loads(line)
            if r.get("phase") == 5 and "run_id" in r:
                seen.add(r["run_id"])
    for s in done_summaries():
        if s["id"] in seen:
            continue
        rec = record_45(s, cfg) if s["approach"] in (4, 5) else record_6(s, cfg)
        append(rec)
        with DETAIL.open("a") as fh:
            fh.write(json.dumps({"run_id": s["id"], "summary": s}) + "\n")
        print(json.dumps({"appended": s["id"], "val_rollout": s["val"]["nrmse_rollout"]}), flush=True)


# ---------------------------------------------------------------- figures
COLORS = {"4": "#2a78d6", "5": "#eb6834", "FNO": "#1baf7a", "U-Net": "#eda100"}
MARKERS = {"4": "o", "5": "s", "FNO": "^", "U-Net": "D"}


def table() -> dict:
    """{(pair, series, N): val rollout nRMSE}; N = 1,000 from B (4/5) and phase 1 (6, final checkpoint)."""
    t = {}
    for s in done_summaries():
        key = str(s["approach"]) if s["approach"] in (4, 5) else s["model"]
        t[(tuple(s["pair"]), key, s["n_train"], s["variant"])] = s["val"]["nrmse_rollout"]
    for nu, rho in load_cfg()["pairs"]:
        tg = f"nu{float(nu)}_rho{float(rho)}"
        for m, name in (("fno", "FNO"), ("unet", "U-Net")):
            p = ROOT / "results" / "approach6_fisher_kpp" / f"{m}_{tg}_train.json"
            if p.exists():
                t[((nu, rho), name, 1000, "phase1")] = json.loads(p.read_text())["val"]["nrmse_rollout"]
        for ap in (4, 5):
            p = ROOT / "data" / "models" / f"approach{ap}_v2" / f"{tg}_summary.json"
            if p.exists():
                s = json.loads(p.read_text())
                t[((nu, rho), str(ap), 1000, "v2-15k")] = s["val"]["nrmse_rollout"]
                t[((nu, rho), "3", 0, "untrained")] = s["approach3_untrained_val_float32"]["nrmse_rollout"]
    return t


def cmd_plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = table()
    pairs = [tuple(p) for p in load_cfg()["pairs"]]
    figdir = ROOT / "docs" / "findings" / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, pr in zip(axs, pairs):
        for key in ("4", "5", "FNO", "U-Net"):
            pts = []
            for n in (1, 10, 100, 1000):
                var = f"data-N{n}" if n < 1000 else ("v2-100k" if key in ("4", "5") else "phase1")
                if (pr, key, n, var) in t:
                    pts.append((n, t[(pr, key, n, var)]))
            if pts:
                lab = {"4": "approach 4", "5": "approach 5"}.get(key, f"6 {key}")
                ax.plot(*zip(*pts), color=COLORS[key], marker=MARKERS[key], lw=2, ms=6, label=lab)
        a3 = t.get((pr, "3", 0, "untrained"))
        if a3 is not None:
            ax.axhline(a3, color="#888888", lw=1, ls="--", label="approach 3 (no training)")
        ax.set(xscale="log", yscale="log", xlabel="training trajectories N", title=f"nu = {pr[0]:g}, rho = {pr[1]:g}")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    axs[0].set_ylabel("validation rollout nRMSE (200 steps)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "phase5_val_vs_ntrain.png", dpi=150)
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
    for ax, pr in zip(axs, pairs):
        for j, key in enumerate(("4", "5")):
            for i, var in enumerate(("v2-15k", "v2-100k")):
                v = t.get((pr, key, 1000, var))
                if v is not None:
                    ax.bar(j * 2.5 + i, v, width=0.9, color=COLORS[key], alpha=0.45 if i == 0 else 1.0,
                           edgecolor="white", linewidth=2)
                    ax.text(j * 2.5 + i, v, f"{v:.1e}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks([0, 1, 2.5, 3.5], ["4: 15k", "4: 100k", "5: 15k", "5: 100k"])
        ax.set(yscale="log", title=f"nu = {pr[0]:g}, rho = {pr[1]:g}")
    axs[0].set_ylabel("validation rollout nRMSE")
    fig.tight_layout()
    fig.savefig(figdir / "phase5_15k_vs_100k.png", dpi=150)
    rows = sorted(t.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
    print(json.dumps([[list(k[0]), k[1], k[2], k[3], v] for k, v in rows]))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("time45").add_argument("--n", type=int, default=30)
    sub.add_parser("time6").add_argument("--n", type=int, default=300)
    sub.add_parser("queue").add_argument("--name", required=True)
    sub.add_parser("record")
    sub.add_parser("plot")
    a = p.parse_args()
    if a.cmd == "time45":
        cmd_time45(a.n)
    elif a.cmd == "time6":
        cmd_time6(a.n)
    elif a.cmd == "queue":
        cmd_queue(a.name)
    elif a.cmd == "record":
        cmd_record()
    else:
        cmd_plot()


if __name__ == "__main__":
    main()
