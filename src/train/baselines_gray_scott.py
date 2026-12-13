"""Approach 6 baselines for Gray-Scott 2D at 64 x 64: FNO and U-Net trained by us
(brief: briefs/train_baselines_gray_scott.md). 2D port of src/train/baselines_fisher_kpp.py.

Architectures: APEBench's constructors (apebench.components.architecture_dict -> pdequinox ClassicFNO / ClassicUNet,
2 spatial dims, 2 channels (A, B) in and out, periodic). Optimizer and LR schedule: APEBench's optimizer_dict /
lr_scheduler_dict parsing the APEBench optim_config string. Trainer: trainax SupervisedTrainer (one-step supervised
MSE, num_rollout_steps=1), fed with OUR arrays from data/gray_scott/{train,val}/{regime}.npz on the 64 x 64 grid
u[..., ::2, ::2]. One network call = one stored snapshot (10 time units). APEBench never generates data here.

Usage (from repo root):
  uv run python -m src.train.baselines_gray_scott train --config src/train/configs/gray_scott/<name>.json
  uv run python -m src.train.baselines_gray_scott time  --config ... [--n 30]   # time per training step only
  uv run python -m src.train.baselines_gray_scott test  --all                   # ONE-TIME test evaluation + records
  uv run python -m src.train.baselines_gray_scott test  --all --dry-val-dir src/train/configs/gray_scott
                                                        # same pipeline on VALIDATION, prints, appends nothing

Phase 3 coarsening (brief: briefs/phase3_train_baselines_coarsening.md): a config with "coarsening": k (k = 2, 4, 8)
trains on u[..., ::2k, ::2k] of the stored 128 x 128 data (grid 64 / k); one call is still one snapshot (10 time
units). Weights and train summaries go to data/models/approach6_coarse/gray_scott_k{k}/. Coarse models are never
evaluated on test here; records with validation metrics and null test fields:
  uv run python -m src.train.baselines_gray_scott record --coarsening k
Configs without "coarsening" (k = 1) behave exactly as before.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import equinox as eqx
import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import optax
import trainax as tx
from apebench.components import activation_fn_dict, architecture_dict, lr_scheduler_dict, optimizer_dict

from src.eval import metrics

# Same values as src.reference.exponax_gray_scott.REGIMES (not imported: that module enables jax_enable_x64).
# load_split checks them against each data file's metadata.
REGIMES = {"gliders": (0.014, 0.054), "bubbles": (0.098, 0.057), "maze": (0.029, 0.057),
           "worms": (0.058, 0.065), "spirals": (0.018, 0.051), "spots": (0.030, 0.062)}

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gray_scott"
MODELS = ROOT / "data" / "models" / "approach6_gs"        # weights: gitignored, never committed
SUMMARIES = ROOT / "results" / "approach6_gray_scott"     # small JSON summaries (committed)
CONFIGS = ROOT / "src" / "train" / "configs" / "gray_scott"
TEST_MARKER = SUMMARIES / "TEST_EVALUATED.json"
DT = 10.0          # time units per stored snapshot = per network call
GRID = 64
N_ROLL = 30        # protocol rollout: t = 10 ... 300
N_LONG = 100       # stability check: t = 10 ... 1000
_TEST_UNLOCKED = [False]
MODELS_COARSE = ROOT / "data" / "models" / "approach6_coarse"   # phase 3: gray_scott_k{k}/, gitignored
CONFIGS_COARSE = ROOT / "src" / "train" / "configs"             # phase 3: gray_scott_k{k}/
DETAIL_COARSE = ROOT / "results" / "coarsening" / "approach6_train_baselines.jsonl"
SCHEME_DT = {1: 1.0, 2: 2.0, 4: 5.0, 8: 10.0}   # coarse-scheme sub-step per k (docs/PLAN.md, phase 3); context only


def coarsening(cfg: dict) -> int:
    return int(cfg.get("coarsening", 1))


def grid_of(cfg: dict) -> int:
    return GRID // coarsening(cfg)


def models_dir(cfg: dict) -> Path:
    k = coarsening(cfg)
    return MODELS if k == 1 else MODELS_COARSE / f"gray_scott_k{k}"


def summaries_dir(cfg: dict) -> Path:
    """k = 1: committed results/approach6_gray_scott/; k > 1: next to the weights (detail compiled at record time)."""
    return SUMMARIES if coarsening(cfg) == 1 else models_dir(cfg)


# ---------------------------------------------------------------- helpers
def load_cfg(path) -> dict:
    cfg = json.loads(Path(path).read_text())
    p = Path(path).resolve()
    cfg["_path"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    return cfg


def data_file(split: str, regime: str, k: int = 1) -> Path:
    if split == "test" and k != 1:
        raise RuntimeError("phase 3 training session: the test split is never opened for coarsened models")
    if split == "test" and not _TEST_UNLOCKED[0]:
        raise RuntimeError("test split is locked until the one-time test evaluation")
    return DATA / split / f"{regime}.npz"


def load_split(split: str, regime: str, c: int = 1) -> np.ndarray:
    """Returns u on the 64 x 64 grid: (n, 101, 2, 64, 64), float32; coarsening c: u[..., ::2c, ::2c] (64 / c)."""
    with np.load(data_file(split, regime, c)) as z:
        assert z["u"].shape[-2:] == (128, 128), z["u"].shape
        u = np.ascontiguousarray(z["u"][..., ::2 * c, ::2 * c]).astype(np.float32)
        meta = json.loads(str(z["meta"]))
    f, k = REGIMES[regime]
    assert meta["regime"] == regime and abs(meta["f"] - f) < 1e-12 and abs(meta["k"] - k) < 1e-12, meta
    assert u.shape[1:] == (101, 2, GRID // c, GRID // c), u.shape
    return u


def make_net(cfg: dict, key):
    parts = cfg["network"].split(";")
    act = activation_fn_dict[parts[-1].lower()](parts[-1])
    arch_cfg = ";".join(parts[:-1])
    return architecture_dict[parts[0].lower()](arch_cfg, 2, grid_of(cfg), 2, act, key)


def make_optimizer(cfg: dict) -> optax.GradientTransformation:
    """Same parsing as apebench.BaseScenario.get_optimizer."""
    a = cfg["optim_config"].split(";")
    n = int(a[1])
    sched = lr_scheduler_dict[a[2].lower()](";".join(a[2:]), n)
    return optimizer_dict[a[0].lower()](cfg["optim_config"])(sched)


def num_steps(cfg: dict) -> int:
    return int(cfg["optim_config"].split(";")[1])


def count_params(net) -> tuple[int, int]:
    leaves = jax.tree_util.tree_leaves(eqx.filter(net, eqx.is_array))
    total = sum(int(x.size) for x in leaves)
    nonzero = sum(int(np.count_nonzero(np.asarray(x))) for x in leaves)
    return total, nonzero


def rollout_fn(net, n_steps: int):
    """u0 (b, 2, 64, 64) -> (b, n_steps + 1, 2, 64, 64), including the initial state."""
    return eqx.filter_jit(jax.vmap(ex.rollout(net, n_steps, include_init=True)))


def _first_over(per_t_mean: np.ndarray, thr: float) -> int:
    return metrics.stable_horizon(np.nan_to_num(per_t_mean, nan=np.inf), thr)


def evaluate(net, u: np.ndarray, batch: int = 10) -> dict:
    """Gray-Scott protocol (docs/PLAN.md): teacher-forced one-step at every level 0..99; rollout from t = 0 over
    100 snapshots, of which the first 30 are the protocol rollout and all 100 the stability check."""
    one = eqx.filter_jit(jax.vmap(net))
    x = u[:, :-1].reshape(-1, *u.shape[2:])
    step = np.concatenate([np.asarray(one(jnp.asarray(x[i:i + 50]))) for i in range(0, len(x), 50)])
    step = step.reshape(u.shape[0], u.shape[1] - 1, *u.shape[2:])
    s_nr = metrics.nrmse_per_time(step, u[:, 1:])     # (n, 100)
    s_vr = metrics.vrmse_per_time(step, u[:, 1:])
    roll = rollout_fn(net, N_LONG)
    preds = np.concatenate([np.asarray(roll(jnp.asarray(u[i:i + batch, 0]))) for i in range(0, len(u), batch)])
    r_nr = metrics.nrmse_per_time(preds[:, 1:], u[:, 1:])
    r_vr = metrics.vrmse_per_time(preds[:, 1:], u[:, 1:])
    nr30, vr30 = r_nr[:, :N_ROLL].mean(0), r_vr[:, :N_ROLL].mean(0)
    nr100, vr100 = r_nr.mean(0), r_vr.mean(0)
    p30 = preds[:, 1:N_ROLL + 1]
    return {
        "nrmse_step": float(s_nr.mean()), "vrmse_step": float(s_vr.mean()),
        "nrmse_step_t0": float(s_nr[:, 0].mean()), "vrmse_step_t0": float(s_vr[:, 0].mean()),
        "nrmse_rollout": float(r_nr[:, :N_ROLL].mean()), "vrmse_rollout": float(r_vr[:, :N_ROLL].mean()),
        "vrmse_rollout_1_5": float(r_vr[:, 0:5].mean()), "vrmse_rollout_6_12": float(r_vr[:, 5:12].mean()),
        "vrmse_rollout_13_30": float(r_vr[:, 12:30].mean()),
        "stable_horizon": _first_over(nr30, metrics.STABLE_HORIZON_THRESHOLD),
        "stable_horizon_threshold": metrics.STABLE_HORIZON_THRESHOLD,
        "vrmse_horizon": _first_over(vr30, 1.0), "vrmse_horizon_threshold": 1.0,
        "nrmse_rollout_per_snapshot_mean": [float(v) for v in nr30],
        "vrmse_rollout_per_snapshot_mean": [float(v) for v in vr30],
        "rollout_finite": bool(np.isfinite(p30).all()),
        "rollout_range": [float(np.nanmin(p30)), float(np.nanmax(p30))],
        "long_rollout": {
            "n_snapshots": N_LONG, "finite": bool(np.isfinite(preds).all()),
            "range": [float(np.nanmin(preds[:, 1:])), float(np.nanmax(preds[:, 1:]))],
            "range_A": [float(np.nanmin(preds[:, 1:, 0])), float(np.nanmax(preds[:, 1:, 0]))],
            "range_B": [float(np.nanmin(preds[:, 1:, 1])), float(np.nanmax(preds[:, 1:, 1]))],
            "vrmse_t1000": float(vr100[-1]), "nrmse_t1000": float(nr100[-1]),
            "stable_horizon_100": _first_over(nr100, metrics.STABLE_HORIZON_THRESHOLD),
            "vrmse_horizon_100": _first_over(vr100, 1.0),
            "vrmse_per_snapshot_mean": [float(v) for v in vr100],
        },
    }


def make_trainer(cfg: dict, train_u: np.ndarray) -> tx.trainer.SupervisedTrainer:
    return tx.trainer.SupervisedTrainer(
        jnp.asarray(train_u),
        optimizer=make_optimizer(cfg),
        num_training_steps=num_steps(cfg),
        batch_size=cfg["batch_size"],
        num_rollout_steps=1,
        cut_bptt=False,
        time_level_weights=None,
    )


def cost_of(fn, *args) -> dict:
    c = jax.jit(fn).lower(*args).compile()
    ca = c.cost_analysis()
    ca = ca[0] if isinstance(ca, (list, tuple)) else ca
    ma = c.memory_analysis()
    mem = None
    if ma is not None:
        mem = (ma.argument_size_in_bytes + ma.output_size_in_bytes + ma.temp_size_in_bytes) / 2**20
    return {"flops": float(ca.get("flops", float("nan"))), "xla_buffers_mb": mem}


def inference_costs(net, u0: np.ndarray) -> dict:
    """FLOPs (XLA cost_analysis) and buffer memory for one call at batch 1; wall-clock of 100-snapshot rollouts."""
    params, static = eqx.partition(net, eqx.is_array)
    x1 = jnp.asarray(u0[:1])

    def one_step(p, x):
        return jax.vmap(eqx.combine(p, static))(x)

    step = cost_of(one_step, params, x1)

    def roll1(p, x):
        return jax.vmap(ex.rollout(eqx.combine(p, static), N_LONG, include_init=False))(x)

    roll = cost_of(roll1, params, x1)
    out = {
        "flops_per_call": step["flops"],
        "flops_per_time_unit": step["flops"] / DT,
        "flops_rollout_xla_100": roll["flops"],
        "peak_memory_mb_inference_xla_batch1_rollout": roll["xla_buffers_mb"],
        "peak_memory_mb_inference_xla_batch1_step": step["xla_buffers_mb"],
    }
    f = rollout_fn(net, N_LONG)
    for b in (1, 10):
        xb = jnp.asarray(u0[:b])
        f(xb).block_until_ready()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            f(xb).block_until_ready()
            ts.append(time.perf_counter() - t0)
        tu = N_LONG * DT  # 1000 time units
        out[f"wallclock_s_per_time_unit_batch{b}"] = float(np.median(ts)) / tu
        out[f"wallclock_s_per_trajectory_time_unit_batch{b}"] = float(np.median(ts)) / tu / b
    return out


def training_step_flops(cfg: dict, net, trainer) -> float:
    opt = trainer.optimizer
    opt_state = opt.init(eqx.filter(net, eqx.is_array))
    data = trainer.trajectory_sub_stacker(jnp.arange(cfg["batch_size"]))
    params, static = eqx.partition(net, eqx.is_array)

    def f(p, s, d):
        m, s2, loss = trainer.step_fn(eqx.combine(p, static), s, d)
        return eqx.filter(m, eqx.is_array), s2, loss

    return cost_of(f, params, opt_state, data)["flops"]


def thread_setting() -> dict:
    return {k: os.environ.get(k) for k in ("XLA_FLAGS", "OMP_NUM_THREADS")}


def _compact_val(val: dict) -> dict:
    """Validation metrics without per-snapshot arrays (those go to the detail file)."""
    out = {key: v for key, v in val.items() if not isinstance(v, list) or key == "rollout_range"}
    out["long_rollout"] = {key: v for key, v in val["long_rollout"].items() if not isinstance(v, list) or "range" in key}
    return out


# ---------------------------------------------------------------- commands
def cmd_time(cfg: dict, n: int):
    u = load_split("train", cfg["regime"], coarsening(cfg))
    net = make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
    trainer = make_trainer(cfg, u)
    opt_state = trainer.optimizer.init(eqx.filter(net, eqx.is_array))
    step = eqx.filter_jit(trainer.step_fn)
    data = trainer.trajectory_sub_stacker(jnp.arange(cfg["batch_size"]))
    net, opt_state, loss = step(net, opt_state, data)
    jax.block_until_ready(loss)
    t0 = time.perf_counter()
    for i in range(n):
        data = trainer.trajectory_sub_stacker(jnp.arange(i * cfg["batch_size"], (i + 1) * cfg["batch_size"]))
        net, opt_state, loss = step(net, opt_state, data)
    jax.block_until_ready(loss)
    dt = (time.perf_counter() - t0) / n
    total, nonzero = count_params(net)
    out = {"config": cfg["_path"], "params_total": total, "s_per_step": dt,
           "est_10k_min": dt * 1e4 / 60, "threads": thread_setting()}
    if coarsening(cfg) != 1:
        out.update({"est_total_min": dt * num_steps(cfg) / 60, "data_shape": list(u.shape)})
    print(json.dumps(out), flush=True)


def cmd_train(cfg: dict):
    t_start = time.perf_counter()
    c = coarsening(cfg)
    u_train = load_split("train", cfg["regime"], c)
    u_val = load_split("val", cfg["regime"], c)
    if c != 1:
        assert u_train.shape[-1] == cfg["grid"] == grid_of(cfg), (u_train.shape, cfg)
    net = make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
    trainer = make_trainer(cfg, u_train)
    t0 = time.perf_counter()
    net, loss_hist = trainer(net, jax.random.PRNGKey(cfg["seed_batch"]), record_loss_every=100, spawn_tqdm=False)
    jax.block_until_ready(jax.tree_util.tree_leaves(eqx.filter(net, eqx.is_array)))
    train_wall = time.perf_counter() - t0
    mdir = models_dir(cfg)
    mdir.mkdir(parents=True, exist_ok=True)
    wpath = mdir / f"{cfg['name']}.eqx"
    eqx.tree_serialise_leaves(wpath, net)
    val = evaluate(net, u_val)
    total, nonzero = count_params(net)
    summary = {
        "name": cfg["name"], "config": cfg["_path"], "weights": str(wpath.relative_to(ROOT)),
        "params_total": total, "params_nonzero": nonzero,
        "training_steps": num_steps(cfg), "training_wallclock_s": train_wall,
        "training_s_per_step": train_wall / num_steps(cfg),
        "training_total_script_s": time.perf_counter() - t_start,
        "training_max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,  # macOS: bytes
        "threads": thread_setting(),
        "n_train_trajectories": int(u_train.shape[0]), "n_train_windows": int(u_train.shape[0] * (u_train.shape[1] - 1)),
        "loss_history_every100": [float(v) for v in np.asarray(loss_hist)],
        "val": val,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if c != 1:
        summary.update({"coarsening": c, "grid": grid_of(cfg), "dt": DT})
    sdir = summaries_dir(cfg)
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{cfg['name']}_train.json").write_text(json.dumps(summary, indent=1))
    keys = ("nrmse_step", "vrmse_step", "vrmse_step_t0", "nrmse_rollout", "vrmse_rollout", "vrmse_rollout_1_5",
            "vrmse_rollout_6_12", "vrmse_rollout_13_30", "stable_horizon", "vrmse_horizon", "rollout_finite")
    print(json.dumps({"name": cfg["name"], "train_s": round(train_wall), "final_loss": summary["loss_history_every100"][-1],
                      **{k: val[k] for k in keys}, "long_finite": val["long_rollout"]["finite"],
                      "vrmse_t1000": val["long_rollout"]["vrmse_t1000"]}), flush=True)


def cmd_test_all(dry_val_dir: str | None = None):
    """One-time test evaluation of every final model; appends one record per model to results/runs.jsonl.

    dry_val_dir: run the identical pipeline on the VALIDATION split for the configs in that directory and print
    the records without appending (code check before the single test run).
    """
    from src.eval import records

    dry = dry_val_dir is not None
    split = "val" if dry else "test"
    if not dry and TEST_MARKER.exists():
        raise SystemExit(f"test split already evaluated ({TEST_MARKER}); refusing to run again")
    cfg_paths = sorted((Path(dry_val_dir) if dry else CONFIGS).glob("*.json"))
    cfgs = [load_cfg(p) for p in cfg_paths]
    assert all(coarsening(c) == 1 for c in cfgs), "coarsened models are evaluated by the phase 3 evaluation session"
    missing = [c["name"] for c in cfgs if not (SUMMARIES / f"{c['name']}_train.json").exists()]
    if missing:
        raise SystemExit(f"models not final yet: {missing}")
    if not dry:
        assert len(cfgs) == 12, [c["name"] for c in cfgs]
        _TEST_UNLOCKED[0] = True
        TEST_MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started",
                                           "models": [c["name"] for c in cfgs]}, indent=1))
    recs = []
    git = records.git_state()
    hw = records.hardware()
    for cfg in cfgs:
        tr = json.loads((SUMMARIES / f"{cfg['name']}_train.json").read_text())
        net = make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
        net = eqx.tree_deserialise_leaves(ROOT / tr["weights"], net)
        u = load_split(split, cfg["regime"])
        res = evaluate(net, u)
        cost = inference_costs(net, u[:, 0])
        step_flops = training_step_flops(cfg, net, make_trainer(cfg, load_split("train", cfg["regime"])[:2]))
        steps = tr["training_steps"]
        f, k = REGIMES[cfg["regime"]]
        rec = {
            "approach": 6,
            "label": f"{cfg['model']} trained by us (APEBench/pdequinox {cfg['network']}, trainax one-step supervised)",
            "test_case": "gray_scott_2d",
            "params": {"regime": cfg["regime"], "f": f, "k": k, "d_A": 2e-5, "d_B": 1e-5},
            "grid": GRID, "dt": DT, "coarsening": 1,
            **{key: res[key] for key in (
                "nrmse_step", "vrmse_step", "nrmse_step_t0", "vrmse_step_t0", "nrmse_rollout", "vrmse_rollout",
                "vrmse_rollout_1_5", "vrmse_rollout_6_12", "vrmse_rollout_13_30", "stable_horizon",
                "stable_horizon_threshold", "vrmse_horizon", "vrmse_horizon_threshold", "rollout_finite",
                "rollout_range", "nrmse_rollout_per_snapshot_mean", "vrmse_rollout_per_snapshot_mean")},
            "vrmse": res["vrmse_step"],
            "long_rollout": res["long_rollout"],
            "params_total": tr["params_total"], "params_nonzero": tr["params_nonzero"],
            "flops_per_call": cost["flops_per_call"],
            "flops_per_time_unit": cost["flops_per_time_unit"],
            "flops_method": "XLA compiled cost_analysis() of one network call (one snapshot = 10 time units) at batch 1, "
                            "divided by 10 (CPU backend; FFTs counted by XLA at about 5 N log2 N; transcendentals "
                            "such as GELU's tanh not included)",
            "peak_memory_mb": {"inference_xla_buffers_batch1_rollout100": cost["peak_memory_mb_inference_xla_batch1_rollout"],
                               "inference_xla_buffers_batch1_step": cost["peak_memory_mb_inference_xla_batch1_step"],
                               "training_process_max_rss": tr["training_max_rss_mb"],
                               "note": "inference: XLA memory_analysis (arguments + outputs + temporaries) of a "
                                       "compiled call / 100-snapshot rollout at batch 1; training: max RSS of the "
                                       "training process incl. the 128 x 128 train file loaded before subsampling"},
            "wallclock_s_per_time_unit": cost["wallclock_s_per_time_unit_batch1"],
            "wallclock_s_per_time_unit_batch10_per_trajectory": cost["wallclock_s_per_trajectory_time_unit_batch10"],
            "wallclock_note": f"100-snapshot (1000 time units) jitted rollout, median of 5, JAX {jax.__version__} CPU, "
                              f"{hw}; threads {thread_setting()}; another session trained PyTorch models on MPS "
                              "at the same time",
            "build_cost": None,
            "training_cost": {
                "steps": steps, "batch_size": cfg["batch_size"], "optim_config": cfg["optim_config"],
                "flops_per_step_xla": step_flops, "flops_total_xla": step_flops * steps,
                "wallclock_s": tr["training_wallclock_s"], "s_per_step": tr["training_s_per_step"],
                "n_train_trajectories": tr["n_train_trajectories"], "n_train_windows": tr["n_train_windows"],
                "loss": "one-step supervised MSE (trainax SupervisedTrainer, num_rollout_steps=1), snapshot t -> t + 10",
                "hardware": f"JAX {jax.__version__} CPU, {hw}; threads {tr.get('threads')}",
                "final_train_loss": tr["loss_history_every100"][-1],
                "val": {key: tr["val"][key] for key in ("nrmse_step", "vrmse_step", "nrmse_rollout", "vrmse_rollout",
                                                        "stable_horizon", "vrmse_horizon")},
            },
            "llm_settings": {
                "role": "training session (Claude Code subagent) wrote the training code and ran it; "
                        "no LLM-built weights in approach 6",
                "model": "claude-opus-5-5", "effort": "not recorded", "max_tokens": "not recorded",
                "claude_code_version": "not recorded", "plan": "subscription", "tools": "enabled",
                "date": time.strftime("%Y-%m-%d"),
            },
            "provenance": {**git, "seed_init": cfg["seed_init"], "seed_batch": cfg["seed_batch"],
                           "seed": {"init": cfg["seed_init"], "batch_order": cfg["seed_batch"]},
                           "config": cfg["_path"], "code": "src/train/baselines_gray_scott.py",
                           "weights": tr["weights"] + " (gitignored)",
                           "data": f"data/gray_scott/{{train,val,test}}/{cfg['regime']}.npz, 64 x 64 = u[..., ::2, ::2] "
                                   "(train n=50, val n=10, test n=10)",
                           "test_evaluations": 0 if dry else 1},
            "notes": "Gray-Scott protocol (docs/PLAN.md), test split, run once. nrmse_step / vrmse_step: teacher-forced "
                     "one-step mean over levels 0..99; *_t0: level 0 only; nrmse/vrmse_rollout: mean over 30 snapshots "
                     "(t = 10 ... 300) of a rollout from t = 0; stable_horizon: snapshots until mean nRMSE > 0.1; "
                     "vrmse_horizon: snapshots until mean VRMSE > 1; long_rollout: 100 snapshots to t = 1000. "
                     "'vrmse' = vrmse_step (compare with The Well's one-step numbers only with care: they use 4 "
                     "snapshots of history and 128 x 128).",
        }
        recs.append(rec)
        print(json.dumps({"name": cfg["name"], **{key: rec[key] for key in (
            "nrmse_step", "vrmse_step", "vrmse_step_t0", "nrmse_rollout", "vrmse_rollout", "stable_horizon",
            "vrmse_horizon", "params_total", "flops_per_time_unit", "wallclock_s_per_time_unit")},
            "vrmse_t1000": rec["long_rollout"]["vrmse_t1000"], "long_finite": rec["long_rollout"]["finite"]}), flush=True)
    if dry:
        print(json.dumps({k: v for k, v in recs[0].items() if "per_snapshot" not in k and k != "long_rollout"}, indent=1)[:5000])
        return
    for rec in recs:
        records.append(rec)
    TEST_MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                       "models": [c["name"] for c in cfgs], "records_appended": len(recs)}, indent=1))


def cmd_record(c: int):
    """Phase 3: one record per coarsened model (validation metrics, test fields null) in results/runs.jsonl, and one
    detail line per model (loss history, per-snapshot validation curves) in
    results/coarsening/approach6_train_baselines.jsonl. Never touches the test split."""
    from src.eval import records

    assert c in (2, 4, 8), c
    cfgs = [load_cfg(p) for p in sorted((CONFIGS_COARSE / f"gray_scott_k{c}").glob("*.json"))]
    missing = [x["name"] for x in cfgs if not (summaries_dir(x) / f"{x['name']}_train.json").exists()]
    if missing:
        raise SystemExit(f"models not trained yet: {missing}")
    git = records.git_state()
    hw = records.hardware()
    DETAIL_COARSE.parent.mkdir(parents=True, exist_ok=True)
    for cfg in cfgs:
        assert coarsening(cfg) == c
        grid = grid_of(cfg)
        tr = json.loads((summaries_dir(cfg) / f"{cfg['name']}_train.json").read_text())
        net = make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
        net = eqx.tree_deserialise_leaves(ROOT / tr["weights"], net)
        u_val = load_split("val", cfg["regime"], c)
        cost = inference_costs(net, u_val[:, 0])
        step_flops = training_step_flops(cfg, net, make_trainer(cfg, load_split("train", cfg["regime"], c)[:2]))
        steps = tr["training_steps"]
        f, kk = REGIMES[cfg["regime"]]
        rec = {
            "approach": 6, "phase": 3,
            "label": f"{cfg['model']} trained by us (APEBench/pdequinox {cfg['network']}, trainax one-step supervised), "
                     f"coarsened k = {c}",
            "test_case": "gray_scott_2d",
            "params": {"regime": cfg["regime"], "f": f, "k": kk, "d_A": 2e-5, "d_B": 1e-5},
            "grid": grid, "dx": 2.0 / grid, "dt": DT, "coarsening": c,
            "substeps_per_snapshot": 1,
            "substeps_note": f"approach 6: one network call per stored snapshot (10 time units); the coarse scheme "
                             f"(approaches 1a/3/4/5) at this k uses dt = {SCHEME_DT[c]:g}, "
                             f"{int(10 / SCHEME_DT[c])} sub-steps per snapshot",
            "network": cfg["network"], "constructor_adjustment": cfg.get("constructor_adjustment"),
            "nrmse_step": None, "vrmse_step": None, "nrmse_rollout": None, "vrmse_rollout": None,
            "stable_horizon": None, "vrmse_horizon": None, "vrmse": None,
            "test_fields_note": "test fields null: the phase 3 evaluation session evaluates this model on test "
                                "(briefs/phase3_eval_coarsening.md); this training session never opened test/",
            "val": {**_compact_val(tr["val"]), "split": "val (10 trajectories, seed 1000 r + 1)"},
            "params_total": tr["params_total"], "params_nonzero": tr["params_nonzero"],
            "flops_per_call": cost["flops_per_call"],
            "flops_per_time_unit": cost["flops_per_time_unit"],
            "flops_method": "XLA compiled cost_analysis() of one network call (one snapshot = 10 time units) at batch 1, "
                            "divided by 10 (CPU backend; FFTs counted by XLA at about 5 N log2 N; transcendentals "
                            "such as GELU's tanh not included)",
            "peak_memory_mb": {"inference_xla_buffers_batch1_rollout100": cost["peak_memory_mb_inference_xla_batch1_rollout"],
                               "inference_xla_buffers_batch1_step": cost["peak_memory_mb_inference_xla_batch1_step"],
                               "training_process_max_rss": tr["training_max_rss_mb"],
                               "note": "inference: XLA memory_analysis of a compiled call / 100-snapshot rollout at "
                                       "batch 1; training: max RSS of the training process incl. the 128 x 128 train "
                                       "file loaded before subsampling"},
            "wallclock_s_per_time_unit": cost["wallclock_s_per_time_unit_batch1"],
            "wallclock_s_per_time_unit_batch10_per_trajectory": cost["wallclock_s_per_trajectory_time_unit_batch10"],
            "wallclock_note": f"100-snapshot (1000 time units) jitted rollout on validation ICs, median of 5, JAX "
                              f"{jax.__version__} CPU, {hw}; threads {thread_setting()}; other sessions used the "
                              "machine at the same time",
            "build_cost": None,
            "training_cost": {
                "steps": steps, "batch_size": cfg["batch_size"], "optim_config": cfg["optim_config"],
                "flops_per_step_xla": step_flops, "flops_total_xla": step_flops * steps,
                "wallclock_s": tr["training_wallclock_s"], "s_per_step": tr["training_s_per_step"],
                "n_train_trajectories": tr["n_train_trajectories"], "n_train_windows": tr["n_train_windows"],
                "epochs": steps * cfg["batch_size"] / tr["n_train_windows"],
                "loss": "one-step supervised MSE (trainax SupervisedTrainer, num_rollout_steps=1), snapshot t -> t + 10",
                "hardware": f"JAX {jax.__version__} CPU, {hw}; threads {tr.get('threads')}",
                "final_train_loss": tr["loss_history_every100"][-1],
            },
            "setup_session_tokens": None,
            "llm_settings": {
                "role": "training session (Claude Code subagent) wrote the training code and ran it; "
                        "no LLM-built weights in approach 6",
                "model": "claude-opus-5-5", "effort": "not recorded", "max_tokens": "not recorded",
                "claude_code_version": "not recorded", "plan": "subscription", "tools": "enabled",
                "date": time.strftime("%Y-%m-%d"),
            },
            "provenance": {**git, "seed_init": cfg["seed_init"], "seed_batch": cfg["seed_batch"],
                           "seed": {"init": cfg["seed_init"], "batch_order": cfg["seed_batch"]},
                           "config": cfg["_path"], "code": "src/train/baselines_gray_scott.py",
                           "weights": tr["weights"] + " (gitignored)",
                           "data": f"data/gray_scott/{{train,val}}/{cfg['regime']}.npz, {grid} x {grid} = "
                                   f"u[..., ::{2 * c}, ::{2 * c}] (train n=50, val n=10)",
                           "test_evaluations": 0},
            "detail": f"results/coarsening/{DETAIL_COARSE.name} (name {cfg['name']})",
        }
        detail = {"name": cfg["name"], "approach": 6, "test_case": "gray_scott_2d", "coarsening": c,
                  "config": cfg["_path"], "summary": tr, "inference_costs": cost, "training_step_flops_xla": step_flops}
        records.append(rec)
        with DETAIL_COARSE.open("a") as fh:
            fh.write(json.dumps(detail) + "\n")
        print(json.dumps({"name": cfg["name"], **{key: rec["val"][key] for key in (
            "vrmse_step", "vrmse_rollout", "vrmse_horizon", "stable_horizon")}, "params_total": rec["params_total"],
            "flops_per_time_unit": rec["flops_per_time_unit"]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "time", "test", "record"])
    ap.add_argument("--coarsening", type=int, default=None, help="record: phase 3 coarsening factor k")
    ap.add_argument("--config")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-val-dir", default=None, help="check the test pipeline on val with these configs")
    a = ap.parse_args()
    if a.cmd == "record":
        cmd_record(a.coarsening)
        return
    if a.cmd == "test":
        assert a.all, "test runs once for all models: use --all"
        cmd_test_all(a.dry_val_dir)
        return
    cfg = load_cfg(a.config)
    cmd_time(cfg, a.n) if a.cmd == "time" else cmd_train(cfg)


if __name__ == "__main__":
    main()
