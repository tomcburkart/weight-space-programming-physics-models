"""Approach 6 baselines for Fisher-KPP 1D: FNO and U-Net trained by us (brief: briefs/train_baselines_fisher_kpp.md).

Architectures: APEBench's constructors (apebench.components.architecture_dict -> pdequinox ClassicFNO / ClassicUNet,
periodic boundaries). Optimizer and LR schedule: APEBench's optimizer_dict / lr_scheduler_dict parsing the
APEBench optim_config string. Trainer: trainax SupervisedTrainer (one-step supervised MSE, num_rollout_steps=1),
fed with OUR arrays from data/fisher_kpp/{train,val}. APEBench never generates data here.

Usage (from repo root):
  uv run python -m src.train.baselines_fisher_kpp train  --config src/train/configs/fisher_kpp/<name>.json
  uv run python -m src.train.baselines_fisher_kpp time   --config ... [--n 30]   # time per training step only
  uv run python -m src.train.baselines_fisher_kpp test   --all                     # ONE-TIME test evaluation + records

Phase 3 coarsening (brief: briefs/phase3_train_baselines_coarsening.md): a config with "coarsening": k (k = 2, 4, 8)
trains on the subsampled data u[:, ::k, ::k] (grid 256 / k, one step = dt = 0.005 k, rollout 200 / k steps).
Weights and train summaries go to data/models/approach6_coarse/fisher_kpp_k{k}/. Coarse models are never evaluated
on test here (the phase 3 evaluation session does that); records with validation metrics and null test fields:
  uv run python -m src.train.baselines_fisher_kpp record --coarsening k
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

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "fisher_kpp"
MODELS = ROOT / "data" / "models" / "approach6"          # weights: gitignored, never committed
SUMMARIES = ROOT / "results" / "approach6_fisher_kpp"     # small JSON summaries (committed)
CONFIGS = ROOT / "src" / "train" / "configs" / "fisher_kpp"
TEST_MARKER = SUMMARIES / "TEST_EVALUATED.json"
DT = 0.005
N_STEPS = 200  # rollout steps, t in (0, 1]
MODELS_COARSE = ROOT / "data" / "models" / "approach6_coarse"   # phase 3: {case}_k{k}/, gitignored
CONFIGS_COARSE = ROOT / "src" / "train" / "configs"             # phase 3: fisher_kpp_k{k}/
DETAIL_COARSE = ROOT / "results" / "coarsening" / "approach6_train_baselines.jsonl"


def coarsening(cfg: dict) -> int:
    return int(cfg.get("coarsening", 1))


def dt_of(cfg: dict) -> float:
    return DT * coarsening(cfg)


def models_dir(cfg: dict) -> Path:
    k = coarsening(cfg)
    return MODELS if k == 1 else MODELS_COARSE / f"fisher_kpp_k{k}"


def summaries_dir(cfg: dict) -> Path:
    """k = 1: committed results/approach6_fisher_kpp/; k > 1: next to the weights (detail compiled at record time)."""
    k = coarsening(cfg)
    return SUMMARIES if k == 1 else models_dir(cfg)


def thread_setting() -> dict:
    return {key: os.environ.get(key) for key in ("XLA_FLAGS", "OMP_NUM_THREADS")}


# ---------------------------------------------------------------- helpers
def load_cfg(path) -> dict:
    cfg = json.loads(Path(path).read_text())
    p = Path(path).resolve()
    cfg["_path"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    return cfg


def data_file(split: str, nu: float, rho: float, k: int = 1) -> Path:
    if split == "test" and k != 1:
        raise RuntimeError("phase 3 training session: the test split is never opened for coarsened models")
    if split == "test" and not TEST_MARKER.exists() and not _TEST_UNLOCKED[0]:
        raise RuntimeError("test split is locked until the one-time test evaluation")
    return DATA / split / f"nu{float(nu)}_rho{float(rho)}.npz"


_TEST_UNLOCKED = [False]


def load_split(split: str, nu: float, rho: float, k: int = 1) -> np.ndarray:
    """Returns u with a channel axis: (n, 201, 1, 256), float32; coarsening k: u[:, ::k, ::k] -> (n, 200/k + 1, 1, 256/k)."""
    with np.load(data_file(split, nu, rho, k)) as z:
        u = z["u"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    assert abs(meta["nu"] - nu) < 1e-12 and abs(meta["rho"] - rho) < 1e-12, meta
    if k != 1:
        assert u.shape[1] == 201 and u.shape[2] == 256 and 200 % k == 0, u.shape
        u = np.ascontiguousarray(u[:, ::k, ::k])
    return u[:, :, None, :]


def make_net(cfg: dict, key):
    parts = cfg["network"].split(";")
    act = activation_fn_dict[parts[-1].lower()](parts[-1])
    arch_cfg = ";".join(parts[:-1])
    return architecture_dict[parts[0].lower()](arch_cfg, 1, cfg["grid"], 1, act, key)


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


def rollout_fn(net, n_steps: int = N_STEPS):
    """u0 (b, 1, N) -> (b, n_steps + 1, 1, N), including the initial state."""
    return eqx.filter_jit(jax.vmap(ex.rollout(net, n_steps, include_init=True)))


def evaluate(net, u: np.ndarray, batch: int = 100, dt: float = DT) -> dict:
    """Rollout from t = 0 and one-step predictions from the true state at every level.
    The rollout covers all u.shape[1] - 1 levels (200 at k = 1, 200 / k for coarsening k)."""
    n_steps = u.shape[1] - 1
    roll = rollout_fn(net, n_steps)
    preds = np.concatenate([np.asarray(roll(jnp.asarray(u[i:i + batch, 0]))) for i in range(0, len(u), batch)])
    per_t = metrics.nrmse_per_time(preds[:, 1:], u[:, 1:])  # (n, 200)
    mean_t = per_t.mean(0)
    # predicted step nearest to t = 0.25, 0.5, 1.0 (k = 1: steps 50, 100, 200; k = 8: t = 0.24, 0.48, 1.0)
    i_t = {t: max(1, round(t / dt)) for t in (0.25, 0.5, 1.0)}
    one = eqx.filter_jit(jax.vmap(jax.vmap(net)))
    step_preds = np.concatenate([np.asarray(one(jnp.asarray(u[i:i + batch, :-1]))) for i in range(0, len(u), batch)])
    step_per_t = metrics.nrmse_per_time(step_preds, u[:, 1:])
    out = {
        "nrmse_step": float(step_per_t[:, 0].mean()),          # first step from the true initial state
        "nrmse_step_all_levels": float(step_per_t.mean()),     # teacher-forced one-step error, all 200 levels
        "nrmse_rollout": float(per_t.mean()),
        "nrmse_rollout_t0.25": float(mean_t[i_t[0.25] - 1]),    # predicted step 50 -> t = 0.25
        "nrmse_rollout_t0.5": float(mean_t[i_t[0.5] - 1]),
        "nrmse_rollout_t1.0": float(mean_t[i_t[1.0] - 1]),
        "stable_horizon": metrics.stable_horizon(mean_t),
        "stable_horizon_threshold": metrics.STABLE_HORIZON_THRESHOLD,
        "nrmse_rollout_per_time_mean": [float(v) for v in mean_t],
        "finite": bool(np.isfinite(preds).all()),
        "rollout_range": [float(np.nanmin(preds)), float(np.nanmax(preds))],
    }
    if dt != DT:
        out["rollout_report_times"] = {f"t{t}": round(i * dt, 10) for t, i in i_t.items()}
    return out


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


def inference_costs(net, u0: np.ndarray, dt: float = DT) -> dict:
    """FLOPs (XLA cost_analysis) and buffer memory for one step at batch 1; wall-clock of full rollouts
    over one time unit (round(1 / dt) steps)."""
    n_tu = round(1.0 / dt)
    params, static = eqx.partition(net, eqx.is_array)
    x1 = jnp.asarray(u0[:1, 0])

    def one_step(p, x):
        return jax.vmap(eqx.combine(p, static))(x)

    step = cost_of(one_step, params, x1)

    def roll1(p, x):
        return jax.vmap(ex.rollout(eqx.combine(p, static), n_tu, include_init=False))(x)

    roll = cost_of(roll1, params, x1)
    out = {
        "flops_per_step": step["flops"],
        "flops_per_time_unit": step["flops"] * n_tu,
        "flops_rollout_xla": roll["flops"],
        "peak_memory_mb_inference_xla_batch1_rollout": roll["xla_buffers_mb"],
    }
    # wall-clock: batch 1 (latency) and batch 100 (throughput); median of 5 after warm-up
    for b in (1, 100):
        f = rollout_fn(net, n_tu)
        xb = jnp.asarray(u0[:b, 0])
        f(xb).block_until_ready()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            f(xb).block_until_ready()
            ts.append(time.perf_counter() - t0)
        out[f"wallclock_s_per_time_unit_batch{b}"] = float(np.median(ts))  # 200 (k = 1) or 200 / k steps = 1 time unit
        out[f"wallclock_s_per_trajectory_time_unit_batch{b}"] = float(np.median(ts)) / b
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


# ---------------------------------------------------------------- commands
def cmd_time(cfg: dict, n: int):
    u = load_split("train", cfg["nu"], cfg["rho"], coarsening(cfg))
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
    out = {"config": cfg["_path"], "s_per_step": dt, "est_10k_min": dt * 1e4 / 60}
    if coarsening(cfg) != 1:
        total, _ = count_params(net)
        out.update({"est_total_min": dt * num_steps(cfg) / 60, "params_total": total, "data_shape": list(u.shape),
                    "threads": thread_setting()})
    print(json.dumps(out), flush=True)


def cmd_train(cfg: dict):
    t_start = time.perf_counter()
    k = coarsening(cfg)
    u_train = load_split("train", cfg["nu"], cfg["rho"], k)
    u_val = load_split("val", cfg["nu"], cfg["rho"], k)
    if k != 1:
        assert u_train.shape[-1] == cfg["grid"] and abs(cfg["dt"] - dt_of(cfg)) < 1e-12, (u_train.shape, cfg)
    net = make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
    trainer = make_trainer(cfg, u_train)
    t0 = time.perf_counter()
    net, loss_hist = trainer(net, jax.random.PRNGKey(cfg["seed_batch"]), record_loss_every=100, spawn_tqdm=False)
    train_wall = time.perf_counter() - t0
    mdir = models_dir(cfg)
    mdir.mkdir(parents=True, exist_ok=True)
    wpath = mdir / f"{cfg['name']}.eqx"
    eqx.tree_serialise_leaves(wpath, net)
    val = evaluate(net, u_val, dt=dt_of(cfg))
    total, nonzero = count_params(net)
    summary = {
        "name": cfg["name"], "config": cfg["_path"], "weights": str(wpath.relative_to(ROOT)),
        "params_total": total, "params_nonzero": nonzero,
        "training_steps": num_steps(cfg), "training_wallclock_s": train_wall,
        "training_s_per_step": train_wall / num_steps(cfg),
        "training_total_script_s": time.perf_counter() - t_start,
        "training_max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,  # macOS: bytes
        "n_train_trajectories": int(u_train.shape[0]), "n_train_windows": int(u_train.shape[0] * (u_train.shape[1] - 1)),
        "loss_history_every100": [float(v) for v in np.asarray(loss_hist)],
        "val": val,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if k != 1:
        summary.update({"coarsening": k, "grid": cfg["grid"], "dt": dt_of(cfg), "threads": thread_setting()})
    sdir = summaries_dir(cfg)
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{cfg['name']}_train.json").write_text(json.dumps(summary, indent=1))
    v = {k: val[k] for k in ("nrmse_step", "nrmse_rollout", "nrmse_rollout_t0.25", "nrmse_rollout_t0.5",
                             "nrmse_rollout_t1.0", "stable_horizon", "finite")}
    print(json.dumps({"name": cfg["name"], "train_s": round(train_wall), "final_loss": summary["loss_history_every100"][-1], **v}))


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
        u = load_split(split, cfg["nu"], cfg["rho"])
        res = evaluate(net, u)
        cost = inference_costs(net, u)
        step_flops = training_step_flops(cfg, net, make_trainer(cfg, load_split("train", cfg["nu"], cfg["rho"])[:10]))
        steps = tr["training_steps"]
        rec = {
            "approach": 6,
            "label": f"{cfg['model']} trained by us (APEBench/pdequinox {cfg['network']}, trainax one-step supervised)",
            "test_case": "fisher_kpp_1d",
            "params": {"nu": cfg["nu"], "rho": cfg["rho"]},
            "grid": cfg["grid"], "dt": DT, "coarsening": 1,
            "nrmse_step": res["nrmse_step"],
            "nrmse_step_all_levels": res["nrmse_step_all_levels"],
            "nrmse_rollout": res["nrmse_rollout"],
            "nrmse_rollout_t0.25": res["nrmse_rollout_t0.25"],
            "nrmse_rollout_t0.5": res["nrmse_rollout_t0.5"],
            "nrmse_rollout_t1.0": res["nrmse_rollout_t1.0"],
            "stable_horizon": res["stable_horizon"],
            "stable_horizon_threshold": res["stable_horizon_threshold"],
            "rollout_finite": res["finite"], "rollout_range": res["rollout_range"],
            "params_total": tr["params_total"], "params_nonzero": tr["params_nonzero"],
            "flops_per_time_unit": cost["flops_per_time_unit"],
            "flops_method": "XLA compiled cost_analysis() of one network step at batch 1, x 200 steps per time unit "
                            "(CPU backend; XLA counts FFTs at about 5 N log2 N, checked: 12.3k FLOPs per 256-point FFT; "
                            "transcendentals such as GELU's tanh not included)",
            "peak_memory_mb": {"inference_xla_buffers_batch1_rollout": cost["peak_memory_mb_inference_xla_batch1_rollout"],
                               "training_process_max_rss": tr["training_max_rss_mb"],
                               "note": "inference: XLA memory_analysis (arguments + outputs + temporaries) of a "
                                       "compiled 200-step rollout at batch 1; training: max RSS of the training "
                                       "process incl. the 1000-trajectory dataset held in memory"},
            "wallclock_s_per_time_unit": cost["wallclock_s_per_time_unit_batch1"],
            "wallclock_s_per_time_unit_batch100_per_trajectory": cost["wallclock_s_per_trajectory_time_unit_batch100"],
            "wallclock_note": f"200-step jitted rollout, median of 5, JAX {jax.__version__} CPU, {hw}; "
                              "another session was using the machine at the same time",
            "build_cost": None,
            "training_cost": {
                "steps": steps, "batch_size": cfg["batch_size"], "optim_config": cfg["optim_config"],
                "flops_per_step_xla": step_flops, "flops_total_xla": step_flops * steps,
                "wallclock_s": tr["training_wallclock_s"], "s_per_step": tr["training_s_per_step"],
                "n_train_trajectories": tr["n_train_trajectories"], "n_train_windows": tr["n_train_windows"],
                "loss": "one-step supervised MSE (trainax SupervisedTrainer, num_rollout_steps=1)",
                "hardware": f"JAX {jax.__version__} CPU, {hw}",
                "final_train_loss": tr["loss_history_every100"][-1],
                "val": {k: tr["val"][k] for k in ("nrmse_step", "nrmse_rollout", "stable_horizon")},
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
                           "config": cfg["_path"], "code": "src/train/baselines_fisher_kpp.py",
                           "weights": tr["weights"] + " (gitignored)",
                           "data": f"data/fisher_kpp/{{train,val,test}}/nu{float(cfg['nu'])}_rho{float(cfg['rho'])}.npz "
                                   "(train seed 0 n=1000, val seed 1 n=100, test seed 2 n=100)",
                           "test_evaluations": 1},
            "notes": "nrmse_step = mean nRMSE of the first predicted step from the true initial state; "
                     "nrmse_rollout = mean over the 200 predicted steps of a rollout from t = 0; test split, run once.",
        }
        recs.append(rec)
        print(json.dumps({"name": cfg["name"], **{k: rec[k] for k in (
            "nrmse_step", "nrmse_rollout", "nrmse_rollout_t0.25", "nrmse_rollout_t0.5", "nrmse_rollout_t1.0",
            "stable_horizon", "params_total", "flops_per_time_unit", "wallclock_s_per_time_unit")}}))
    if dry:
        print(json.dumps(recs[0], indent=1)[:4000])
        return
    for rec in recs:
        records.append(rec)
    TEST_MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                       "models": [c["name"] for c in cfgs], "records_appended": len(recs)}, indent=1))


def _compact_val(val: dict) -> dict:
    """Validation metrics without per-step arrays (those go to the detail file)."""
    return {key: v for key, v in val.items() if not isinstance(v, list) or key == "rollout_range"}


def cmd_record(k: int):
    """Phase 3: one record per coarsened model (validation metrics, test fields null) in results/runs.jsonl, and one
    detail line per model (loss history, per-step validation curve) in results/coarsening/approach6_train_baselines.jsonl.
    Never touches the test split."""
    from src.eval import records

    assert k in (2, 4, 8), k
    cfgs = [load_cfg(p) for p in sorted((CONFIGS_COARSE / f"fisher_kpp_k{k}").glob("*.json"))]
    missing = [c["name"] for c in cfgs if not (summaries_dir(c) / f"{c['name']}_train.json").exists()]
    if missing:
        raise SystemExit(f"models not trained yet: {missing}")
    git = records.git_state()
    hw = records.hardware()
    DETAIL_COARSE.parent.mkdir(parents=True, exist_ok=True)
    for cfg in cfgs:
        assert coarsening(cfg) == k
        dt = dt_of(cfg)
        tr = json.loads((summaries_dir(cfg) / f"{cfg['name']}_train.json").read_text())
        net = make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
        net = eqx.tree_deserialise_leaves(ROOT / tr["weights"], net)
        u_val = load_split("val", cfg["nu"], cfg["rho"], k)
        cost = inference_costs(net, u_val, dt=dt)
        step_flops = training_step_flops(cfg, net, make_trainer(cfg, load_split("train", cfg["nu"], cfg["rho"], k)[:10]))
        steps = tr["training_steps"]
        n_roll = 200 // k
        rec = {
            "approach": 6, "phase": 3,
            "label": f"{cfg['model']} trained by us (APEBench/pdequinox {cfg['network']}, trainax one-step supervised), "
                     f"coarsened k = {k}",
            "test_case": "fisher_kpp_1d",
            "params": {"nu": cfg["nu"], "rho": cfg["rho"]},
            "grid": cfg["grid"], "dt": dt, "coarsening": k, "rollout_steps": n_roll,
            "network": cfg["network"], "constructor_adjustment": cfg.get("constructor_adjustment"),
            "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
            "test_fields_note": "test fields null: the phase 3 evaluation session evaluates this model on test "
                                "(briefs/phase3_eval_coarsening.md); this training session never opened test/",
            "val": {**_compact_val(tr["val"]), "split": "val (seed 1, n=100)",
                    "nrmse_step_def": "first step from the true initial state",
                    "nrmse_rollout_def": f"mean over the {n_roll} predicted steps of a rollout from t = 0 to t = 1"},
            "params_total": tr["params_total"], "params_nonzero": tr["params_nonzero"],
            "flops_per_call": cost["flops_per_step"],
            "flops_per_time_unit": cost["flops_per_time_unit"],
            "flops_method": f"XLA compiled cost_analysis() of one network step (dt = {dt:g}) at batch 1, x {n_roll} steps "
                            "per time unit (CPU backend; FFTs counted by XLA at about 5 N log2 N; transcendentals "
                            "such as GELU's tanh not included)",
            "peak_memory_mb": {"inference_xla_buffers_batch1_rollout": cost["peak_memory_mb_inference_xla_batch1_rollout"],
                               "training_process_max_rss": tr["training_max_rss_mb"],
                               "note": f"inference: XLA memory_analysis of a compiled {n_roll}-step rollout at batch 1; "
                                       "training: max RSS of the training process incl. the full 256-point dataset "
                                       "loaded before subsampling"},
            "wallclock_s_per_time_unit": cost["wallclock_s_per_time_unit_batch1"],
            "wallclock_s_per_time_unit_batch100_per_trajectory": cost["wallclock_s_per_trajectory_time_unit_batch100"],
            "wallclock_note": f"{n_roll}-step jitted rollout (1 time unit) on validation ICs, median of 5, JAX "
                              f"{jax.__version__} CPU, {hw}; threads {thread_setting()}; other sessions used the "
                              "machine at the same time",
            "build_cost": None,
            "training_cost": {
                "steps": steps, "batch_size": cfg["batch_size"], "optim_config": cfg["optim_config"],
                "flops_per_step_xla": step_flops, "flops_total_xla": step_flops * steps,
                "wallclock_s": tr["training_wallclock_s"], "s_per_step": tr["training_s_per_step"],
                "n_train_trajectories": tr["n_train_trajectories"], "n_train_windows": tr["n_train_windows"],
                "epochs": steps * cfg["batch_size"] / tr["n_train_windows"],
                "loss": "one-step supervised MSE (trainax SupervisedTrainer, num_rollout_steps=1)",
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
                           "config": cfg["_path"], "code": "src/train/baselines_fisher_kpp.py",
                           "weights": tr["weights"] + " (gitignored)",
                           "data": f"data/fisher_kpp/{{train,val}}/nu{float(cfg['nu'])}_rho{float(cfg['rho'])}.npz "
                                   f"subsampled u[:, ::{k}, ::{k}] (train seed 0 n=1000, val seed 1 n=100)",
                           "test_evaluations": 0},
            "detail": f"results/coarsening/{DETAIL_COARSE.name} (name {cfg['name']})",
        }
        detail = {"name": cfg["name"], "approach": 6, "test_case": "fisher_kpp_1d", "coarsening": k,
                  "config": cfg["_path"], "summary": tr, "inference_costs": cost, "training_step_flops_xla": step_flops}
        records.append(rec)
        with DETAIL_COARSE.open("a") as fh:
            fh.write(json.dumps(detail) + "\n")
        print(json.dumps({"name": cfg["name"], **{key: rec["val"][key] for key in (
            "nrmse_step", "nrmse_rollout", "stable_horizon")}, "params_total": rec["params_total"],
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
