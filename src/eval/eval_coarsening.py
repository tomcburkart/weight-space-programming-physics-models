"""Phase 3 evaluation session (briefs/phase3_eval_coarsening.md): approaches 1a, 3, 4, 5 and 6 at 2x, 4x and 8x
coarsening, Fisher-KPP 1D and Gray-Scott 2D (both Gray-Scott variants for 1a / 3 / 4 / 5), on the held-out test split.

Reuses src/eval/eval_fisher_kpp.py and src/eval/eval_gray_scott.py through their coarsening option
(set_coarsening; k = 1 behaviour unchanged): loaders, the NumPy coarse scheme runners, the network runners and the
score functions (identical metrics to phases 1 and 2). Approach 4 / 5 weights are loaded with the training session's
code (src.train.posttrain_coarsening.fk_load / gs_load), approach 3 with src.build.coarsening_wsp, approach 6 with
the training session's code (src.train.baselines_{fisher_kpp,gray_scott}: load_cfg, make_net, equinox weights).

Parts (one process each; approach 6 runs in JAX without x64, the others in PyTorch):
  fk    Fisher-KPP, k = 2, 4, 8: 1a, 3 (float32, plus a float64 check), 4, 5 (v2-rollout)
  gs    Gray-Scott, k = 2, 4, 8, variants grid-and-time (dt = 2, 5, 10) and grid-only (dt = 1): 1a, 3 (float32 on MPS,
        float64 check on CPU for gliders), 4, 5 (gs-rollout / gs-rollout-grid-only), plain GrayScottNet module
  a6fk  approach 6 FNO and U-Net, Fisher-KPP
  a6gs  approach 6 FNO and U-Net, Gray-Scott (one call per snapshot, so only the grid variant exists)

Commands (repo root):
  uv run python -m src.eval.eval_coarsening inputs               # timing inputs from own seeds (no dataset states)
  uv run python -m src.eval.eval_coarsening val-dry --part P     # whole pipeline on validation, records built only
  uv run python -m src.eval.eval_coarsening time --part P        # inference cost (own inputs)
  uv run python -m src.eval.eval_coarsening test --part P        # ONE-TIME test evaluation of the part (marker)
  uv run python -m src.eval.eval_coarsening record --part P      # records from the saved test results (once)
  uv run python -m src.eval.eval_coarsening summary              # tables and figures (k = 1 from phase 1 / 2 records)

Test data: data/fisher_kpp/test u[:, ::k, ::k], data/gray_scott/test u[..., ::2k, ::2k]. Marker:
results/eval_coarsening/TEST_EVALUATED.json (one entry per part; a part listed there is never run again).
Predictions: data/eval_coarsening/{split}/{part}/k{k}/{model}_{pair or regime}.npz (step, roll; float32).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "eval_coarsening"
PRED = ROOT / "data" / "eval_coarsening"
MARKER = OUT / "TEST_EVALUATED.json"
LOCK = OUT / ".marker.lock"
RUNS = ROOT / "results" / "runs.jsonl"
DETAIL_DIR = ROOT / "results" / "coarsening"
TOKENS = ROOT / "results" / "session_tokens.jsonl"
INPUTS = PRED / "timing_inputs.npz"
KS = (2, 4, 8)
VARIANTS = ("grid-and-time", "grid-only")
PARTS = ("fk", "gs", "a6fk", "a6gs")
VAR45 = {"fk": "v2-rollout", "grid-and-time": "gs-rollout", "grid-only": "gs-rollout-grid-only"}
CASE_PT = {"grid-and-time": "gt", "grid-only": "go"}
F64_REGIME = "gliders"
FK_TIMING_SEED, GS_TIMING_SEED = 3000, 30000     # the phase 1 / phase 2 timing seeds (dataset seeds: 0-2, 1000 r + 0-2)
SESSION_START_UTC = "2026-11-28T06:53:40Z"
SESSIONS = {"build_fk_gt": "agent-a305f3832f98886ae", "build_go": "agent-aef2f2537292764bd",
            "train45": "agent-aa0b2a0f224536b0e", "train6": "agent-ada294e01897dbbe0"}
LLM_SETTINGS = {"model_id": "claude-opus-5-5", "effort_or_thinking": "Claude Code default (not set)",
                "max_tokens": "Claude Code default (not exposed)", "claude_code_version": "2.1.326",
                "plan": "subscription (ANTHROPIC_API_KEY not set)", "tools": "enabled (shell, file read/write)",
                "date": "2026-11-28",
                "role": "phase 3 evaluation session (briefs/phase3_eval_coarsening.md); wrote and ran the evaluation "
                        "code only, no LLM call at inference time"}
_TEST_OK = [False]


def log(s):
    print(s, flush=True)


def part_keys(part: str) -> list[str]:
    return [f"gs_{v}" for v in VARIANTS] if part == "gs" else [part]


# ---------------------------------------------------------------- small helpers
def r5(x):
    """Floats to 5 significant digits, non-finite floats to strings (strict JSON for results/)."""
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return str(x)
        return float(f"{x:.5g}")
    if isinstance(x, dict):
        return {k: r5(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r5(v) for v in x]
    if isinstance(x, np.ndarray):
        return r5(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    return x


def unr5(x):
    if isinstance(x, str) and x in ("inf", "-inf", "nan"):
        return float(x)
    if isinstance(x, dict):
        return {k: unr5(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unr5(v) for v in x]
    return x


def sanitize(obj, path="", found=None):
    """Non-finite floats -> None (strict JSON in runs.jsonl), their paths listed in found."""
    if isinstance(obj, float) and not math.isfinite(obj):
        found.append({"field": path, "value": str(obj)})
        return None
    if isinstance(obj, dict):
        return {k: sanitize(v, f"{path}.{k}" if path else k, found) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v, f"{path}[{i}]", found) for i, v in enumerate(obj)]
    return obj


def save_pred(split, pkey, k, name, key, step, roll):
    d = PRED / split / pkey / f"k{k}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{name}_{key}.npz", step=np.asarray(step, dtype=np.float32), roll=np.asarray(roll, dtype=np.float32))


@contextlib.contextmanager
def locked():
    OUT.mkdir(parents=True, exist_ok=True)
    with LOCK.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def marker_read() -> dict:
    return json.loads(MARKER.read_text()) if MARKER.exists() else {"note": "phase 3 test evaluation, one entry per "
                                                                           "part; a listed part is never run again",
                                                                   "parts": {}}


def marker_update(part: str, **vals):
    with locked():
        m = marker_read()
        m["parts"].setdefault(part, {}).update(vals)
        MARKER.write_text(json.dumps(m, indent=1))


def marker_claim(part: str):
    with locked():
        m = marker_read()
        if part in m["parts"]:
            raise SystemExit(f"part {part} already evaluated on test ({MARKER}): {m['parts'][part]}; refusing to rerun")
        m["parts"][part] = {"status": "started", "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
        MARKER.write_text(json.dumps(m, indent=1))


def results_path(split: str, pkey: str) -> Path:
    return OUT / f"{'val' if split == 'val' else 'test'}_{pkey}.json"


def write_results(split: str, pkey: str, res: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    results_path(split, pkey).write_text(json.dumps(r5(res), indent=0))


def read_results(split: str, pkey: str) -> dict:
    return unr5(json.loads(results_path(split, pkey).read_text()))


def runs() -> list[dict]:
    return [json.loads(line) for line in RUNS.read_text().splitlines() if line.strip()]


def session_tokens(key: str) -> dict | None:
    sid = SESSIONS[key]
    for line in TOKENS.read_text().splitlines():
        s = json.loads(line)
        if s.get("session") == sid:
            return {"session": sid, "description": s.get("description"), "tokens_total": s.get("tokens_total"),
                    "input_tokens_incl_cache": s.get("input_tokens", 0) + s.get("cache_creation_input_tokens", 0)
                    + s.get("cache_read_input_tokens", 0),
                    "output_tokens_incl_thinking": s.get("output_tokens"),
                    "api_list_usd_equivalent": s.get("api_list_usd_equivalent"), "wallclock_min": s.get("wallclock_min"),
                    "source": "results/session_tokens.jsonl", "note": "shared by every record of that session"}
    return None


def same(a, b) -> bool:
    return abs(float(a) - float(b)) < 1e-12


def source_record(recs, ap: int, case: str, k: int, key, variant: str | None, model: str | None = None) -> dict | None:
    """Phase 3 build / training record of this model (test fields null)."""
    best = None
    for r in recs:
        if (r.get("approach") != ap or r.get("phase") != 3 or r.get("coarsening") != k or r.get("test_case") != case
                or r.get("nrmse_rollout") is not None or (r.get("evaluation") or {}).get("split") == "test"):
            continue
        p = r.get("params", {})
        if case == "fisher_kpp_1d":
            if not (same(p.get("nu", -1), key[0]) and same(p.get("rho", -1), key[1])):
                continue
        elif p.get("regime") != key:
            continue
        if ap == 3 and case == "gray_scott_2d" and (r.get("variant") == "grid-only") != (variant == "grid-only"):
            continue
        if ap in (4, 5) and r.get("variant") != VAR45[variant if case == "gray_scott_2d" else "fk"]:
            continue
        if ap == 6 and not r.get("label", "").startswith(model):
            continue
        best = r
    return best


# ================================================================ Fisher-KPP (torch)
def fk_part(split: str) -> dict:
    import torch
    from src.build import coarsening_wsp as cw
    from src.build.fisher_kpp_wsp import PAIRS
    from src.eval import eval_fisher_kpp as efk
    from src.train import posttrain_coarsening as ptc
    efk._TEST_UNLOCKED[0] = _TEST_OK[0]
    res, curves = {}, {}
    for k in KS:
        setup = efk.set_coarsening(k)
        res[f"k{k}"] = {}
        for nu, rho in PAIRS:
            t = efk.tag(nu, rho)
            u, meta = efk.load_split(split, nu, rho)
            R = {"n_traj": int(u.shape[0]), "grid": setup["NX"], "dt": setup["DT"], "n_steps": setup["N_STEPS"],
                 "data_meta": {q: meta[q] for q in meta if q in ("seed", "n", "nu", "rho")},
                 "data_subsampling": f"u[:, ::{k}, ::{k}]", "missing": []}
            jobs = [("1a", None, None), ("3", cw.make_fisher_kpp_net(nu, rho, k).float(), torch.float32),
                    ("3_float64", cw.make_fisher_kpp_net(nu, rho, k), torch.float64)]
            for ap in (4, 5):
                p = ptc.model_dir(ap, "fk", k) / f"{t}.pt"
                if p.exists():
                    jobs.append((str(ap), ptc.fk_load(ap, nu, rho, k), torch.float32))
                else:
                    R["missing"].append({"approach": ap, "weights": str(p.relative_to(ROOT))})
            for name, net, dtype in jobs:
                t0 = time.perf_counter()
                with np.errstate(all="ignore"):
                    step, roll = efk.predict_coarse(u, nu, rho) if name == "1a" else efk.predict_net(net, u, dtype)
                    m = efk.score(step, roll, u)
                save_pred(split, "fk", k, name, t, step, roll)
                m["eval_wall_s"] = time.perf_counter() - t0
                m["device_dtype"] = "NumPy float64 (CPU)" if name == "1a" else f"cpu {str(dtype).split('.')[-1]}"
                if k == 8:
                    m["rollout_report_times"] = {"t0.25": 0.24, "t0.5": 0.48, "t1.0": 1.0}
                R[name] = m
                log(json.dumps({"split": split, "k": k, "pair": t, "model": name, "nrmse_step": m["nrmse_step"],
                                "nrmse_rollout": m["nrmse_rollout"], "stable_horizon": m["stable_horizon"],
                                "wall_s": round(m["eval_wall_s"], 2)}))
            res[f"k{k}"][t] = R
    efk.set_coarsening(1)
    return {"fk": res}


# ================================================================ Gray-Scott (torch)
def gs_part(split: str) -> dict:
    import torch
    from src.build import coarsening_wsp as cw
    from src.build.gray_scott_wsp import REGIMES
    from src.eval import eval_gray_scott as egs
    from src.train import posttrain_coarsening as ptc
    egs._TEST_UNLOCKED[0] = _TEST_OK[0]
    out = {}
    for variant in VARIANTS:
        pkey = f"gs_{variant}"
        res, per_snap = {}, {}
        for k in KS:
            setup = egs.set_coarsening(k, variant)
            s = ptc.gs_setup(CASE_PT[variant], k)
            assert (s["grid"], s["dt"], s["substeps"]) == (setup["N"], setup["DT"], setup["SUB"]), (s, setup)
            res[f"k{k}"] = {}
            for regime in REGIMES:
                t_reg = time.perf_counter()
                f, kill = REGIMES[regime]
                u, meta = egs.load_split(split, regime)
                rv = egs.reference_variance(u)
                R = {"n_traj": int(u.shape[0]), "grid": setup["N"], "dt": setup["DT"], "substeps": setup["SUB"],
                     "box": [list(setup["A_RANGE"]), list(setup["B_RANGE"])], "chunk": setup["CHUNK"],
                     "data_meta": {q: meta[q] for q in ("seed", "n", "split", "f", "k", "ic")},
                     "data_subsampling": f"u[..., ::{2 * k}, ::{2 * k}]",
                     "reference_variance": rv["summary"], "missing": []}
                jobs = [("1a", None, None, None),
                        ("3", cw.make_gray_scott_net(f, kill, k, dtype=torch.float64, variant=variant).float(), "mps",
                         torch.float32)]
                for ap in (4, 5):
                    p = ptc.model_dir(ap, CASE_PT[variant], k) / f"{regime}.pt"
                    if p.exists():
                        jobs.append((str(ap), ptc.gs_load(s, ap, CASE_PT[variant], k, regime), "mps", torch.float32))
                    else:
                        R["missing"].append({"approach": ap, "weights": str(p.relative_to(ROOT))})
                if regime == F64_REGIME:
                    jobs.append(("3_float64", cw.make_gray_scott_net(f, kill, k, dtype=torch.float64, variant=variant),
                                 "cpu", torch.float64))
                for name, net, dev, dtype in jobs:
                    t0 = time.perf_counter()
                    with np.errstate(all="ignore"):
                        if name == "1a":
                            step, roll, track = egs.run_coarse(u, f, kill)
                        else:
                            step, roll, track = egs.run_net(net, u, dev, dtype)
                        m = egs.score(step, roll, u, track, rv["var"])
                    save_pred(split, pkey, k, name, regime, step, roll)
                    pt = m.pop("per_trajectory")
                    for q in ("nrmse_per_snapshot", "vrmse_per_snapshot"):
                        per_snap[f"k{k}__{regime}__{name}__{q}"] = np.array(pt.pop(q), dtype=np.float64)
                    m["per_trajectory"] = pt
                    m["eval_wall_s"] = time.perf_counter() - t0
                    m["device_dtype"] = ("NumPy float64 (CPU)" if name == "1a"
                                         else f"{dev} {str(dtype).split('.')[-1]}, plain GrayScottNet module")
                    R[name] = m
                    log(json.dumps({"split": split, "variant": variant, "k": k, "regime": regime, "model": name,
                                    "vrmse_step": m["vrmse_step"], "vrmse_rollout": m["vrmse_rollout"],
                                    "nrmse_rollout": m["nrmse_rollout"], "vrmse_horizon": m["vrmse_horizon"],
                                    "long_finite": m["long_finite"],
                                    "box100": (m["box_rollout_100"] or {}).get("inside_box"),
                                    "wall_s": round(m["eval_wall_s"], 1)}))
                    if dev == "mps":
                        torch.mps.empty_cache()
                res[f"k{k}"][regime] = R
                log(json.dumps({"variant": variant, "k": k, "regime": regime,
                                "regime_wall_s": round(time.perf_counter() - t_reg, 1)}))
        d = PRED / split / pkey
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "per_snapshot_metrics.npz", **per_snap)
        out[pkey] = res
    egs.set_coarsening(1)
    return out


# ================================================================ approach 6 (JAX)
def a6_setup(case: str):
    import jax
    if case == "fisher_kpp":
        from src.train import baselines_fisher_kpp as bl
    else:
        from src.train import baselines_gray_scott as bl
    assert not jax.config.read("jax_enable_x64"), "approach 6 is evaluated in float32 (x64 must stay off)"
    return bl


def a6_models(bl, case: str, k: int) -> list:
    import equinox as eqx
    import jax
    out = []
    for p in sorted((bl.CONFIGS_COARSE / f"{case}_k{k}").glob("*.json")):
        cfg = bl.load_cfg(p)
        assert int(cfg.get("coarsening", 1)) == k, cfg
        trp = bl.summaries_dir(cfg) / f"{cfg['name']}_train.json"
        if not trp.exists():
            out.append((cfg, None, None))
            continue
        tr = json.loads(trp.read_text())
        net = bl.make_net(cfg, jax.random.PRNGKey(cfg["seed_init"]))
        net = eqx.tree_deserialise_leaves(ROOT / tr["weights"], net)
        out.append((cfg, tr, net))
    return out


def a6_model_name(cfg: dict) -> str:
    return "6_FNO" if cfg["network"].lower().startswith("fno") else "6_UNet"


def a6fk_part(split: str) -> dict:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    bl = a6_setup("fisher_kpp")
    from src.eval import eval_fisher_kpp as efk
    efk._TEST_UNLOCKED[0] = _TEST_OK[0]
    res = {}
    for k in KS:
        setup = efk.set_coarsening(k)
        res[f"k{k}"] = {}
        for cfg, tr, net in a6_models(bl, "fisher_kpp", k):
            nu, rho = cfg["nu"], cfg["rho"]
            t = efk.tag(nu, rho)
            R = res[f"k{k}"].setdefault(t, {"missing": []})
            name = a6_model_name(cfg)
            if net is None:
                R["missing"].append({"approach": 6, "model": name, "config": cfg["_path"]})
                continue
            u, meta = efk.load_split(split, nu, rho)
            R.update({"n_traj": int(u.shape[0]), "grid": setup["NX"], "dt": setup["DT"], "n_steps": setup["N_STEPS"],
                      "data_meta": {q: meta[q] for q in meta if q in ("seed", "n", "nu", "rho")},
                      "data_subsampling": f"u[:, ::{k}, ::{k}]"})
            assert cfg["grid"] == setup["NX"] and abs(bl.dt_of(cfg) - setup["DT"]) < 1e-12, (cfg, setup)
            t0 = time.perf_counter()
            x = u[:, :, None, :].astype(np.float32)                 # (n, T + 1, 1, nx), as the training loader
            one = eqx.filter_jit(jax.vmap(jax.vmap(net)))
            step = np.concatenate([np.asarray(one(jnp.asarray(x[i:i + 20, :-1]))) for i in range(0, len(x), 20)])[:, :, 0]
            roll_fn = bl.rollout_fn(net, setup["N_STEPS"])
            roll = np.concatenate([np.asarray(roll_fn(jnp.asarray(x[i:i + 100, 0]))) for i in range(0, len(x), 100)])
            roll = roll[:, 1:, 0]
            step, roll = step.astype(np.float64), roll.astype(np.float64)
            with np.errstate(all="ignore"):
                m = efk.score(step, roll, u)
            save_pred(split, "a6fk", k, name, t, step, roll)
            m["eval_wall_s"] = time.perf_counter() - t0
            m["device_dtype"] = f"JAX {jax.__version__} CPU float32"
            m["network"] = cfg["network"]
            m["config"] = cfg["_path"]
            if k == 8:
                m["rollout_report_times"] = {"t0.25": 0.24, "t0.5": 0.48, "t1.0": 1.0}
            R[name] = m
            log(json.dumps({"split": split, "k": k, "pair": t, "model": name, "nrmse_step": m["nrmse_step"],
                            "nrmse_step_t0": m["nrmse_step_t0"], "nrmse_rollout": m["nrmse_rollout"],
                            "stable_horizon": m["stable_horizon"], "wall_s": round(m["eval_wall_s"], 2)}))
    efk.set_coarsening(1)
    return {"a6fk": res}


def a6gs_part(split: str) -> dict:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    bl = a6_setup("gray_scott")
    from src.eval import eval_gray_scott as egs
    egs._TEST_UNLOCKED[0] = _TEST_OK[0]
    res, per_snap = {}, {}
    for k in KS:
        setup = egs.set_coarsening(k, "grid-only")     # grid 64 / k and loader stride 2k (dt / box unused here)
        res[f"k{k}"] = {}
        for cfg, tr, net in a6_models(bl, "gray_scott", k):
            regime = cfg["regime"]
            R = res[f"k{k}"].setdefault(regime, {"missing": []})
            name = a6_model_name(cfg)
            if net is None:
                R["missing"].append({"approach": 6, "model": name, "config": cfg["_path"]})
                continue
            u, meta = egs.load_split(split, regime)
            rv = egs.reference_variance(u)
            R.update({"n_traj": int(u.shape[0]), "grid": setup["N"], "dt": 10.0, "substeps": 1,
                      "data_meta": {q: meta[q] for q in ("seed", "n", "split", "f", "k", "ic")},
                      "data_subsampling": f"u[..., ::{2 * k}, ::{2 * k}]", "reference_variance": rv["summary"]})
            assert bl.grid_of(cfg) == setup["N"], (cfg, setup)
            t0 = time.perf_counter()
            x = u.astype(np.float32)
            one = eqx.filter_jit(jax.vmap(net))
            flat = x[:, :-1].reshape(-1, *x.shape[2:])
            step = np.concatenate([np.asarray(one(jnp.asarray(flat[i:i + 50]))) for i in range(0, len(flat), 50)])
            step = step.reshape(x.shape[0], x.shape[1] - 1, *x.shape[2:]).astype(np.float64)
            roll_fn = bl.rollout_fn(net, egs.N_SNAP)
            roll = np.concatenate([np.asarray(roll_fn(jnp.asarray(x[i:i + 10, 0]))) for i in range(0, len(x), 10)])
            roll = roll[:, 1:].astype(np.float64)
            with np.errstate(all="ignore"):
                m = egs.score(step, roll, u, {}, rv["var"])
            save_pred(split, "a6gs", k, name, regime, step, roll)
            pt = m.pop("per_trajectory")
            for q in ("nrmse_per_snapshot", "vrmse_per_snapshot"):
                per_snap[f"k{k}__{regime}__{name}__{q}"] = np.array(pt.pop(q), dtype=np.float64)
            m["per_trajectory"] = pt
            m["eval_wall_s"] = time.perf_counter() - t0
            m["device_dtype"] = f"JAX {jax.__version__} CPU float32"
            m["network"] = cfg["network"]
            m["config"] = cfg["_path"]
            R[name] = m
            log(json.dumps({"split": split, "k": k, "regime": regime, "model": name, "vrmse_step": m["vrmse_step"],
                            "vrmse_rollout": m["vrmse_rollout"], "vrmse_horizon": m["vrmse_horizon"],
                            "long_finite": m["long_finite"], "wall_s": round(m["eval_wall_s"], 1)}))
    d = PRED / split / "a6gs"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "per_snapshot_metrics.npz", **per_snap)
    egs.set_coarsening(1)
    return {"a6gs": res}


RUNNERS = {"fk": fk_part, "gs": gs_part, "a6fk": a6fk_part, "a6gs": a6gs_part}


# ================================================================ validation checks against the training sessions
def compare_with_training(out: dict) -> dict:
    recs = runs()
    cmp = {}
    for pkey, res in out.items():
        case = "fisher_kpp_1d" if pkey in ("fk", "a6fk") else "gray_scott_2d"
        variant = pkey[3:] if pkey.startswith("gs_") else ("grid-only" if pkey == "a6gs" else None)
        cmp[pkey] = {}
        for kk, byk in res.items():
            k = int(kk[1:])
            for key, R in byk.items():
                fkkey = (R.get("data_meta", {}).get("nu"), R.get("data_meta", {}).get("rho")) if case == "fisher_kpp_1d" else key
                for name, m in R.items():
                    if not (isinstance(m, dict) and "nrmse_rollout" in m) or name == "1a" or name == "3_float64":
                        continue
                    if name == "3":
                        src = source_record(recs, 4, case, k, fkkey, variant)
                        tv = (src or {}).get("approach3_untrained_val_float32")
                    elif name in ("4", "5"):
                        tv = (source_record(recs, int(name), case, k, fkkey, variant) or {}).get("val")
                    else:
                        model = {"6_FNO": "FNO", "6_UNet": "U-Net" if case == "fisher_kpp_1d" else "UNet"}[name]
                        tv = (source_record(recs, 6, case, k, fkkey, None, model) or {}).get("val")
                    if not tv:
                        continue
                    if case == "fisher_kpp_1d":
                        pairs = ([("nrmse_step_t0", "nrmse_step"), ("nrmse_step", "nrmse_step_all_levels"),
                                  ("nrmse_rollout", "nrmse_rollout"), ("stable_horizon", "stable_horizon")]
                                 if name.startswith("6") else
                                 [("nrmse_step", "nrmse_step"), ("nrmse_rollout", "nrmse_rollout"),
                                  ("stable_horizon", "stable_horizon")])
                    else:
                        pairs = [(q, q) for q in ("vrmse_step", "nrmse_step", "vrmse_rollout", "nrmse_rollout",
                                                  "vrmse_horizon", "stable_horizon")]
                    c = {}
                    for ours, theirs in pairs:
                        if theirs in tv:
                            c[ours] = {"ours": m.get(ours), "training_session": tv[theirs]}
                    cmp[pkey][f"{kk}_{key}_{name}"] = c
    return cmp


def max_rel_diff(cmp: dict) -> dict:
    out = {}
    for pkey, d in cmp.items():
        worst = (0.0, None)
        for name, c in d.items():
            for q, v in c.items():
                a, b = unr5(v["ours"]), unr5(v["training_session"])
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b):
                    rel = abs(a - b) / max(abs(b), 1e-12)
                    if rel > worst[0]:
                        worst = (rel, f"{name}.{q}: ours {a:.5g} vs {b:.5g}")
                elif str(a) != str(b) and not (a is None or b is None):
                    worst = (max(worst[0], float("inf")), f"{name}.{q}: ours {a} vs {b}")
        out[pkey] = {"max_rel_diff": worst[0], "where": worst[1], "n_compared": len(d)}
    return out


# ================================================================ commands: inputs, val-dry, test
def cmd_inputs():
    """Timing inputs from the phase 1 / 2 timing seeds (no dataset states): Fisher-KPP initial_conditions(3000, 100)
    on the 1024-point grid, Gray-Scott timing_ics(10, regime, 256) (seed 30000 + regime index)."""
    from src.eval import eval_gray_scott as egs
    from src.reference.generate_fisher_kpp import initial_conditions
    arr = {"fk": np.asarray(initial_conditions(FK_TIMING_SEED, 100), dtype=np.float64)}
    for regime in egs.REGIMES:
        arr[f"gs_{regime}"] = egs.timing_ics(10, regime, 256)
    PRED.mkdir(parents=True, exist_ok=True)
    np.savez(INPUTS, **arr)
    log(json.dumps({q: list(v.shape) for q, v in arr.items()}))


def cmd_val_dry(part: str):
    t0 = time.perf_counter()
    out = RUNNERS[part]("val")
    for pkey, res in out.items():
        write_results("val", pkey, res)
    cmp = compare_with_training(out)
    summ = max_rel_diff(cmp)
    log(json.dumps(summ))
    recs_info = {}
    if (OUT / f"timing_{part}.json").exists():
        from src.eval.records import REQUIRED
        for pkey in out:
            recs = make_records(pkey, "val", out[pkey])
            recs_info[pkey] = {"n": len(recs), "missing_required_fields": sorted({f for r in recs
                                                                                for f in set(REQUIRED) - set(r[0])}),
                               "max_compact_bytes": max(len(json.dumps(r[0])) for r in recs),
                               "max_full_bytes": max(len(json.dumps(r[1])) for r in recs)}
    with locked():
        p = OUT / "val_dry.json"
        allv = json.loads(p.read_text()) if p.exists() else {}
        allv[part] = r5({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "wall_s": time.perf_counter() - t0,
                         "results": [str(results_path("val", q).relative_to(ROOT)) for q in out],
                         "comparison_with_training_session_summary": summ,
                         "comparison_with_training_session": cmp, "records_built_not_appended": recs_info})
        p.write_text(json.dumps(allv, indent=1))


def cmd_test(part: str):
    if not (OUT / f"timing_{part}.json").exists():
        raise SystemExit("run the time command for this part first")
    if not (OUT / "val_dry.json").exists() or part not in json.loads((OUT / "val_dry.json").read_text()):
        raise SystemExit("run the validation dry run for this part first")
    marker_claim(part)
    _TEST_OK[0] = True
    t0 = time.perf_counter()
    out = RUNNERS[part]("test")
    for pkey, res in out.items():
        write_results("test", pkey, res)
    models = {pkey: sorted({f"{kk}/{key}/{name}" for kk, byk in res.items() for key, R in byk.items()
                            for name, m in R.items() if isinstance(m, dict) and "nrmse_rollout" in m})
              for pkey, res in out.items()}
    missing = {pkey: [x for byk in res.values() for R in byk.values() for x in R.get("missing", [])]
               for pkey, res in out.items()}
    marker_update(part, status="done", date_done=time.strftime("%Y-%m-%dT%H:%M:%S"),
                  wall_s=round(time.perf_counter() - t0, 1), n_models=sum(len(v) for v in models.values()),
                  models=models, missing=missing,
                  results=[str(results_path("test", q).relative_to(ROOT)) for q in out],
                  predictions=f"data/eval_coarsening/test/ (gitignored)")


# ================================================================ timing / cost (own inputs, no dataset states)
def cmd_time(part: str):
    from src.eval.records import hardware
    t_start = time.perf_counter()
    inp = np.load(INPUTS)
    out = {"hardware": hardware(), "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "inputs": f"{INPUTS.relative_to(ROOT)} (Fisher-KPP initial_conditions({FK_TIMING_SEED}, 100), Gray-Scott "
                     f"timing_ics(10, regime, 256) with seed {GS_TIMING_SEED} + regime index; subsampled to the coarse "
                     "grid; no dataset states)", "k": {}}
    if part in ("fk", "gs"):
        import torch
        from src.build import coarsening_wsp as cw
        out["torch"] = torch.__version__
        out["torch_num_threads"] = torch.get_num_threads()
        devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    if part == "fk":
        from src.build.fisher_kpp_wsp import PAIRS
        from src.eval import eval_fisher_kpp as efk
        out["reps"] = f"best of {efk.REPS} after one warm-up; each rep = one time unit (200 / k steps)"
        for k in KS:
            efk.set_coarsening(k)
            out["k"][f"k{k}"] = {}
            u0 = np.ascontiguousarray(inp["fk"][:, ::4 * k])
            for nu, rho in PAIRS:
                net = cw.make_fisher_kpp_net(nu, rho, k).float()
                w = {f"{d}_float32_batch{b}": efk.time_torch(net, d, b, u0) for d in devs for b in efk.BATCHES}
                w1a = {f"cpu_numpy_float64_batch{b}": efk.time_numpy(nu, rho, b, u0) for b in efk.BATCHES}
                out["k"][f"k{k}"][efk.tag(nu, rho)] = {"net_arch": w, "1a": w1a}
                log(json.dumps({"k": k, "pair": efk.tag(nu, rho), "net": w, "1a": w1a}))
        efk.set_coarsening(1)
    elif part == "gs":
        from src.eval import eval_gray_scott as egs
        from src.train import hinge_mps_split as hms
        out["reps"] = (f"best of {egs.REPS} after one warm-up; networks: 10 sub-steps per rep (1 to 10 snapshots), "
                       "coarse NumPy: 100 sub-steps per rep")
        out["note"] = ("grid-and-time inputs leave any sensible range within a few sub-steps (the scheme is unstable); "
                       "the dense ops do not depend on the values")
        for variant in VARIANTS:
            for k in KS:
                setup = egs.set_coarsening(k, variant)
                egs.TIMING_SNAPS = max(1, round(10 / setup["SUB"]))
                key = f"{variant}_k{k}"
                out["k"][key] = {}
                for regime, (f, kill) in egs.REGIMES.items():
                    x0 = np.ascontiguousarray(inp[f"gs_{regime}"][..., ::4 * k, ::4 * k])
                    assert x0.shape[-1] == setup["N"], x0.shape
                    net = cw.make_gray_scott_net(f, kill, k, dtype=torch.float64, variant=variant).float()
                    w, mem = {}, {}
                    with np.errstate(all="ignore"):
                        for dev in devs:
                            net = net.to(dev)
                            for b in (1, 10):
                                r = egs.time_torch(net, dev, x0[:b])
                                w[f"{dev}_float32_batch{b}"] = r["s_per_time_unit"]
                                if "mps_driver_allocated_mb" in r:
                                    mem[f"mps_driver_allocated_mb_after_batch{b}"] = r["mps_driver_allocated_mb"]
                        fused = {f"mps_fused_split_float32_batch{b}":
                                 egs.time_torch(lambda z: hms.fused_step(net, z), "mps", x0[:b])["s_per_time_unit"]
                                 for b in (1, 10)} if "mps" in devs else {}
                        w1a = {f"cpu_numpy_float64_batch{b}": egs.time_numpy(f, kill, x0[:b]) for b in (1, 10)}
                    out["k"][key][regime] = {"net_arch": w, "net_arch_memory": mem, "net_arch_fused_kernels": fused,
                                             "1a": w1a, "timing_snaps": egs.TIMING_SNAPS}
                    log(json.dumps({"variant": variant, "k": k, "regime": regime, "net": w, "fused": fused, "1a": w1a}))
                    torch.mps.empty_cache()
        egs.set_coarsening(1)
    else:
        import jax
        case = "fisher_kpp" if part == "a6fk" else "gray_scott"
        bl = a6_setup(case)
        out["jax"] = jax.__version__
        out["threads"] = bl.thread_setting()
        out["reps"] = ("median of 5 after one warm-up (training session's inference_costs); Fisher-KPP: one time unit "
                       "(200 / k calls), Gray-Scott: 100 snapshots (1000 time units)")
        for k in KS:
            out["k"][f"k{k}"] = {}
            for cfg, tr, net in a6_models(bl, case, k):
                if net is None:
                    continue
                if case == "fisher_kpp":
                    u0 = np.ascontiguousarray(inp["fk"][:, ::4 * k])[:, None, None, :].astype(np.float32)
                    c = bl.inference_costs(net, u0, bl.dt_of(cfg))
                else:
                    x0 = np.ascontiguousarray(inp[f"gs_{cfg['regime']}"][..., ::4 * k, ::4 * k]).astype(np.float32)
                    c = bl.inference_costs(net, x0)
                total, nz = bl.count_params(net)
                c.update({"params_total": total, "params_nonzero": nz, "network": cfg["network"]})
                out["k"][f"k{k}"][cfg["name"]] = c
                log(json.dumps({"k": k, "name": cfg["name"], **{q: c[q] for q in c if "wallclock" in q or "flops" in q}}))
    out["wall_s"] = time.perf_counter() - t_start
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"timing_{part}.json").write_text(json.dumps(r5(out), indent=1))


# ================================================================ records
FK_ACC = ("nrmse_step", "nrmse_step_t0", "nrmse_step_max_level", "nrmse_rollout", "nrmse_rollout_t0.25",
          "nrmse_rollout_t0.5", "nrmse_rollout_t1.0", "stable_horizon", "rollout_finite", "rollout_range",
          "max_excursion_outside_01", "rollout_report_times")
GS_ACC = ("nrmse_step", "vrmse_step", "nrmse_step_t0", "vrmse_step_t0", "vrmse_step_median", "vrmse_step_channels",
          "nrmse_rollout", "vrmse_rollout", "vrmse_rollout_1_5", "vrmse_rollout_6_12", "vrmse_rollout_13_30",
          "nrmse_rollout_1_5", "nrmse_rollout_6_12", "nrmse_rollout_13_30", "stable_horizon", "vrmse_horizon",
          "stable_horizon_100", "vrmse_horizon_100", "nrmse_rollout_31_100", "vrmse_rollout_31_100",
          "nrmse_t1000", "vrmse_t1000", "nrmse_t1000_median", "vrmse_t1000_median", "long_finite",
          "rollout_range_A", "rollout_range_B", "one_step_range", "box_rollout_30", "box_rollout_100", "near_uniform",
          "vrmse")
GS_COMPACT = ("nrmse_step", "vrmse_step", "nrmse_step_t0", "vrmse_step_t0", "nrmse_rollout", "vrmse_rollout",
              "vrmse_rollout_1_5", "vrmse_rollout_6_12", "vrmse_rollout_13_30", "stable_horizon", "vrmse_horizon",
              "nrmse_t1000", "vrmse_t1000", "long_finite", "vrmse")
TC_KEEP = ("steps_total", "steps", "batch_size", "optim_config", "lr_chosen", "flops_total", "flops_total_xla",
           "flops_checkpoint_evals", "wallclock_s_train", "wallclock_s_incl_evals", "wallclock_s", "device",
           "n_train_trajectories", "epochs", "budget_rule", "loss")
FK_METRIC_DEF = ("Fisher-KPP phase 1 metrics at coarsening k (docs/PLAN.md, phase 3): grid 256 / k, dt = 0.005 k, "
                 "reference = stored Exponax ETDRK4 data subsampled u[:, ::k, ::k]; nrmse_step: teacher-forced "
                 "one-step nRMSE from the true state at all 200 / k levels (nrmse_step_t0: first step only; phase 1 "
                 "approach-6 records call that nrmse_step); nrmse_rollout: 200 / k-step rollout from t = 0 to t = 1, "
                 "mean over 100 trajectories and all steps; t0.25 / t0.5 / t1.0: nearest coarse step (k = 8: 0.24, "
                 "0.48); stable_horizon: steps until the mean rollout nRMSE exceeds 0.1 (max 200 / k)")
GS_METRIC_DEF = ("Gray-Scott phase 2 protocol at coarsening k (docs/PLAN.md): grid 64 / k, reference = stored Exponax "
                 "ETDRK4 data (256 x 256, dt 1) subsampled u[..., ::2k, ::2k]; one step = one snapshot = 10 time units "
                 "(sub-steps per snapshot recorded); one-step from levels 0..99 (*_t0: level 0); rollout from t = 0 over "
                 "30 snapshots, windows 1-5 / 6-12 / 13-30; stable_horizon: snapshots until mean nRMSE > 0.1; "
                 "vrmse_horizon: until mean VRMSE > 1; *_t1000 / *_100: 100-snapshot rollout; box: the variant's hinge "
                 "box at every sub-step (approaches 1a / 3 / 4 / 5); vrmse = vrmse_step")


def compact_tc(tc, src_rec):
    if not isinstance(tc, dict):
        return tc
    out = {q: tc[q] for q in TC_KEEP if q in tc}
    out["full"] = (f"training record of {src_rec.get('date')} in results/runs.jsonl "
                   f"(detail: {src_rec.get('detail') or (src_rec.get('provenance') or {}).get('detail')})")
    return out


def wall_per_traj(w: dict, nb: int) -> dict:
    out = dict(w)
    for q, v in w.items():
        if q.endswith(f"batch{nb}") and isinstance(v, (int, float)):
            out[q + "_per_trajectory"] = v / nb
    return out


SLIM_DROP = ("metric_definition", "wallclock_hardware", "flops_method", "peak_memory_method", "wallclock_note",
             "params_note", "label")


def slim_compact(c: dict) -> dict:
    """The line for results/runs.jsonl: required fields and headline metrics; definitions, methods and the long
    cost metadata stay in the detail record (pointer in "detail")."""
    c = {q: v for q, v in c.items() if q not in SLIM_DROP}
    ev = c.get("evaluation") or {}
    c["evaluation"] = {q: ev.get(q) for q in ("split", "test_evaluations", "code")}
    for q in ("setup_session_tokens",):
        if isinstance(c.get(q), dict):
            c[q] = {x: c[q].get(x) for x in ("session", "tokens_total", "api_list_usd_equivalent")}
    bc = c.get("build_cost")
    if isinstance(bc, dict):
        tok = bc.get("tokens")
        c["build_cost"] = {"tokens": {x: tok.get(x) for x in ("session", "tokens_total", "api_list_usd_equivalent")}
                           if isinstance(tok, dict) else tok,
                           "session_wallclock_s": bc.get("session_wallclock_s"), "iterations": bc.get("iterations")}
    tc = c.get("training_cost")
    if isinstance(tc, dict):
        c["training_cost"] = {q: tc[q] for q in ("steps_total", "steps", "batch_size", "flops_total", "flops_total_xla",
                                                 "wallclock_s_train", "wallclock_s", "n_train_trajectories") if q in tc}
    prov = c.get("provenance") or {}
    c["provenance"] = {q: prov[q] for q in ("seed", "config", "weights") if q in prov}
    ls = c.get("llm_settings") or {}
    c["llm_settings"] = {**{q: ls[q] for q in ("model_id", "effort_or_thinking", "max_tokens", "claude_code_version",
                                               "plan", "tools", "date") if q in ls},
                         "role": "phase 3 evaluation session, no LLM call at inference (full: detail record)"}
    return c


def finish(compact: dict, full: dict) -> tuple:
    compact = slim_compact(compact)
    found_c, found_f = [], []
    compact = sanitize(compact, "", found_c)
    full = sanitize(full, "", found_f)
    if found_c:
        compact["nonfinite_note"] = ("diverged or non-finite: stored as null; fields: "
                                     + ", ".join(sorted({d['field'].split('[')[0] for d in found_c}))[:400])
    if found_f:
        full["nonfinite_fields"] = sorted({d["field"].split("[")[0] for d in found_f})
    return compact, full


def make_records(pkey: str, split: str, res: dict) -> list:
    part = "gs" if pkey.startswith("gs_") else pkey
    timing = unr5(json.loads((OUT / f"timing_{part}.json").read_text()))
    recs_all = runs()
    seeds = {"val": "validation (seed 1 / 1000 r + 1)", "test": "test (seed 2 / 1000 r + 2)"}
    evaluation = {"split": split, "seeds": seeds[split], "test_evaluations": 1 if split == "test" else 0,
                  "code": "src/eval/eval_coarsening.py", "marker": str(MARKER.relative_to(ROOT)),
                  "results": str(results_path(split, pkey).relative_to(ROOT)),
                  "predictions": f"data/eval_coarsening/{split}/{pkey}/ (gitignored)",
                  "summary": "results/coarsening_summary.md"}
    wall_hw = f"{timing['hardware']}; {timing.get('reps')}; seconds per time unit for the whole batch, " \
              "*_per_trajectory = batch time / batch size; idle machine apart from this session"
    out = []
    if pkey in ("fk", "a6fk"):
        out = fk_records(pkey, split, res, timing, recs_all, evaluation, wall_hw)
    else:
        out = gs_records(pkey, split, res, timing, recs_all, evaluation, wall_hw)
    return out


def fk_records(pkey, split, res, timing, recs_all, evaluation, wall_hw) -> list:
    from src.build import coarsening_wsp as cw
    out = []
    for kk, byk in res.items():
        k = int(kk[1:])
        s = cw.fk_setup(k)
        nx, dt, nst = s["grid"], s["dt"], s["n_steps"]
        spu = round(1 / dt)
        common = {"test_case": "fisher_kpp_1d", "phase": 3, "grid": nx, "dx": s["dx"], "dt": dt, "coarsening": k,
                  "n_steps_to_t1": nst, "stable_horizon_threshold": 0.1, "metric_definition": FK_METRIC_DEF,
                  "evaluation": evaluation, "wallclock_hardware": wall_hw}
        for t, R in byk.items():
            nu, rho = R["data_meta"]["nu"], R["data_meta"]["rho"]
            prm = {"nu": nu, "rho": rho}
            for name, m in R.items():
                if not (isinstance(m, dict) and "nrmse_rollout" in m) or name == "3_float64":
                    continue
                acc = {q: m[q] for q in FK_ACC if q in m}
                if name == "1a":
                    T = timing["k"][kk][t]
                    base = {"approach": 1, "variant": "1a-coarse-numpy",
                            "label": "coarse explicit Euler FD scheme (src.reference.coarse_scheme.fisher_kpp_step), "
                                     "NumPy float64, exact reaction term", **common, "params": prm, **acc,
                            "float_precision": "float64 (NumPy, CPU)", "params_total": 4, "params_nonzero": 4,
                            "params_note": "stored numbers: nu, rho, dx, dt",
                            "flops_per_time_unit": 11 * nx * spu,
                            "flops_method": "analytic, 11 FLOPs per point per step (as in phase 1) x grid x steps per "
                                            "time unit",
                            "peak_memory_mb": 6 * nx * 8 / 2**20,
                            "peak_memory_method": "analytic, batch 1, float64 (state, 2 rolled copies, Laplacian, "
                                                  "reaction, output)",
                            "wallclock_s_per_time_unit": wall_per_traj(T["1a"], 100),
                            "build_cost": None, "training_cost": None, "setup_session_tokens": None,
                            "provenance": {"seed": {"eval_split": split}, "config": "src/reference/coarse_scheme.py"}}
                    full = dict(base)
                elif name in ("3", "4", "5"):
                    import torch
                    from src.build import fisher_kpp_wsp as fkw
                    from src.train import posttrain_coarsening as ptc
                    ap = int(name)
                    src = source_record(recs_all, ap, "fisher_kpp_1d", k, (nu, rho), None) or {}
                    if ap == 3:
                        net = cw.make_fisher_kpp_net(nu, rho, k).float()
                        wpath = f"closed form, src.build.coarsening_wsp.make_fisher_kpp_net(nu, rho, {k})"
                    else:
                        net = ptc.fk_load(ap, nu, rho, k)
                        wpath = str((ptc.model_dir(ap, "fk", k) / f"{t}.pt").relative_to(ROOT)) + " (gitignored)"
                    total, nz = fkw.count_params(net)
                    fl = fkw.flops_per_point(net)
                    T = timing["k"][kk][t]
                    bc = src.get("build_cost")
                    if ap == 3:
                        bc = {**(bc or {}), "tokens": session_tokens("build_fk_gt")}
                    base = {"approach": ap, **({"variant": VAR45["fk"]} if ap != 3 else {}),
                            "label": src.get("label") or ("approach 3: weight-space programmed looped conv net, "
                                                          f"phase 3 build at k = {k}" if ap == 3 else
                                                          f"approach {ap}, phase 3 training at k = {k}"),
                            **common, "params": prm, **acc, "float_precision": "float32 (CPU)",
                            "params_total": total, "params_nonzero": nz,
                            "flops_per_time_unit": fl["dense"] * nx * spu,
                            "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * nx * spu,
                            "flops_method": "analytic per point per step (src.build.fisher_kpp_wsp.flops_per_point, "
                                            "MAC = 2, bias/ReLU/residual = 1) x grid x steps per time unit; dense as "
                                            "executed",
                            "peak_memory_mb": {"inference_analytic_batch1_float32": cw.fk_memory_mb(net, nx, 1),
                                               "inference_analytic_batch100_float32": cw.fk_memory_mb(net, nx, 100)},
                            "peak_memory_method": "analytic (src.build.coarsening_wsp.fk_memory_mb)",
                            "wallclock_s_per_time_unit": wall_per_traj(T["net_arch"], 100),
                            "wallclock_note": "timed on the approach-3 net of this (k, pair); 4 and 5 share the "
                                              "architecture and dense ops",
                            "build_cost": bc if ap == 3 else None,
                            "training_cost": compact_tc(src.get("training_cost"), src) if ap != 3 else None,
                            "setup_session_tokens": session_tokens("train45") if ap != 3 else None,
                            "provenance": {"seed": (src.get("provenance") or {}).get("seed"),
                                           "config": (src.get("provenance") or {}).get("config"), "weights": wpath,
                                           "source_record_date": src.get("date"),
                                           "source_record_commit": (src.get("provenance") or {}).get("commit")}}
                    full = dict(base)
                    if ap == 3:
                        f64 = R.get("3_float64") or {}
                        base["float64_check"] = {q: f64.get(q) for q in ("nrmse_step", "nrmse_rollout")}
                        full["float64_check"] = {q: f64.get(q) for q in FK_ACC if q in f64}
                        full["architecture"] = src.get("architecture")
                else:
                    model = "FNO" if name == "6_FNO" else "U-Net"
                    src = source_record(recs_all, 6, "fisher_kpp_1d", k, (nu, rho), None, model) or {}
                    T = timing["k"][kk][f"{'fno' if model == 'FNO' else 'unet'}_{t}_k{k}"]
                    base = {"approach": 6, "model": model, "label": src.get("label"), **common, "params": prm, **acc,
                            "network": m.get("network"), "float_precision": "float32 (JAX CPU)",
                            "params_total": T["params_total"], "params_nonzero": T["params_nonzero"],
                            "flops_per_time_unit": T["flops_per_time_unit"],
                            "flops_method": "XLA compiled cost_analysis() of one call at batch 1 x calls per time unit "
                                            "(as the training session; FFTs counted by XLA, transcendentals not)",
                            "peak_memory_mb": {"inference_xla_buffers_batch1_rollout":
                                               T["peak_memory_mb_inference_xla_batch1_rollout"]},
                            "peak_memory_method": "XLA memory_analysis of the compiled one-time-unit rollout, batch 1",
                            "wallclock_s_per_time_unit": {"cpu_jax_float32_batch1": T["wallclock_s_per_time_unit_batch1"],
                                                          "cpu_jax_float32_batch100": T["wallclock_s_per_time_unit_batch100"],
                                                          "cpu_jax_float32_batch100_per_trajectory":
                                                              T["wallclock_s_per_trajectory_time_unit_batch100"],
                                                          "mps": None},
                            "wallclock_note": "JAX CPU (no Metal backend installed); mps: not applicable",
                            "build_cost": None, "training_cost": compact_tc(src.get("training_cost"), src),
                            "setup_session_tokens": session_tokens("train6"),
                            "provenance": {"seed": (src.get("provenance") or {}).get("seed"),
                                           "config": m.get("config"),
                                           "weights": (src.get("provenance") or {}).get("weights"),
                                           "source_record_date": src.get("date"),
                                           "source_record_commit": (src.get("provenance") or {}).get("commit")}}
                    full = dict(base)
                base["llm_settings"] = LLM_SETTINGS
                full["llm_settings"] = {**LLM_SETTINGS, "model_origin": src.get("llm_settings") if name != "1a" else None}
                full["eval_wall_s"] = m.get("eval_wall_s")
                full["rollout_nrmse_per_step_mean"] = m.get("rollout_nrmse_per_step_mean")
                out.append(finish(base, full))
    return out


def gs_records(pkey, split, res, timing, recs_all, evaluation, wall_hw) -> list:
    from src.build import coarsening_wsp as cw
    from src.build import gray_scott_wsp as gsw
    out = []
    a6 = pkey == "a6gs"
    variant = None if a6 else pkey[3:]
    for kk, byk in res.items():
        k = int(kk[1:])
        if a6:
            n, dt, sub = 64 // k, 10.0, 1
        else:
            s = cw.gs_setup(k, variant)
            n, dt, sub = s["grid"], s["dt"], s["substeps"]
        common = {"test_case": "gray_scott_2d", "phase": 3, "grid": n, "dx": 2.0 / n, "dt": dt, "coarsening": k,
                  "substeps_per_snapshot": sub,
                  "scheme_variant": variant or "n.a. (one network call per snapshot; only the grid is coarsened, "
                                               "compare with both variants)",
                  "stable_horizon_threshold": 0.1, "vrmse_horizon_threshold": 1.0, "metric_definition": GS_METRIC_DEF,
                  "evaluation": evaluation, "wallclock_hardware": wall_hw}
        for regime, R in byk.items():
            f, kill = R["data_meta"]["f"], R["data_meta"]["k"]
            prm = {"regime": regime, "f": f, "k": kill, "d_A": 2e-5, "d_B": 1e-5}
            for name, m in R.items():
                if not (isinstance(m, dict) and "nrmse_rollout" in m) or name == "3_float64":
                    continue
                full_acc = {q: m[q] for q in GS_ACC if q in m}
                acc = {q: m[q] for q in GS_COMPACT if q in m}
                box = m.get("box_rollout_100")
                if isinstance(box, dict):
                    acc["box_rollout_100"] = {q: box[q] for q in ("inside_box", "max_excursion_outside_box",
                                                                  "A_range", "B_range", "first_substep_outside")}
                nu_ = m.get("near_uniform") or {}
                acc["near_uniform"] = {q: nu_.get(q) for q in ("var_floor", "n_traj_excluded_t1000",
                                                               "vrmse_t1000_excl", "vrmse_rollout_excl")}
                if name == "1a":
                    T = timing["k"][f"{variant}_k{k}"][regime]
                    head = {"approach": 1, "variant": "1a-coarse-numpy",
                            "label": f"coarse explicit Euler FD scheme (src.reference.coarse_scheme.gray_scott_step), "
                                     f"5-point Laplacian, dt {dt:g}, {sub} sub-steps per snapshot, NumPy float64, "
                                     "exact reaction term", **common, "params": prm,
                            "float_precision": "float64 (NumPy, CPU)", "params_total": 6, "params_nonzero": 6,
                            "params_note": "stored numbers: d_A, d_B, f, k, dx, dt",
                            "flops_per_time_unit": 27 * n * n / dt,
                            "flops_method": "analytic, 27 FLOPs per point per sub-step (as in phase 2) x grid / dt",
                            "peak_memory_mb": 16 * n * n * 8 / 2**20,
                            "peak_memory_method": "analytic, batch 1, float64 (16 arrays of n x n)",
                            "wallclock_s_per_time_unit": wall_per_traj(T["1a"], 10),
                            "build_cost": None, "training_cost": None, "setup_session_tokens": None,
                            "provenance": {"seed": {"eval_split": split}, "config": "src/reference/coarse_scheme.py"}}
                    src = {}
                elif name in ("3", "4", "5"):
                    import torch
                    from src.train import posttrain_coarsening as ptc
                    ap = int(name)
                    src = source_record(recs_all, ap, "gray_scott_2d", k, regime, variant) or {}
                    if ap == 3:
                        net = cw.make_gray_scott_net(f, kill, k, dtype=torch.float64, variant=variant).float()
                        wpath = f"closed form, make_gray_scott_net(f, kill, {k}, variant='{variant}')"
                    else:
                        net = ptc.gs_load(ptc.gs_setup(CASE_PT[variant], k), ap, CASE_PT[variant], k, regime)
                        wpath = (str((ptc.model_dir(ap, CASE_PT[variant], k) / f"{regime}.pt").relative_to(ROOT))
                                 + " (gitignored)")
                    total, nz = gsw.count_params(net)
                    fl = gsw.flops_per_point(net)
                    T = timing["k"][f"{variant}_k{k}"][regime]
                    bc = src.get("build_cost")
                    if ap == 3:
                        bc = {**(bc or {}), "tokens": session_tokens("build_go" if variant == "grid-only"
                                                                     else "build_fk_gt")}
                    w = wall_per_traj(T["net_arch"], 10)
                    head = {"approach": ap,
                            **({"variant": VAR45[variant]} if ap != 3 else
                               ({"variant": "grid-only"} if variant == "grid-only" else {})),
                            "label": src.get("label") or (f"approach 3: weight-space programmed looped conv net, phase 3 "
                                                          f"build at k = {k} ({variant})" if ap == 3 else
                                                          f"approach {ap}, phase 3 training at k = {k} ({variant})"),
                            **common, "params": prm, "float_precision": m.get("device_dtype"),
                            "params_total": total, "params_nonzero": nz,
                            "flops_per_time_unit": fl["dense"] * n * n / dt,
                            "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * n * n / dt,
                            "flops_method": "analytic per grid point per sub-step (src.build.gray_scott_wsp."
                                            "flops_per_point, MAC = 2, bias/ReLU/add = 1) x grid / dt; dense as executed",
                            "peak_memory_mb": {"inference_analytic_batch1_float32": cw.gs_memory_mb(net, n, 1),
                                               "inference_analytic_batch10_float32": cw.gs_memory_mb(net, n, 10),
                                               "inference_mps_driver_allocated": T["net_arch_memory"]},
                            "peak_memory_method": "analytic (src.build.coarsening_wsp.gs_memory_mb): parameters + all "
                                                  "activations of one sub-step; MPS driver memory after the timing runs",
                            "wallclock_s_per_time_unit": w,
                            "wallclock_s_per_time_unit_fused_kernels": wall_per_traj(T["net_arch_fused_kernels"], 10),
                            "wallclock_note": "plain GrayScottNet module, timed on the approach-3 net of this (k, "
                                              "variant, regime); 4 and 5 share the architecture and dense ops; "
                                              "*_fused_kernels: the same function with src/train/hinge_mps_split.py",
                            "build_cost": bc if ap == 3 else None,
                            "training_cost": compact_tc(src.get("training_cost"), src) if ap != 3 else None,
                            "setup_session_tokens": session_tokens("train45") if ap != 3 else None,
                            "provenance": {"seed": (src.get("provenance") or {}).get("seed"),
                                           "config": (src.get("provenance") or {}).get("config"), "weights": wpath,
                                           "source_record_date": src.get("date"),
                                           "source_record_commit": (src.get("provenance") or {}).get("commit")}}
                else:
                    model = "FNO" if name == "6_FNO" else "UNet"
                    src = source_record(recs_all, 6, "gray_scott_2d", k, regime, None, model) or {}
                    T = timing["k"][kk][f"{model.lower()}_{regime}_k{k}"]
                    head = {"approach": 6, "model": "FNO" if model == "FNO" else "U-Net", "label": src.get("label"),
                            **common, "params": prm, "network": m.get("network"),
                            "float_precision": "float32 (JAX CPU)",
                            "params_total": T["params_total"], "params_nonzero": T["params_nonzero"],
                            "flops_per_time_unit": T["flops_per_time_unit"],
                            "flops_method": "XLA compiled cost_analysis() of one call (one snapshot) at batch 1 / 10 "
                                            "time units (as the training session)",
                            "peak_memory_mb": {"inference_xla_buffers_batch1_rollout100":
                                               T["peak_memory_mb_inference_xla_batch1_rollout"]},
                            "peak_memory_method": "XLA memory_analysis of the compiled 100-snapshot rollout, batch 1",
                            "wallclock_s_per_time_unit": {"cpu_jax_float32_batch1": T["wallclock_s_per_time_unit_batch1"],
                                                          "cpu_jax_float32_batch10": T["wallclock_s_per_time_unit_batch10"],
                                                          "cpu_jax_float32_batch10_per_trajectory":
                                                              T["wallclock_s_per_trajectory_time_unit_batch10"],
                                                          "mps": None},
                            "wallclock_note": "JAX CPU (no Metal backend installed); mps: not applicable",
                            "build_cost": None, "training_cost": compact_tc(src.get("training_cost"), src),
                            "setup_session_tokens": session_tokens("train6"),
                            "provenance": {"seed": (src.get("provenance") or {}).get("seed"),
                                           "config": m.get("config"),
                                           "weights": (src.get("provenance") or {}).get("weights"),
                                           "source_record_date": src.get("date"),
                                           "source_record_commit": (src.get("provenance") or {}).get("commit")}}
                base = {**head, **acc, "llm_settings": LLM_SETTINGS}
                full = {**head, **full_acc,
                        "per_trajectory": f"{evaluation['results']} and data/eval_coarsening/{split}/{pkey}/per_snapshot_metrics.npz",
                        "nrmse_rollout_per_snapshot_mean": (m.get("rollout_per_snapshot_mean") or {}).get("nrmse"),
                        "vrmse_rollout_per_snapshot_mean": (m.get("rollout_per_snapshot_mean") or {}).get("vrmse"),
                        "eval_wall_s": m.get("eval_wall_s"),
                        "llm_settings": {**LLM_SETTINGS, "model_origin": src.get("llm_settings")}}
                if name == "3" and "3_float64" in R:
                    f64 = R["3_float64"]
                    base["float64_check"] = {q: f64.get(q) for q in ("nrmse_step", "vrmse_step", "nrmse_rollout",
                                                                      "vrmse_rollout", "vrmse_t1000")}
                    full["float64_check"] = {"device_dtype": f64.get("device_dtype"),
                                             **{q: f64.get(q) for q in GS_ACC if q in f64}}
                out.append(finish(base, full))
    return out


def cmd_record(part: str, detail_only: bool = False):
    """detail_only: rewrite the detail files from the saved test results (same order, so the line pointers of the
    records already in results/runs.jsonl stay valid); nothing is appended and no test data is read."""
    from src.eval.records import append, git_state
    m = marker_read()["parts"].get(part) or {}
    if m.get("status") != "done":
        raise SystemExit(f"part {part}: test evaluation not done ({m})")
    if m.get("records_appended") and not detail_only:
        raise SystemExit(f"part {part}: records already appended ({m['records_appended']})")
    n = 0
    git = git_state()
    for pkey in part_keys(part):
        recs = make_records(pkey, "test", read_results("test", pkey))
        detail = DETAIL_DIR / f"phase3_eval_{pkey}.jsonl"
        DETAIL_DIR.mkdir(parents=True, exist_ok=True)
        with detail.open("w") as fh:
            for i, (c, f) in enumerate(recs, 1):
                f["date"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                f["provenance"] = {**git, **(f.get("provenance") or {})}
                fh.write(json.dumps(f) + "\n")
        if detail_only:
            log(f"{detail.relative_to(ROOT)} rewritten ({len(recs)} lines)")
            continue
        for i, (c, f) in enumerate(recs, 1):
            c["detail"] = f"{detail.relative_to(ROOT)} line {i}"
            append(c)
            n += 1
    if detail_only:
        return
    marker_update(part, records_appended=n, records_date=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log(f"part {part}: {n} records appended")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inputs", "val-dry", "time", "test", "record", "summary"])
    ap.add_argument("--part", choices=PARTS)
    ap.add_argument("--detail-only", action="store_true", help="record: rewrite the detail files only")
    a = ap.parse_args()
    if a.cmd == "inputs":
        cmd_inputs()
    elif a.cmd == "summary":
        from src.eval.coarsening_summary import cmd_summary
        cmd_summary()
    else:
        assert a.part, "--part is required"
        if a.cmd == "record":
            cmd_record(a.part, a.detail_only)
        else:
            {"val-dry": cmd_val_dry, "time": cmd_time, "test": cmd_test}[a.cmd](a.part)


if __name__ == "__main__":
    main()
