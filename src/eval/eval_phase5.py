"""Phase 5 one-time test evaluation (briefs/phase5_eval.md): every phase 5 model on the test split, once.

Models are taken from the phase 5 records in results/runs.jsonl whose test fields are null (A: k-sweep, D2: pp-setup1,
B/C/D3: run_id), plus context rows (coarse scheme with exact reaction, persistence). Metrics as phase 1
(src.eval.eval_fisher_kpp.score: teacher-forced step at all 200 levels, 200-step rollout from t = 0, horizon t = 1).

  scripts/run_limited.sh uv run python -m src.eval.eval_phase5 val-dry   # same pipeline on the val split (no records)
  scripts/run_limited.sh uv run python -m src.eval.eval_phase5 test      # ONE-TIME: test split, fills the records
  uv run python -m src.eval.eval_phase5 report                           # summary tables + figures from saved results
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.eval import eval_fisher_kpp as efk
from src.eval.records import git_state

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs.jsonl"
OUT = ROOT / "results" / "phase5"
MARKER = OUT / "TEST_EVALUATED.json"
SUMMARY = ROOT / "results" / "phase5_summary.md"
FIGDIR = ROOT / "docs" / "findings" / "figures"
S0_PAIR = (0.001, 1.0)
LLM_SETTINGS = {"session": "phase 5 evaluation session (briefs/phase5_eval.md), Claude Code agent; the LLM wrote and ran "
                           "the evaluation code only, no LLM call at inference time",
                "model_id": "claude-opus-5-5", "effort_or_thinking": "Claude Code default (not set)",
                "max_tokens": "Claude Code default (not exposed)", "plan": "subscription (ANTHROPIC_API_KEY not set)",
                "tools": "enabled (shell, file read/write)", "date": "2026-12-07"}


# ---------------------------------------------------------------- data (each file loaded once)
_CACHE: dict = {}


def data_key(rec: dict) -> tuple:
    tc = rec["test_case"]
    if tc == "fisher_kpp_1d":
        return ("FK", float(rec["params"]["nu"]), float(rec["params"]["rho"]))
    s = tc.rsplit("_", 1)[1]
    return ("FK", *S0_PAIR) if s == "S0" else ("PP", s)


def load(key: tuple, split: str) -> tuple[np.ndarray, dict]:
    if (key, split) not in _CACHE:
        if key[0] == "FK":
            path = ROOT / "data" / "fisher_kpp" / split / f"{efk.tag(key[1], key[2])}.npz"
        else:
            path = ROOT / "data" / "partial_physics" / split / f"{key[1]}.npz"
        with np.load(path) as z:
            u = z["u"].astype(np.float64)
            meta = json.loads(str(z["meta"]))
        assert u.shape[1:] == (efk.N_STEPS + 1, efk.NX), u.shape
        _CACHE[(key, split)] = (u, {k: meta[k] for k in ("seed", "n", "nu", "rho", "system", "split") if k in meta},
                                str(path.relative_to(ROOT)))
    return _CACHE[(key, split)]


# ---------------------------------------------------------------- models
def torch_net(rec: dict):
    v = rec["variant"]
    if v == "k-sweep":
        from src.build.fisher_kpp_wsp import make_net
        p = rec["params"]
        return make_net(float(p["nu"]), float(p["rho"]), n_intervals=rec["approximation"]["n_intervals"],
                        dtype=torch.float64).float(), "closed form, make_net(nu, rho, n_intervals=K)"
    if v == "pp-setup1":
        from src.build.reaction_wsp import make_net
        return make_net(rec["test_case"].rsplit("_", 1)[1], 1).float(), "closed form, reaction_wsp.make_net(system, 1)"
    rid = rec["run_id"]
    w = ROOT / "data" / "models" / ("phase5" if rid.startswith("a") else "phase5_pp") / rid / "weights.pt"
    if rid.startswith("a"):
        from src.build.fisher_kpp_wsp import build_model, choose_intervals
        net = build_model(choose_intervals(float(rec["params"]["rho"]), efk.DT)).float()
    else:
        from src.train.phase5_pp_train import build
        net = build(rid.split("_")[0], int(rid.split("_")[1][1:]))
    net.load_state_dict(torch.load(w, weights_only=True))
    return net.eval(), str(w.relative_to(ROOT))


def jax_net(rec: dict):
    import equinox as eqx
    import jax
    from src.train import baselines_fisher_kpp as bl
    rid = rec["run_id"]
    d = ROOT / "data" / "models" / ("phase5" if rid.startswith("a") else "phase5_pp") / rid
    s = json.loads((d / "summary.json").read_text())
    c6 = bl.load_cfg(ROOT / s["base_config"])
    net = bl.make_net(c6, jax.random.PRNGKey(s["seed_init"]))
    net = eqx.tree_deserialise_leaves(d / "weights.eqx", net)
    return net, str((d / "weights.eqx").relative_to(ROOT))


def predict_jax(net, u: np.ndarray) -> tuple:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from src.train import baselines_fisher_kpp as bl
    x = u.astype(np.float32)[:, :, None, :]
    roll = bl.rollout_fn(net, efk.N_STEPS)
    r = np.concatenate([np.asarray(roll(jnp.asarray(x[i:i + 50, 0]))) for i in range(0, len(x), 50)])[:, 1:, 0]
    one = eqx.filter_jit(jax.vmap(jax.vmap(net)))
    s = np.concatenate([np.asarray(one(jnp.asarray(x[i:i + 25, :-1]))) for i in range(0, len(x), 25)])[:, :, 0]
    return s.astype(np.float64), r.astype(np.float64)


def predict_coarse(rec_key: tuple, u: np.ndarray) -> tuple:
    if rec_key[0] == "FK":
        return efk.predict_coarse(u, rec_key[1], rec_key[2])
    from src.reference.coarse_scheme import reaction_step
    from src.reference.reactions import SYSTEMS
    sysm = SYSTEMS[rec_key[1]]
    f = lambda v: reaction_step(v, sysm.params["nu"], sysm.R_full, efk.DX, efk.DT)
    step, v, roll = f(u[:, :-1]), u[:, 0], []
    for _ in range(efk.N_STEPS):
        v = f(v)
        roll.append(v)
    return step, np.stack(roll, 1)


def predict_persistence(u: np.ndarray) -> tuple:
    return u[:, :-1].copy(), np.repeat(u[:, :1], efk.N_STEPS, axis=1)


def targets() -> list[dict]:
    """Phase 5 records with null test fields, in file order."""
    out = []
    for i, line in enumerate(RUNS.read_text().splitlines()):
        r = json.loads(line)
        if r.get("phase") == 5 and r.get("nrmse_rollout") is None:
            out.append({"line": i, "rec": r})
    return out


def model_id(r: dict) -> str:
    if r.get("run_id"):
        return r["run_id"]
    if r["variant"] == "k-sweep":
        p = r["params"]
        return f"a3_k-sweep_{efk.tag(p['nu'], p['rho'])}_K{r['approximation']['n_intervals']}"
    return f"{r['variant']}_{r['test_case']}"


def evaluate(split: str) -> dict:
    res = {"split": split, "models": {}, "context": {}, "data": {}}
    tg = targets()
    for t in tg:
        r = t["rec"]
        key = data_key(r)
        u, meta, path = load(key, split)
        res["data"][str(key)] = {"file": path, "n_traj": int(u.shape[0]), "meta": meta}
        mid = model_id(r)
        t0 = time.perf_counter()
        if r["approach"] == 1:
            step, roll = predict_coarse(key, u)
            w = "NumPy coarse scheme, exact reaction"
        elif r["approach"] == 6:
            net, w = jax_net(r)
            step, roll = predict_jax(net, u)
        else:
            net, w = torch_net(r)
            step, roll = efk.predict_net(net, u, torch.float32)
        sc = efk.score(step, roll, u)
        sc.update(data=str(key), weights=w, eval_s=round(time.perf_counter() - t0, 2))
        res["models"][mid] = sc
        print(json.dumps({mid: [sc["nrmse_step"], sc["nrmse_rollout"], r.get("val_nrmse_rollout")]}), flush=True)
    # context: coarse scheme (all data sets) and persistence
    for key in sorted({tuple(json.loads(k.replace("(", "[").replace(")", "]").replace("'", '"'))) for k in res["data"]}):
        u, _, _ = load(key, split)
        res["context"][f"coarse_{key}"] = efk.score(*predict_coarse(key, u), u)
        res["context"][f"persistence_{key}"] = efk.score(*predict_persistence(u), u)
    return res


def compact(sc: dict, nd: int = 4) -> dict:
    return {k: ([float(f"{x:.{nd}g}") for x in v] if k == "rollout_nrmse_per_step_mean" else v) for k, v in sc.items()}


# ---------------------------------------------------------------- records
EVAL_INFO = {"split": "test", "n_traj": 100, "test_evaluations": 1, "code": "src/eval/eval_phase5.py",
             "marker": "results/phase5/TEST_EVALUATED.json", "date": "2026-12-07",
             "metric_definition": "as phase 1 (src.eval.eval_fisher_kpp.score): nrmse_step teacher-forced one step from "
                                  "the reference at all 200 levels, nrmse_rollout 200-step rollout from t = 0 (horizon "
                                  "t = 1), mean over 100 trajectories and 200 steps; networks in float32 on CPU"}
TEST_KEYS = ("nrmse_step_t0", "nrmse_step_max_level", "nrmse_rollout_t0.25", "nrmse_rollout_t0.5", "nrmse_rollout_t1.0",
             "rollout_finite", "rollout_range", "max_excursion_outside_01")


def fill(rec: dict, sc: dict, data: dict) -> dict:
    rec = dict(rec)
    rec["nrmse_step"], rec["nrmse_rollout"], rec["stable_horizon"] = sc["nrmse_step"], sc["nrmse_rollout"], sc["stable_horizon"]
    rec["test"] = {k: sc[k] for k in TEST_KEYS}
    rec["evaluation_test"] = {**EVAL_INFO, "seed": data["meta"].get("seed"), "data_file": data["file"],
                              "model": sc["weights"], "eval_commit": git_state()["commit"]}
    if rec.get("val_nrmse_rollout"):
        rec["test_over_val_rollout"] = sc["nrmse_rollout"] / rec["val_nrmse_rollout"]
    rec.pop("test_note", None)
    rec.setdefault("llm_settings", None)
    rec["test_llm_settings"] = LLM_SETTINGS
    return rec


def persistence_record(system: str, sc: dict, data: dict) -> dict:
    from src.reference.reactions import SYSTEMS
    return {"approach": 0, "phase": 5, "variant": "persistence-phase5", "label": "persistence (copy u(t = 0))",
            "test_case": f"partial_physics_{system}", "params": SYSTEMS[system].params, "grid": efk.NX, "dt": efk.DT,
            "coarsening": 1, "nrmse_step": sc["nrmse_step"], "nrmse_rollout": sc["nrmse_rollout"],
            "stable_horizon": sc["stable_horizon"], "test": {k: sc[k] for k in TEST_KEYS},
            "params_total": 0, "params_nonzero": 0, "flops_per_time_unit": 0, "peak_memory_mb": None,
            "wallclock_s_per_time_unit": None, "build_cost": None, "training_cost": None, "llm_settings": LLM_SETTINGS,
            "evaluation_test": {**EVAL_INFO, "seed": data["meta"].get("seed"), "data_file": data["file"]},
            "provenance": {"config": "src/eval/eval_phase5.py"}}


def cmd_val_dry():
    res = evaluate("val")
    bad = []
    recs = {model_id(t["rec"]): t["rec"] for t in targets()}
    for mid, sc in res["models"].items():
        v = recs[mid].get("val_nrmse_rollout")
        if v and abs(sc["nrmse_rollout"] / v - 1) > 1e-3:
            bad.append((mid, sc["nrmse_rollout"], v))
    (OUT / "val_dry.json").write_text(json.dumps({"mismatch_vs_recorded_val": bad,
                                                  "models": {k: compact(v) for k, v in res["models"].items()},
                                                  "context": {k: compact(v) for k, v in res["context"].items()}}))
    print(json.dumps({"n_models": len(res["models"]), "mismatch_vs_recorded_val": bad}))


def cmd_test():
    if MARKER.exists():
        raise SystemExit(f"test split already evaluated ({MARKER}); refusing to run again")
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started"}))
    res = evaluate("test")
    (OUT / "test_results.json").write_text(json.dumps({**res, "models": {k: compact(v) for k, v in res["models"].items()},
                                                       "context": {k: compact(v) for k, v in res["context"].items()}}))
    tg = targets()
    lines = RUNS.read_text().splitlines()
    for t in tg:
        r = t["rec"]
        lines[t["line"]] = json.dumps(fill(r, res["models"][model_id(r)], res["data"][str(data_key(r))]))
    for s in ("S0", "S1", "S2"):
        key = ("FK", *S0_PAIR) if s == "S0" else ("PP", s)
        lines.append(json.dumps(persistence_record(s, res["context"][f"persistence_{key}"], res["data"][str(key)])))
    RUNS.write_text("\n".join(lines) + "\n")
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                  "records_filled": len(tg), "records_appended": 3,
                                  "data": res["data"]}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val-dry", "test", "report"])
    a = ap.parse_args()
    if a.cmd == "report":
        from src.eval.report_phase5 import main as rep
        return rep()
    {"val-dry": cmd_val_dry, "test": cmd_test}[a.cmd]()


if __name__ == "__main__":
    main()
