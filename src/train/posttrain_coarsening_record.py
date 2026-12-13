"""Records for the phase 3 training session (approaches 4 and 5 at k = 2, 4, 8): one compact record per
(approach, case, pair or regime, k) in results/runs.jsonl, full detail in results/coarsening/phase3_posttrain.jsonl.

Usage: uv run python -m src.train.posttrain_coarsening record --case fk|gt|go --ks 2,4,8 [--meta JSON] [--no-runs]
"""

from __future__ import annotations

import json
import math

import torch

from src.build import coarsening_wsp as cw
from src.build import fisher_kpp_wsp as fkw
from src.build import gray_scott_wsp as gsw
from src.train import posttrain_coarsening as pc
from src.train import posttrain_fisher_kpp as v1
from src.train import posttrain_gray_scott as pg

LLM = {"model_id": "claude-opus-5-5", "effort": "not exposed", "max_tokens": "not exposed",
       "claude_code_version": "2.1.326", "plan": "subscription", "tools": "enabled", "date": "2026-11-27",
       "role": "training session"}


def g(x, n=4):
    if x is None:
        return None
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return float(f"{x:.{n}g}")


def clean(obj):
    """Non-finite floats -> strings ("inf", "nan") so both files stay strict JSON."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def rounded(obj, n=4):
    """Floats to n significant digits (detail file size: 1 MB pre-commit limit)."""
    if isinstance(obj, float):
        return obj if not math.isfinite(obj) else float(f"{obj:.{n}g}")
    if isinstance(obj, dict):
        return {k: rounded(v, n) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, n) for v in obj]
    return obj


def sweep_detail(x: dict) -> dict:
    out = {kk: x[kk] for kk in x if kk not in ("loss_history_every100", "loss_history_every50", "unroll_per_step",
                                                "skipped_steps", "checkpoints", "train_flops", "best_ckpt")}
    if "skipped_steps" in x:
        out["n_skipped_steps"] = len(x["skipped_steps"])
    out["checkpoints"] = [[c["step"]] + [c[kk] for kk in c if kk != "step"] for c in x["checkpoints"]]
    return out


def lr_key(lr: float) -> str:
    return f"{lr:.0e}"


def flops_total(tf: dict) -> int:
    return int(sum(t["total"] for t in tf.values()))


def cmd_record(case: str, ks: list[int], meta: dict, write_runs: bool = True):
    from src.eval.records import append, hardware

    cfg = pc.load_cfg(case)
    pc.DETAIL.parent.mkdir(parents=True, exist_ok=True)
    detail_rel = pc.relpath(pc.DETAIL)
    hw = hardware()
    for k in ks:
        if case == "fk":
            items = [(v1.tag(nu, rho), {"nu": nu, "rho": rho}) for nu, rho in cfg["pairs"]]
            s = cw.fk_setup(k)
        else:
            items = [(r, {"regime": r, "f": gsw.REGIMES[r][0], "k": gsw.REGIMES[r][1], "d_A": gsw.D_A,
                          "d_B": gsw.D_B}) for r in cfg["regimes"]]
            s = pc.gs_setup(case, k)
        for name, params in items:
            paths = {ap: pc.model_dir(ap, case, k) / f"{name}_summary.json" for ap in cfg["approaches"]}
            if not all(p.exists() for p in paths.values()):
                print(json.dumps({"not_finished": [case, k, name]}))
                continue
            for ap in cfg["approaches"]:
                sm = json.loads(paths[ap].read_text())
                if case == "fk":
                    net = pc.fk_load(ap, params["nu"], params["rho"], k)
                    total, nonzero = fkw.count_params(net)
                    fl = fkw.flops_per_point(net)
                    per_unit = s["grid"] * s["n_steps"]
                    mem = cw.fk_memory_mb(net, s["grid"])
                    drift = pc.fk_drift(params["nu"], params["rho"], k) if ap == 4 else None
                    v, b = sm["val"], sm["approach3_untrained_val_float32"]
                    keys = ("nrmse_step", "nrmse_rollout", "nrmse_rollout_t1.0", "stable_horizon")
                    val = {kk: g(v[kk]) if kk != "stable_horizon" else v[kk] for kk in keys}
                    val["finite"], val["range"] = v["finite"], [g(x) for x in (v["rollout_range"] or [])]
                    a3 = {kk: g(b[kk]) if kk != "stable_horizon" else b[kk] for kk in keys}
                    test_case = "fisher_kpp_1d"
                    arch = f"u + Conv1d({sm['hidden']},1,1)(ReLU(Conv1d(1,{sm['hidden']},3,circular)(u)))"
                    sweep = {lr_key(x["lr"]): [x["best_trained_step"], g(x["best_trained_val_nrmse_rollout"])]
                             for x in sm["sweep"]}
                    sel = {"step": sm["selected_step"], "val_nrmse_rollout": g(sm["final"]["best_val_nrmse_rollout"])}
                    extra = {"readout_lr_factor": sm["readout_lr_factor"],
                             "readout_check": {kk: (g(vv) if isinstance(vv, float) else vv)
                                               for kk, vv in sm["readout_check"].items()}}
                    extra_detail = {}
                    skipped = None
                else:
                    net = pc.gs_load(s, ap, case, k, name)
                    total, nonzero = gsw.count_params(net)
                    fl = gsw.flops_per_point(net)
                    per_unit = s["grid"] ** 2 / s["dt"]
                    mem = cw.gs_memory_mb(net, s["grid"])
                    with pc.gs_ctx(s, net.sq.out_channels + net.prod.out_channels):
                        drift = pc.gs_drift(s, case, k, name) if ap == 4 else None
                    v, b = sm["val"], sm["approach3_untrained_val_float32"]
                    keys = ("vrmse_step", "vrmse_rollout", "vrmse_rollout_1_5", "nrmse_step", "nrmse_rollout",
                            "stable_horizon", "vrmse_horizon", "long_finite", "vrmse_t1000")
                    fmt = lambda d: {kk: (g(d[kk]) if isinstance(d[kk], float) else d[kk]) for kk in keys}
                    val, a3 = fmt(v), fmt(b)
                    box = lambda bb: {"inside": bb["inside_box"], "A": [g(x, 3) for x in bb["A_range"]],
                                      "B": [g(x, 3) for x in bb["B_range"]],
                                      "first_substep_outside": bb["first_substep_outside"]}
                    val["box_30"], val["box_100"] = box(v["box_rollout_30"]), box(v["box_rollout_100"])
                    a3["box_30"] = box(b["box_rollout_30"])
                    test_case = "gray_scott_2d"
                    arch = (f"x + Conv2d(2,2,3,circular)(x) + Conv2d({sm['hidden_prod']},2,1)(ReLU(Conv2d(2,"
                            f"{sm['hidden_prod']},1)(Conv2d({sm['hidden_sq']},2,1)(ReLU(Conv2d(2,{sm['hidden_sq']},1)"
                            f"(x))))))")
                    sweep = {lr_key(x["lr"]): [x["best_trained_ckpt"][kk] if kk in ("step", "n_diverged") else
                                               g(x["best_trained_ckpt"][kk], 3) for kk in
                                               ("step", "val_vrmse_rollout30", "n_diverged", "vrmse_finite_traj_mean")]
                             for x in sm["sweep"]}
                    sel = {kk: (g(vv) if isinstance(vv, float) else vv) for kk, vv in sm["selected_ckpt"].items()}
                    skipped = {"sweep": sum(len(x["skipped_steps"]) for x in sm["sweep"]),
                               "final": len(sm["final"]["skipped_steps"])}
                    extra = {"substeps_per_snapshot": s["substeps"], "box": [list(s["box"][0]), list(s["box"][1])]}
                    extra_detail = {"fused_vs_module_selftest": sm["fused_vs_module_selftest"],
                                    "selection_metric_module": sm["selection_metric_module"]}
                tf = sm["train_flops"]
                steps_total = sum(sm["steps"].values())
                wall = sm["wall_s"]
                wall_train = sum(vv for kk, vv in wall.items() if kk.endswith("_train"))
                wall_all = sum(wall.values())
                rec = {
                    "approach": ap, "variant": cfg["variant"], "phase": 3,
                    "test_case": test_case, "params": params, "grid": s["grid"], "dt": s["dt"], "coarsening": k,
                    **({"substeps_per_snapshot": s["substeps"]} if case != "fk" else {}),
                    "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                    "note": "test metrics: evaluation session; val = validation split",
                    "val": val, "approach3_untrained_val_float32": a3,
                    "selected_checkpoint": sel, "lr_chosen": sm["lr"], "lr_sweep_best_trained": sweep, **extra,
                    "params_total": total, "params_nonzero": nonzero,
                    "flops_per_time_unit": g(fl["dense"] * per_unit),
                    "flops_per_time_unit_nonzero_only": g(fl["nonzero_only"] * per_unit),
                    "flops_method": "analytic dense, as approach 3 at this k",
                    "peak_memory_mb": {"inference_analytic_batch1_float32": g(mem),
                                       "training_mps_driver_allocated": g(sm["mps_driver_allocated_mb"]),
                                       "training_process_max_rss": g(sm["max_rss_mb"])},
                    "wallclock_s_per_time_unit": None,
                    "build_cost": None,
                    "training_cost": {
                        "steps_total": steps_total, "steps": sm["steps"], "batch_size": sm["batch_size"],
                        "flops_total": flops_total(tf), "flops_checkpoint_evals": sm["eval_flops_checkpointing"],
                        "flops_method": "analytic: 3 x forward (sum of unrolls) + loss + Adam; see detail",
                        "wallclock_s_train": g(wall_train), "wallclock_s_incl_evals": g(wall_all),
                        "device": f"mps ({hw}), torch {torch.__version__}, float32",
                        "implementation": "plain modules" if case == "fk" else "src/train/hinge_mps_split.py",
                        "wallclock_note": "MPS shared by 3 training processes; 4 and 5 back to back",
                        "n_train_trajectories": sm["n_train_trajectories"],
                        "unroll_curriculum": cfg["unroll_curriculum"],
                        **({"skipped_nonfinite_steps": skipped} if skipped is not None else {}),
                        "budget_rule": "same for 4 and 5 (steps, batch, data order, LR grid, selection)",
                    },
                    "setup_session_tokens": None,
                    "llm_settings": meta.get("llm_settings", LLM),
                    "training_session_note": "session wall-clock in detail file; tokens filled by the orchestrator",
                    "provenance": {"seed": {"init": sm["seed_init"], "batch": sm["seed_batch"]},
                                   "config": sm["config"], "weights": sm["weights"] + " (gitignored)",
                                   "script": "src/train/posttrain_coarsening.py", "detail": detail_rel},
                }
                if ap == 4:
                    if case == "fk":
                        rec["weight_drift_vs_approach3"] = {
                            "rel_change_all": g(drift["rel_change"]["all_params"], 3),
                            "stencil_rel_err": g(drift["stencil_trained_ch0_rel_err"], 3),
                            "breakpoint_shift_over_h_max": g(drift["breakpoint_shift_over_h"]["max"], 3)}
                    else:
                        pt = drift["rel_change_per_tensor"]
                        rec["weight_drift_vs_approach3"] = {
                            "rel_change_all": g(drift["rel_change_all_params"], 3),
                            "rel_change_max_tensor": max(pt, key=lambda kk: pt[kk] or 0),
                            "rel_change_max": g(max(vv or 0 for vv in pt.values()), 3),
                            "B_breakpoint_shift_over_h_B_max": g(drift["B_breakpoint_shift_over_h_B"]["max"], 3),
                            "pointwise_rms_err_rel_A_B_in_0_1": g(drift["pointwise_on_constant_fields"]["A_B_in_0_1"]
                                                                 ["approach4_rms_err_rel_to_rms_update"], 3)}
                det = {"kind": "posttrain", "case": case, "variant": cfg["variant"], "coarsening": k,
                       "approach": ap, "name": name, "setup": pc.gs_public(s) if case != "fk" else s,
                       "summary_file": str(paths[ap].relative_to(pc.ROOT)) + " (gitignored)",
                       "init": sm["init"], "val_full": v,
                       "approach3_val_full": b if ap == 4 else "see the approach 4 line",
                       "sweep": [sweep_detail(x) for x in sm["sweep"]],
                       "checkpoint_columns": ["step", "val_nrmse_rollout"] if case == "fk" else
                       ["step", "val_vrmse_rollout30", "n_diverged", "vrmse_finite_traj_mean", "mean_finite_snapshots"],
                       "final_checkpoints": sweep_detail(sm["final"])["checkpoints"],
                       "final_n_skipped_steps": len(sm["final"].get("skipped_steps", [])),
                       "final_loss_history_every500": [h for h in (sm["final"].get("loss_history_every100") or
                                                                   sm["final"].get("loss_history_every50"))
                                                       if h["step"] % 500 == 0],
                       "train_flops": tf, "wall_s": wall, "weight_drift_vs_approach3": drift, **extra_detail}
                with pc.DETAIL.open("a") as fh:
                    fh.write(json.dumps(clean(rounded(det))) + "\n")
                if write_runs:
                    append(clean(rec))
                print(json.dumps({"recorded": [case, k, name, ap], "bytes": len(json.dumps(clean(rec)))}), flush=True)
