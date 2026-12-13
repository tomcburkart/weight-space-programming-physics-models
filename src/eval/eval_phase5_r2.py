"""Phase 5 evaluation round 2 (briefs/phase5_eval2.md). Reuses src.eval.eval_phase5 (same metrics, records, fill).

  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r2 val    # a3-lie / a3-strang on val, cost; appends 8 records
  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r2 test   # ONE-TIME: test split for every untested phase 5 record
  uv run python -m src.eval.eval_phase5_r2 check                          # selection check (validation logs only)
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import torch

from src.build import fisher_kpp_exact_reaction as fer
from src.eval import eval_fisher_kpp as efk
from src.eval import eval_phase5 as ep
from src.eval.records import append, hardware

OUT = ep.OUT
MARKER = OUT / "TEST_EVALUATED_R2.json"
VAL_OUT = OUT / "exact_reaction_val.json"
TEST_OUT = OUT / "test_results_r2.json"
LLM = {**ep.LLM_SETTINGS, "session": "phase 5 evaluation round 2 (briefs/phase5_eval2.md), Claude Code agent; the LLM "
       "wrote and ran the evaluation code only, no LLM call at inference time", "date": "2026-12-08"}
ep.LLM_SETTINGS = LLM
ep.EVAL_INFO = {**ep.EVAL_INFO, "code": "src/eval/eval_phase5_r2.py (reuses src/eval/eval_phase5.py)",
                "marker": "results/phase5/TEST_EVALUATED_R2.json", "date": "2026-12-08",
                "note": "round 2; round 1 models were not re-evaluated"}
PAIRS = fer.PAIRS
_orig_torch_net = ep.torch_net


def torch_net(rec: dict):
    v, rid = rec.get("variant", ""), rec.get("run_id") or ""
    if v in ("a3-lie", "a3-strang"):
        p = rec["params"]
        return (fer.make_net(v[3:], float(p["nu"]), float(p["rho"])).float().eval(),
                f"closed form, fisher_kpp_exact_reaction.make_net('{v[3:]}', nu, rho)")
    m = re.match(r"^(S\d)_s(\d)", rid)
    if m:
        from src.train.phase5_pp_train import build
        w = ep.ROOT / "data" / "models" / "phase5_pp" / rid / "weights.pt"
        net = build(m.group(1), int(m.group(2)))
        net.load_state_dict(torch.load(w, weights_only=True))
        return net.eval(), str(w.relative_to(ep.ROOT))
    return _orig_torch_net(rec)


ep.torch_net = torch_net


def predict_ref(stepfn, u: np.ndarray, nu: float, rho: float) -> tuple:
    f = lambda v: stepfn(v, nu, rho, efk.DX, efk.DT)
    step, v, roll = f(u[:, :-1]), u[:, 0], []
    for _ in range(efk.N_STEPS):
        v = f(v)
        roll.append(v)
    return step, np.stack(roll, 1)


def context(u: np.ndarray, nu: float, rho: float) -> dict:
    from src.build.fisher_kpp_wsp import make_net as euler_net
    return {"coarse_euler": efk.score(*efk.predict_coarse(u, nu, rho), u),
            "coarse_lie": efk.score(*predict_ref(fer.lie_step, u, nu, rho), u),
            "coarse_strang": efk.score(*predict_ref(fer.strang_step, u, nu, rho), u),
            "a3_euler": efk.score(*efk.predict_net(euler_net(nu, rho, dtype=torch.float64).float().eval(), u, torch.float32), u)}


# ---------------------------------------------------------------- cost
def blocks(net):
    return [net] if isinstance(net, fer.FisherKPPNet) else [net.react, net.lie]


def cost(net) -> dict:
    """Analytic, as phase 1 (MAC = 2, bias/ReLU/residual add = 1) per grid point per step x 256 x 200."""
    dense = nz = 0
    hid = []
    for b in blocks(net):
        h, ks = b.conv1.weight.shape[0], b.conv1.weight.shape[2]
        hid.append(h)
        dense += 2 * h * ks + h + h + 2 * h + 1 + 1
        nz += (2 * int((b.conv1.weight != 0).sum()) + int((b.conv1.bias != 0).sum()) + h
               + 2 * int((b.conv2.weight != 0).sum()) + int((b.conv2.bias != 0).sum()) + 1)
    n = efk.N_STEPS * efk.NX
    total = sum(p.numel() for p in net.parameters()) + sum(b.numel() for b in net.buffers())
    nonzero = sum(int((p != 0).sum()) for p in net.parameters()) + sum(int((b != 0).sum()) for b in net.buffers())
    mem = (total + efk.NX + (efk.NX + 2) + 2 * max(hid) * efk.NX + efk.NX) * 4 / 2**20
    return {"params_total": total, "params_nonzero": nonzero, "flops_per_time_unit": dense * n,
            "flops_per_time_unit_nonzero_only": nz * n,
            "flops_method": "analytic per grid point per step (MAC = 2, bias/ReLU/residual add = 1) x 256 points x "
                            "200 steps, summed over blocks; dense = as executed by PyTorch, nonzero_only = structural",
            "peak_memory_mb": mem,
            "peak_memory_method": "analytic, inference, batch 1, float32: parameters + input + padded input + widest "
                                  "hidden pre/post ReLU + output (as phase 1)"}


def wall(net) -> dict:
    u0 = efk.timing_ics(64)[:, ::4]
    out = {"cpu_float32_batch1": efk.time_torch(net, "cpu", 1, u0)}
    if torch.backends.mps.is_available():
        out["mps_float32_batch1"] = efk.time_torch(net, "mps", 1, u0)
        out["mps_float32_batch64"] = efk.time_torch(net, "mps", 64, u0)
    return out


# ---------------------------------------------------------------- commands
def cmd_val():
    res, recs = {}, []
    for nu, rho in PAIRS:
        u, meta, path = ep.load(("FK", nu, rho), "val")
        tg = efk.tag(nu, rho)
        res[tg] = {"data": path, "context": {k: ep.compact(v) for k, v in context(u, nu, rho).items()}}
        for var in fer.VARIANTS:
            net = fer.make_net(var, nu, rho).float().eval()
            sc = efk.score(*efk.predict_net(net, u, torch.float32), u)
            k = fer.choose_intervals(var, rho)
            c = cost(net)
            w = wall(net)
            res[tg][fer.LABEL[var]] = ep.compact(sc)
            print(json.dumps({tg: fer.LABEL[var], "val_rollout": sc["nrmse_rollout"], "params": c["params_total"]}), flush=True)
            recs.append({
                "approach": 3, "phase": 5, "variant": fer.LABEL[var], "run_id": f"{fer.LABEL[var]}_{tg}",
                "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho}, "grid": efk.NX, "dt": efk.DT,
                "coarsening": 1, "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                "test_note": "filled once by eval_phase5_r2 test",
                "val_nrmse_step": sc["nrmse_step"], "val_nrmse_rollout": sc["nrmse_rollout"],
                "val": {kk: sc[kk] for kk in ep.TEST_KEYS}, "val_data_file": path,
                "val_context": {kk: {"nrmse_step": v["nrmse_step"], "nrmse_rollout": v["nrmse_rollout"]}
                                for kk, v in res[tg]["context"].items()},
                "approximation": {"function": f"exact logistic flow g_a(v) = v e^a / (1 + v (e^a - 1)), a = rho dt"
                                              + (" (two banks, a/2 each)" if var == "strang" else ""),
                                  "range": [fer.LO, fer.HI], "n_intervals": k, "n_breakpoints": k + 1,
                                  "n_relu_hinges_per_bank": k - 1, "spacing": (fer.HI - fer.LO) / k,
                                  "bound_step_abs": fer.step_bound(var, rho, k)},
                "architecture": ("u + Conv1d(K+1,1,1)(ReLU(Conv1d(1,K+1,3,circular)(u)))" if var == "lie" else
                                 "Lie block (kernel 3) after a pointwise block (kernel 1), each u + conv2(relu(conv1 u))"),
                **c, "wallclock_s_per_time_unit": w, "wallclock_hardware": hardware() + f", torch {torch.__version__}; best of "
                                                                                       f"{efk.REPS} after warm-up",
                "build_cost": {"tokens": None, "tokens_note": "exact-reaction build session, see results/session_tokens.jsonl "
                               "(one session shared by all 8 records)", "build_iterations": 1,
                               "note": "docs/findings/2026-12-08_exact_reaction_build.md"},
                "training_cost": None, "llm_settings": LLM,
                "provenance": {"code": "src/build/fisher_kpp_exact_reaction.py (make_net, closed form)",
                               "build_output": "results/phase5/exact_reaction_build.json",
                               "eval": "src/eval/eval_phase5_r2.py val"}})
    VAL_OUT.write_text(json.dumps(res, indent=1))
    have = {json.loads(x).get("run_id") for x in ep.RUNS.read_text().splitlines()}
    for r in recs:
        if r["run_id"] not in have:
            append(r)


def cmd_test():
    if MARKER.exists():
        raise SystemExit(f"test split already evaluated ({MARKER}); refusing to run again")
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started"}))
    res = ep.evaluate("test")
    extra = {}
    for nu, rho in PAIRS:
        u, _, _ = ep.load(("FK", nu, rho), "test")
        extra[efk.tag(nu, rho)] = {k: ep.compact(v) for k, v in context(u, nu, rho).items()}
    TEST_OUT.write_text(json.dumps({**res, "models": {k: ep.compact(v) for k, v in res["models"].items()},
                                    "context": {k: ep.compact(v) for k, v in res["context"].items()},
                                    "context_exact_reaction": extra}))
    tg = ep.targets()
    lines = ep.RUNS.read_text().splitlines()
    for t in tg:
        r = t["rec"]
        lines[t["line"]] = json.dumps(ep.fill(r, res["models"][ep.model_id(r)], res["data"][str(ep.data_key(r))]))
    ep.RUNS.write_text("\n".join(lines) + "\n")
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                  "records_filled": len(tg), "models": [ep.model_id(t["rec"]) for t in tg],
                                  "data": res["data"]}, indent=1))


def cmd_check():
    """Selection check (validation only): does C checkpoint selection include step 0, and its value."""
    out = {}
    for n in (1, 10, 100):
        for ap in (4, 5):
            rid = f"a{ap}_nu0.001_rho10.0_data-N{n}"
            s = json.loads((ep.ROOT / "data" / "models" / "phase5" / rid / "summary.json").read_text())
            c = s["checkpoints"]
            out[rid] = {"step0_included": c[0]["step"] == 0, "step0_val": c[0]["val_nrmse_rollout"],
                        "selected_step": s["selected_step"], "selected_val": s["selected_val_nrmse_rollout"],
                        "n_checkpoints": len(c)}
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val", "test", "check"])
    {"val": cmd_val, "test": cmd_test, "check": cmd_check}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
