"""Phase 5 evaluation round 4 (briefs/phase5_eval4.md): the 134 phase 5 F records (noisy training data) on the CLEAN test split.

Reuses src.eval.eval_phase5 (metrics, records, fill) and src.eval.eval_phase5_r3 (E model classes);
F weights are under data/models/phase5_noise/<run_id>/weights.pt. Test data are never noised.

  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r4 val-dry   # clean val split, check vs recorded val_clean (no records)
  scripts/run_limited.sh uv run python -m src.eval.eval_phase5_r4 test      # ONE-TIME: clean test split, fills the 134 records
"""

from __future__ import annotations

import argparse
import json
import re
import time

import torch

from src.eval import eval_phase5 as ep
from src.eval import eval_phase5_r3 as r3

OUT = ep.OUT
MARKER = OUT / "TEST_EVALUATED_R4.json"
TEST_OUT = OUT / "test_results_r4.json"
VAL_OUT = OUT / "val_dry_r4.json"
LLM = {**ep.LLM_SETTINGS, "session": "phase 5 evaluation round 4 (briefs/phase5_eval4.md), Claude Code agent; the LLM "
       "wrote and ran the evaluation code only, no LLM call at inference time", "date": "2026-12-12"}
ep.LLM_SETTINGS = LLM
ep.EVAL_INFO = {**ep.EVAL_INFO, "code": "src/eval/eval_phase5_r4.py (reuses src/eval/eval_phase5.py)",
                "marker": "results/phase5/TEST_EVALUATED_R4.json", "date": "2026-12-12",
                "note": "round 4 (phase 5 F records only, noisy training data); test split clean (never noised); "
                        "earlier models were not re-evaluated"}
WDIR = ep.ROOT / "data" / "models" / "phase5_noise"
PP = re.compile(r"^(S\d)_s(\d)_noise")
UDE = re.compile(r"^(S\d)_(ude-unknown|ude-full|sitl)-noise")


def torch_net(rec: dict):
    rid = rec.get("run_id") or ""
    w = WDIR / rid / "weights.pt"
    if m := PP.match(rid):
        from src.train.phase5_pp_train import build
        net = build(m.group(1), int(m.group(2)))
    elif m := UDE.match(rid):
        from src.train.phase5_ude import make_model
        net = make_model(m.group(2), m.group(1))
    else:
        raise SystemExit(f"not an F run: {rid}")
    net.load_state_dict(torch.load(w, weights_only=True, map_location="cpu"))
    return net.float().eval(), str(w.relative_to(ep.ROOT))


ep.torch_net = torch_net
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def predict_net_dev(net, u, dtype=torch.float32, chunk_states: int = 500):
    """efk.predict_net (teacher-forced step from every level, rollout from t = 0) on DEV without autograd.
    MPS because the 124-channel hinge banks take ~65 ms per rollout step on this CPU (~25 s per model) vs ~1 ms on MPS;
    float32 as before; the val-dry check against val_clean (computed on MPS in training) confirms the pipeline."""
    nx, ns = r3.efk.NX, r3.efk.N_STEPS
    net = net.to(DEV, dtype)
    n = u.shape[0]
    with torch.no_grad():
        x = torch.as_tensor(u[:, :-1].reshape(-1, 1, nx), dtype=dtype, device=DEV)
        step = torch.cat([net(x[i:i + chunk_states]) for i in range(0, x.shape[0], chunk_states)])
        step = step.reshape(n, ns, nx).cpu().double().numpy()
        v = torch.as_tensor(u[:, 0][:, None, :], dtype=dtype, device=DEV)
        roll = []
        for _ in range(ns):
            v = net(v)
            roll.append(v[:, 0])
        roll = torch.stack(roll, 1).cpu().double().numpy()
    return step, roll


r3.efk.predict_net = predict_net_dev
ep.EVAL_INFO["metric_definition"] = ep.EVAL_INFO["metric_definition"].replace(
    "networks in float32 on CPU", f"networks in float32 on {DEV.upper()} (round 4)")


def check_targets() -> list[dict]:
    tg = ep.targets()
    bad = [t["rec"].get("run_id") for t in tg if t["rec"].get("experiment") != "F"]
    if bad or len(tg) != 134:
        raise SystemExit(f"expected exactly the 134 F records untested, got {len(tg)} (non-F: {bad})")
    return tg


def cmd_val_dry():
    tg = check_targets()
    res = ep.evaluate("val")                                  # clean validation split
    recs = {ep.model_id(t["rec"]): t["rec"] for t in tg}
    ratio = {mid: sc["nrmse_rollout"] / recs[mid]["val_clean_nrmse_rollout"] for mid, sc in res["models"].items()}
    VAL_OUT.write_text(json.dumps({"cpu_over_recorded_val_clean": ratio}))
    print(json.dumps({"n": len(ratio), "ratio_min": min(ratio.values()), "ratio_max": max(ratio.values())}))


def fill(rec: dict, sc: dict, data: dict) -> dict:
    rec = ep.fill(rec, sc, data)
    rec["test_over_val_rollout"] = sc["nrmse_rollout"] / rec["val_clean_nrmse_rollout"]
    rec["test_over_val_rollout_basis"] = "val_clean_nrmse_rollout (selected checkpoint on the clean validation split)"
    rec["test_over_noisy_val_rollout"] = sc["nrmse_rollout"] / rec["val_nrmse_rollout"]
    rec["note"] = ("val_* on the NOISY validation split (selection), val_clean_* = selected checkpoint on the clean "
                   "validation split; test fields = selected checkpoint on the CLEAN test split, evaluated once "
                   "(briefs/phase5_eval4.md)")
    return rec


def cmd_test():
    if MARKER.exists():
        raise SystemExit(f"test split already evaluated ({MARKER}); refusing to run again")
    check_targets()
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "started"}))
    res = ep.evaluate("test")
    TEST_OUT.write_text(json.dumps({**res, "models": {k: ep.compact(v) for k, v in res["models"].items()},
                                    "context": {k: ep.compact(v) for k, v in res["context"].items()}}))
    tg = ep.targets()
    lines = ep.RUNS.read_text().splitlines()
    for t in tg:
        r = t["rec"]
        lines[t["line"]] = json.dumps(fill(r, res["models"][ep.model_id(r)], res["data"][str(ep.data_key(r))]))
    ep.RUNS.write_text("\n".join(lines) + "\n")
    MARKER.write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "done",
                                  "records_filled": len(tg), "models": [ep.model_id(t["rec"]) for t in tg],
                                  "data": res["data"]}, indent=1))


# ---------------------------------------------------------------- report (from the filled records; no evaluation)
TABLES_TEST = OUT / "F_noise_tables_test.md"
F_START, F_END = "<!-- F block (src/eval/eval_phase5_r4.py report) -->", "<!-- /F block -->"
SIG_COLS = (0.0001, 0.001, 0.003, 0.01, 0.03, 0.1)


def test_by_rid() -> dict:
    out = {}
    for line in ep.RUNS.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == 5 and r.get("run_id") and r.get("nrmse_rollout") is not None:
            out[r["run_id"]] = r
    return out


def noise_free_test(recs: dict) -> dict:
    """Same keys as phase5_noise_report.noise_free (D3 / E runs), test rollout nRMSE from their records."""
    from src.train import phase5_noise as pn
    from src.train import phase5_ude as ude
    tags, out = ude.chosen_tags(), {}
    for sy in pn.SYSTEMS:
        for n in pn.NS:
            for k in (2, 3):
                if (r := recs.get(f"{sy}_s{k}_N{n}")):
                    out[(sy, f"setup{k}", n)] = r["nrmse_rollout"]
            for v in pn.UDE_VARIANTS:
                rid = f"S1_{v}-lr{tags[v]}" if (sy == "S1" and n == 100) else f"{sy}_{v}-N{n}"
                if (r := recs.get(rid)):
                    out[(sy, v, n)] = r["nrmse_rollout"]
    return out


def cmd_report():
    from collections import defaultdict
    from src.train import phase5_noise as pn
    from src.train import phase5_noise_report as pnr
    recs, ss = test_by_rid(), pnr.summaries()
    g = defaultdict(dict)
    for s in ss:
        g[(s["system"], pnr.series_of(s), s["sigma"], s["n_train"])][s.get("noise", {}).get("rep", 0)] = \
            recs[s["id"]]["nrmse_rollout"]
    nf = noise_free_test(recs)
    # 1. test version of F_noise_tables.md, same format (pnr.cmd_tables with the test grid)
    pnr.grid, pnr.TABLES = (lambda _ss: g), TABLES_TEST
    gap = pnr.cmd_tables(ss, nf)
    txt = TABLES_TEST.read_text().splitlines()
    txt[0] = ("# Phase 5 F: CLEAN-TEST rollout nRMSE (selected on noisy validation, evaluated once), generated by "
              "src/eval/eval_phase5_r4.py report (format of src/train/phase5_noise_report.py)")
    TABLES_TEST.write_text("\n".join(txt).replace("of clean val rollout nRMSE", "of clean test rollout nRMSE") + "\n")
    # 2. F block in results/phase5_summary.md
    f = pnr.fmt

    def cell(sy, se, x, n):
        reps = g.get((sy, se, x, n))
        if not reps:
            return "–"
        v = list(reps.values())
        return f"{f(reps.get(0))} [{f(min(v))}-{f(max(v))}]" if len(v) > 1 else f(reps.get(0))

    lab = {"setup2": "setup 2", "setup3": "setup 3", "ude-unknown": "ude-unknown (E-A)", "ude-full": "ude-full (E-B)",
           "sitl": "sitl (E-C)"}
    head = "| series | sigma 0 | " + " | ".join(f"{x:g}" for x in SIG_COLS) + " |"
    sep = "|---|---|" + "---|" * len(SIG_COLS)
    F = [r for r in recs.values() if r.get("experiment") == "F"]
    ratio = [r["test_over_val_rollout"] for r in F]
    L = [F_START, "## F: half-known physics with noisy training data (round 4, 2026-12-12)", "",
         f"{len(F)} runs (briefs/phase5_F_noise.md), selected on the noisy validation split, evaluated once on the "
         "**clean** test split (100 trajectories, never noised); metrics as D/E (200-step rollout nRMSE from t = 0). "
         "sigma 0 = the D3 / E test value. Repeats (rep 0-2; S1/S2, setups 2/3, N = 10, sigma 1e-3 and 1e-2) as "
         "rep 0 [min-max]. Test / clean-validation ratio over all F runs: "
         f"{min(ratio):.3f} to {max(ratio):.3f}. Per-run detail in results/runs.jsonl; same tables in "
         "results/phase5/F_noise_tables_test.md.", ""]
    for sy in pn.SYSTEMS:
        L += [f"**{sy} {pnr.SYSTEMS[sy].label}, N = 10, test rollout nRMSE**", "", head, sep]
        for se in pnr.SERIES:
            cs = [cell(sy, se, x, 10) for x in SIG_COLS]
            if any(c != "–" for c in cs):
                L.append(f"| {lab[se]} | {f(nf.get((sy, se, 10)))} | " + " | ".join(cs) + " |")
        L += ["", f"**{sy}, N = 1 and 100**", "", head.replace("| series |", "| series | N |"),
              sep.replace("|---|", "|---|---|", 1)]
        for se in pnr.SERIES:
            for n in (1, 100):
                cs = [cell(sy, se, x, n) for x in SIG_COLS]
                if any(c != "–" for c in cs):
                    L.append(f"| {lab[se]} | {n} | {f(nf.get((sy, se, n)))} | " + " | ".join(cs) + " |")
        L.append("")
    L += ["**Setup-2 vs setup-3 gap on test**, (setup3 - setup2) / setup3, rep 0", "",
          "| system | N | " + " | ".join(f"{x:g}" for x in SIG_COLS) + " |", "|---|---|" + "---|" * len(SIG_COLS)]
    for sy in ("S1", "S2"):
        for n in pn.NS:
            L.append(f"| {sy} | {n} | " + " | ".join(f"{gap[(sy, n, x)]:+.0%}" if (sy, n, x) in gap else "–"
                                                    for x in SIG_COLS) + " |")
    L += ["", F_END, ""]
    summ = ep.SUMMARY.read_text()
    if F_START in summ:
        summ = summ[:summ.index(F_START)] + summ[summ.index(F_END) + len(F_END):].lstrip("\n")
    summ = summ.replace("round 3 2026-12-09)", "round 3 2026-12-09, round 4 2026-12-12)", 1)
    ep.SUMMARY.write_text(summ.rstrip("\n") + "\n\n" + "\n".join(L))
    print(json.dumps({"ratio": [min(ratio), max(ratio)],
                      "gap_N10": {f"{a}_{x:g}": round(v, 3) for (a, n, x), v in gap.items() if n == 10}}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val-dry", "test", "report"])
    {"val-dry": cmd_val_dry, "test": cmd_test, "report": cmd_report}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
