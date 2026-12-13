"""Phase 5 overnight jobs (brief: briefs/phase5_overnight.md): setup 4 LR fix (job A) and the 12 skipped C runs (job B).

Imports the training code of phase5_pp_train (run_net), phase5_setup4_check (run, kernel_info) and phase5_budget_data
(run_one, run_45); nothing is copied. Validation only; the test split is never opened.

Usage (repo root):
  uv run python -m src.train.phase5_overnight time --kind S1_s4 --out FILE     # short step timing, run 4 at once
  uv run python -m src.train.phase5_overnight schedule                          # writes results/phase5/schedule_overnight.json
  nohup scripts/run_limited.sh uv run python -m src.train.phase5_overnight jobA > results/phase5/logs/d5_driver.log 2>&1 &
  nohup scripts/run_limited.sh uv run python -m src.train.phase5_overnight jobB > results/phase5/logs/c2_mps.log 2>&1 &

Job A: S1 N = 100 setup 4 sweep over lr {1e-3, 3e-3, 1e-2} (3 MPS processes in parallel, readout factor 1, 100,000
steps), then with the chosen lr setup 4 at N = 1, 10 (S1; N = 100 is the sweep run), N = 1, 10, 100 (S2, S0), at most two
at a time. Job B: approaches 4/5 at N = 1, 10, 100 for (2.5e-4, 1) and (1e-3, 10), specs copied from schedule_bc.json,
one sequential MPS queue. No run starts if its estimated end is after NO_END_AFTER.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

from src.train import phase5_budget_data as pbd
from src.train import phase5_pp_train as ppt
from src.train import phase5_setup4_check as s4c

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "results" / "phase5" / "logs"
SCHEDULE = ROOT / "results" / "phase5" / "schedule_overnight.json"
TIMING = LOGS / "d5_timing.json"
NO_END_AFTER = dt.datetime(2026, 12, 8, 7, 45)
SWEEP_LRS = {"1e-3": 1e-3, "3e-3": 3e-3, "1e-2": 1e-2}
EXT_LRS = {"3e-2": 3e-2, "1e-1": 1e-1}           # morning addendum: 1e-2 was the grid edge
EXT_NO_END_AFTER = dt.datetime(2026, 12, 8, 11, 15)
FAIL_ABOVE = 0.05
B_PAIRS = [[0.00025, 1], [0.001, 10]]          # priority order


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def log(obj) -> None:
    print(json.dumps({**obj, "time": now()}), flush=True)


# ---------------------------------------------------------------- specs
def sweep_spec(tag: str) -> dict:
    return {"id": f"S1_s4lr{tag}_N100", "system": "S1", "setup": 4, "approach": 5, "variant": f"pp-setup4-lr{tag}",
            "n_train": 100, "steps": ppt.load_cfg()["steps"], "lr": {**SWEEP_LRS, **EXT_LRS}[tag], "readout_lr_factor": 1.0}


def fix_spec(system: str, n: int, lr: float) -> dict:
    return {"id": f"{system}_s4fix_N{n}", "system": system, "setup": 4, "approach": 5, "variant": f"pp-setup4-fix-N{n}",
            "n_train": n, "steps": ppt.load_cfg()["steps"], "lr": lr, "readout_lr_factor": 1.0}


FOLLOW = [("S1", 1), ("S1", 10), ("S2", 1), ("S2", 10), ("S2", 100), ("S0", 1), ("S0", 10), ("S0", 100)]


def b_specs() -> list[dict]:
    bc = json.loads(pbd.SCHEDULE.read_text())["queues"]["mps"]
    out = []
    for pair in B_PAIRS:
        for n in (1, 10, 100):
            for ap in (4, 5):
                s = next(x for x in bc if x["approach"] == ap and x["pair"] == pair and x["n_train"] == n)
                out.append({k: v for k, v in s.items() if k not in ("est_s", "est_end_h")})
    return out


# ---------------------------------------------------------------- single run (child process of job A)
def cmd_run(spec: dict) -> None:
    s4c.OUT = ppt.OUT                    # weights under data/models/phase5_pp/ (s4c.run sets ppt.OUT = s4c.OUT)
    try:
        s = s4c.run(spec)
        log({"done": spec["id"], "val_rollout": s["val"]["nrmse_rollout"]})
    except Exception:
        log({"failed": spec["id"]})
        traceback.print_exc()
        sys.exit(1)


def summary(rid: str) -> dict | None:
    d = ppt.OUT / rid
    return json.loads((d / "summary.json").read_text()) if (d / "DONE.json").exists() else None


def wall(s: dict) -> float:
    return s["wall_train_s"] + s["wall_eval_s"]


# ---------------------------------------------------------------- timing
def cmd_time(kind: str, out: Path, n: int = 20) -> None:
    import numpy as np
    import torch
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2

    torch.set_num_threads(2)
    c2 = v2.load_cfg()
    dev = v1.device()
    batch = c2["batch_size"]
    if kind.endswith("_s4"):
        system = kind[:2]
        u_np = ppt.load_split(system, "train")[:50]
        u_val = ppt.load_split(system, "val")
        net = ppt.build(system, 4).to(dev).train()
        opt, sched = ppt.make_opt(net, 1e-3, 1.0, 10_000)
    else:
        nu, rho = (0.00025, 1.0) if kind == "rho1" else (0.001, 10.0)
        u_np = v1.load_split("train", nu, rho)[:50]
        u_val = v1.load_split("val", nu, rho)
        net = v1.initial_net(5, nu, rho, 0).to(dev).train()
        opt, sched = v2.make_opt(net, 1e-3, 1.0, 10_000)
    u = torch.as_tensor(u_np, device=dev)
    row = {"kind": kind, "started": now()}
    for m in (1, 5, 20):
        ts = []
        for rep in range(n + 3):
            ii = torch.randint(0, 50, (batch,), device=dev)
            tt = torch.randint(0, ppt.N_STEPS, (batch,), device=dev)
            v1.sync(dev)
            t0 = time.perf_counter()
            ppt.train_step(net, opt, sched, u, ii, tt, m)        # same step for both (rollout MSE, Adam)
            v1.sync(dev)
            if rep >= 3:
                ts.append(time.perf_counter() - t0)
        row[f"m{m}"] = float(np.median(ts))
    t0 = time.perf_counter()
    v2.val_rollout(net.eval(), torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64))
    row["val_eval"] = time.perf_counter() - t0
    row["s_per_100k_train"] = 1e5 * (0.2 * row["m1"] + 0.3 * row["m5"] + 0.5 * row["m20"])
    row["finished"] = now()
    out.write_text(json.dumps(row))
    print(json.dumps(row), flush=True)


def calibration() -> dict:
    """Measured sequential wall-clock / solo per-step timing estimate, per run kind (B+C and D3 runs)."""
    dtm = json.loads(ppt.TIMING.read_text())["timing"]
    bct = json.loads(pbd.SCHEDULE.read_text())["timing"]["mps"]
    meas = {}
    for k, pat, base in (("S1_s4", "S1_s4_N*", ppt.OUT), ("S2_s4", "S2_s4_N*", ppt.OUT),
                         ("rho1", "a[45]_nu0.001_rho1.0_data-N*", pbd.OUT),
                         ("rho10", "a[45]_nu0.00025_rho10.0_data-N*", pbd.OUT)):
        meas[k] = max(wall(json.loads(p.read_text())) for p in base.glob(pat + "/summary.json"))
    solo = {"S1_s4": dtm["S1_s4"]["s_per_100k_train"], "S2_s4": dtm["S2_s4"]["s_per_100k_train"],
            "rho1": bct["rho1"]["s_per_100k_train"], "rho10": bct["rho10"]["s_per_100k_train"]}
    cal = {k: meas[k] / solo[k] for k in meas}
    cal["S0_s4"] = cal["S1_s4"]        # no S0 setup-4 run measured before; S1's factor (the larger of the two s4 ones)
    return {"factor": cal, "measured_wall_s_max": meas, "solo_est_s_per_100k": solo}


# ---------------------------------------------------------------- schedule
def cmd_schedule() -> None:
    tim = json.loads(TIMING.read_text())
    cal = calibration()
    est = {k: round(cal["factor"][k] * tim[k]["s_per_100k_train"]) for k in cal["factor"]}   # 4 processes sharing the GPU
    t0 = dt.datetime.now()
    h = lambda t: (t - t0).total_seconds() / 3600
    # job A: sweep (3 in parallel), then follow-ups on two slots
    sweep = [{**sweep_spec(t), "est_s": est["S1_s4"]} for t in SWEEP_LRS]
    t_sweep = t0 + dt.timedelta(seconds=est["S1_s4"])
    for s in sweep:
        s["est_end"] = t_sweep.isoformat(timespec="minutes")
    slots, fol = [t_sweep, t_sweep], []
    for system, n in FOLLOW:
        i = min(range(2), key=lambda j: slots[j])
        e = est[f"{system}_s4"]
        end = slots[i] + dt.timedelta(seconds=e)
        run = end <= NO_END_AFTER
        fol.append({**fix_spec(system, n, None), "lr": "chosen on the sweep", "est_s": e,
                    "est_start": slots[i].isoformat(timespec="minutes"), "est_end": end.isoformat(timespec="minutes"),
                    "will_run": run})
        if run:
            slots[i] = end
    # job B: sequential
    tb, bq = t0, []
    for s in b_specs():
        e = est["rho1" if s["pair"][1] == 1 else "rho10"]
        end = tb + dt.timedelta(seconds=e)
        run = end <= NO_END_AFTER
        bq.append({**s, "est_s": e, "est_start": tb.isoformat(timespec="minutes"),
                   "est_end": end.isoformat(timespec="minutes"), "will_run": run})
        if run:
            tb = end
    sch = {
        "created": now(), "brief": "briefs/phase5_overnight.md", "no_run_ends_after": NO_END_AFTER.isoformat(),
        "rule": "a run starts only if now + its estimate <= no_run_ends_after; estimate = schedule est_s, replaced by "
                "the measured wall-clock of the last finished run of the same kind in the same queue",
        "timing": {"concurrent_4proc": tim, "calibration": cal, "est_s_per_run": est,
                   "note": "est = (measured sequential wall-clock / solo timing estimate) x step timing with 4 MPS "
                           "processes running at once (round 1: 3 x S1_s4 + rho1; round 2: S1_s4, S2_s4, S0_s4, rho10)"},
        "jobA": {"selection": "lowest validation rollout nRMSE (val.nrmse_rollout of the selected checkpoint) over the "
                              "sweep; no rerun if all > 0.05 or non-finite ({'no_fair_fix': ...} logged)",
                 "sweep": sweep, "follow_up": fol, "S1_N100": "the sweep run of the chosen lr (reused)",
                 "est_end": max([s["est_end"] for s in fol if s["will_run"]] + [t_sweep.isoformat(timespec="minutes")]),
                 "logs": "results/phase5/logs/d5_driver.log, d5_<id>.log"},
        "jobB": {"queue": bq, "skipped": [s["id"] for s in bq if not s["will_run"]],
                 "est_end": max(s["est_end"] for s in bq if s["will_run"]), "log": "results/phase5/logs/c2_mps.log",
                 "source": "results/phase5/schedule_bc.json (same lr, steps, subsets, selection)"},
        "launch": {"jobA": "nohup scripts/run_limited.sh uv run python -m src.train.phase5_overnight jobA > results/phase5/logs/d5_driver.log 2>&1 &",
                   "jobB": "nohup scripts/run_limited.sh uv run python -m src.train.phase5_overnight jobB > results/phase5/logs/c2_mps.log 2>&1 &"},
    }
    pbd.atomic_json(SCHEDULE, sch)
    print(json.dumps({"est_s": est, "jobA_end": sch["jobA"]["est_end"], "jobA_skipped": [f["id"] for f in fol if not f["will_run"]],
                      "jobB_end": sch["jobB"]["est_end"], "jobB_skipped": sch["jobB"]["skipped"]}))


def fits(est_s: float) -> bool:
    return dt.datetime.now() + dt.timedelta(seconds=est_s) <= NO_END_AFTER


# ---------------------------------------------------------------- job A driver (no torch here; children use MPS)
def spawn(spec: dict) -> subprocess.Popen:
    fh = (LOGS / f"d5_{spec['id']}.log").open("a")
    log({"start": spec["id"], "lr": spec["lr"]})
    return subprocess.Popen([sys.executable, "-m", "src.train.phase5_overnight", "run", "--spec", json.dumps(spec)],
                            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)


def cmd_job_a() -> None:
    sch = json.loads(SCHEDULE.read_text())
    procs = {t: spawn(sweep_spec(t)) for t in SWEEP_LRS if summary(sweep_spec(t)["id"]) is None}
    for t, p in procs.items():
        p.wait()
        log({"sweep_exit": sweep_spec(t)["id"], "code": p.returncode})
    res = {}
    for t in SWEEP_LRS:
        s = summary(sweep_spec(t)["id"])
        res[t] = None if s is None else {"val_nrmse_rollout": s["val"]["nrmse_rollout"], "selected_step": s["selected_step"],
                                          "kernel_offcentre_mean": s["kernel_info"]["kernel_offcentre_mean"]}
    ok = {t: r for t, r in res.items() if r and math.isfinite(r["val_nrmse_rollout"]) and r["val_nrmse_rollout"] <= FAIL_ABOVE}
    log({"sweep": res})
    if not ok:
        log({"no_fair_fix": res})
        log({"queue_finished": "jobA"})
        return
    best = min(ok, key=lambda t: ok[t]["val_nrmse_rollout"])
    lr = SWEEP_LRS[best]
    log({"chosen_lr": lr, "tag": best, "S1_N100_reuses": sweep_spec(best)["id"]})
    est = {s["system"]: s["est_s"] for s in sch["jobA"]["follow_up"]}
    todo = [fix_spec(system, n, lr) for system, n in FOLLOW]
    running: dict[str, tuple[subprocess.Popen, dict, float]] = {}
    while todo or running:
        for rid, (p, spec, t0) in list(running.items()):
            if p.poll() is not None:
                del running[rid]
                log({"exit": rid, "code": p.returncode})
                s = summary(rid)
                if s is not None:
                    est[spec["system"]] = wall(s)
        while todo and len(running) < 2:
            spec = todo.pop(0)
            if summary(spec["id"]) is not None:
                continue
            if not fits(est[spec["system"]]):
                log({"skipped_deadline": spec["id"], "est_s": round(est[spec["system"]])})
                continue
            running[spec["id"]] = (spawn(spec), spec, time.time())
        time.sleep(30)
    log({"queue_finished": "jobA"})


def sweep_result(tag: str) -> dict | None:
    s = summary(sweep_spec(tag)["id"])
    return None if s is None else {"val_nrmse_rollout": s["val"]["nrmse_rollout"], "selected_step": s["selected_step"],
                                   "kernel_offcentre_mean": s["kernel_info"]["kernel_offcentre_mean"]}


def cmd_sweep_ext(est_s: float) -> None:
    """Morning addendum: S1 N = 100 at lr 3e-2 and 1e-1 (two MPS processes, nothing else on the GPU); no follow-up."""
    log({"sweep_ext_est_s": round(est_s), "no_run_ends_after": EXT_NO_END_AFTER.isoformat()})
    procs = {}
    for t in EXT_LRS:
        if summary(sweep_spec(t)["id"]) is not None:
            continue
        if dt.datetime.now() + dt.timedelta(seconds=est_s) > EXT_NO_END_AFTER:
            log({"skipped_deadline": sweep_spec(t)["id"], "est_s": round(est_s)})
            continue
        procs[t] = spawn(sweep_spec(t))
    for t, p in procs.items():
        p.wait()
        log({"sweep_exit": sweep_spec(t)["id"], "code": p.returncode})
    res = {t: sweep_result(t) for t in {**SWEEP_LRS, **EXT_LRS}}
    ok = {t: r for t, r in res.items() if r and math.isfinite(r["val_nrmse_rollout"]) and r["val_nrmse_rollout"] <= FAIL_ABOVE}
    log({"sweep": res})
    best = min(ok, key=lambda t: ok[t]["val_nrmse_rollout"]) if ok else None
    if best in EXT_LRS:
        log({"sweep_winner_new": {"tag": best, "lr": EXT_LRS[best], **ok[best]},
             "note": "follow-up reruns at this lr are a later decision (not started)"})
    else:
        log({"sweep_winner_unchanged": best})
    log({"queue_finished": "sweep_ext"})


# ---------------------------------------------------------------- job B (one MPS process, sequential)
def cmd_job_b() -> None:
    sch = json.loads(SCHEDULE.read_text())
    cfg = pbd.load_cfg()
    est = {}
    for s in sch["jobB"]["queue"]:
        est.setdefault(s["pair"][1], s["est_s"])
    for q in sch["jobB"]["queue"]:
        spec = {k: v for k, v in q.items() if k not in ("est_s", "est_start", "est_end", "will_run")}
        if (pbd.OUT / spec["id"] / "DONE.json").exists():
            continue
        e = est[spec["pair"][1]]
        if not fits(e):
            log({"skipped_deadline": spec["id"], "est_s": round(e)})
            continue
        try:
            pbd.run_one(spec, cfg)
            est[spec["pair"][1]] = wall(json.loads((pbd.OUT / spec["id"] / "summary.json").read_text()))
        except Exception:
            log({"failed": spec["id"]})
            traceback.print_exc()
    log({"queue_finished": "jobB"})


# ---------------------------------------------------------------- records, figures, table (CPU only)
DETAIL = ROOT / "data" / "models" / "phase5_pp" / "D5_overnight_full.jsonl"   # > 1 MB, gitignored
LLM_SETTINGS = {
    "role": "phase 5 overnight training session (Claude Code subagent) wrote src/train/phase5_overnight.py and ran it; "
            "setup 4 starts from PyTorch default init (seed 0), approach 4 from the closed-form approach 3 net; "
            "no LLM-written weights in training",
    "model": "claude-opus-5-5", "effort": "not recorded", "max_tokens": "not recorded",
    "claude_code_version": "not recorded", "plan": "subscription", "tools": "enabled",
}
DEVICE_NOTE = ("torch threads 2; overnight: up to 4 MPS training processes at once (3 sweep runs + job B, later "
               "2 follow-ups + job B)")


def a_ids() -> list[str]:
    return [sweep_spec(t)["id"] for t in {**SWEEP_LRS, **EXT_LRS}] + [f"{s}_s4fix_N{n}" for s, n in FOLLOW]


def cmd_record() -> None:
    from src.eval.records import RUNS, append
    seen = {json.loads(x).get("run_id") for x in RUNS.read_text().splitlines()} if RUNS.exists() else set()
    drv = [json.loads(x) for x in (LOGS / "d5_driver.log").read_text().splitlines() if x.startswith("{")]
    chosen = next(x for x in drv if "chosen_lr" in x)
    cfg = ppt.load_cfg()
    for rid in a_ids():
        s = summary(rid)
        if s is None or rid in seen:
            continue
        rec = ppt.record_net(s, cfg)
        rec["llm_settings"] = {**LLM_SETTINGS, "date": s["finished"][:10]}
        tc = rec["training_cost"]
        tc["lr_sweep"] = ("S1 N = 100, 100,000 steps, lr {1e-3, 3e-3, 1e-2} (runs S1_s4lr*_N100, chosen "
                          f"{chosen['tag']} by validation rollout nRMSE); extension 3e-2, 1e-1 run 2026-12-08")
        tc["lr_sweep_runs_in_budget"] = "sweep runs are separate records; their cost is not added to the follow-ups"
        tc["device"] = tc["device"].split(",")[0] + ", " + DEVICE_NOTE
        if rid.startswith("S1_s4lr"):
            rec["note"] += "; LR sweep run" + (" (chosen lr: also the pp-setup4-fix-N100 point for S1)"
                                               if rid == chosen["S1_N100_reuses"] else "")
        rec["diffusion_kernel"] = s["kernel_info"]
        rec["provenance"].update(script="src/train/phase5_overnight.py (run_net of phase5_pp_train via "
                                        "phase5_setup4_check.run)", schedule=pbd.rel(SCHEDULE), detail=pbd.rel(DETAIL),
                                 log=f"results/phase5/logs/d5_{rid}.log")
        append(rec)
        with DETAIL.open("a") as fh:
            fh.write(json.dumps({"run_id": rid, "summary": s}) + "\n")
        print(json.dumps({"appended": rid, "val": s["val"]["nrmse_rollout"]}), flush=True)
    bcfg = pbd.load_cfg()
    for spec in b_specs():
        rid = spec["id"]
        p = pbd.OUT / rid / "summary.json"
        if rid in seen or not (pbd.OUT / rid / "DONE.json").exists():
            continue
        s = json.loads(p.read_text())
        rec = pbd.record_45(s, bcfg)
        rec["llm_settings"] = {**LLM_SETTINGS, "date": s["finished"][:10]}
        rec["training_cost"]["device"] = rec["training_cost"]["device"].split(",")[0] + ", " + DEVICE_NOTE
        rec["provenance"].update(script="src/train/phase5_overnight.py (run_one of phase5_budget_data)",
                                 schedule=pbd.rel(SCHEDULE), spec_source=pbd.rel(pbd.SCHEDULE),
                                 detail=pbd.rel(DETAIL), log="results/phase5/logs/c2_mps.log")
        append(rec)
        with DETAIL.open("a") as fh:
            fh.write(json.dumps({"run_id": rid, "summary": s}) + "\n")
        print(json.dumps({"appended": rid, "val": s["val"]["nrmse_rollout"]}), flush=True)


def ppval(rid: str):
    p = ppt.OUT / rid / "summary.json"
    return json.loads(p.read_text())["val"]["nrmse_rollout"] if p.exists() else None


def cmd_table() -> dict:
    t = {"sweep": {k: sweep_result(k) for k in {**SWEEP_LRS, **EXT_LRS}}, "setup4": {}, "C": {}}
    for system in ("S0", "S1", "S2"):
        for n in (1, 10, 100):
            fix = ppval(f"{system}_s4fix_N{n}") if not (system == "S1" and n == 100) else ppval("S1_s4lr1e-2_N100")
            t["setup4"][f"{system}_N{n}"] = {"old": ppval(f"{system}_s4_N{n}"), "fix": fix,
                                              "setup3": ppval(f"{system}_s3_N{n}"),
                                              "fno": ppval(f"{system}_s5fno_N{n}"), "unet": ppval(f"{system}_s5unet_N{n}")}
            if system == "S0":
                for k, m in (("old_C_a5", "a5"), ("fno", "a6fno"), ("unet", "a6unet")):
                    p = pbd.OUT / f"{m}_nu0.001_rho1.0_data-N{n}" / "summary.json"
                    t["setup4"][f"S0_N{n}"][k] = json.loads(p.read_text())["val"]["nrmse_rollout"] if p.exists() else None
            kp = ppt.OUT / (f"{system}_s4fix_N{n}" if not (system == "S1" and n == 100) else "S1_s4lr1e-2_N100") / "summary.json"
            if kp.exists():
                ki = json.loads(kp.read_text())["kernel_info"]
                t["setup4"][f"{system}_N{n}"]["kernel_offcentre_mean"] = ki["kernel_offcentre_mean"]
                t["setup4"][f"{system}_N{n}"]["r_true"] = ki["r_true"]
    for spec in b_specs():
        p = pbd.OUT / spec["id"] / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            t["C"][spec["id"]] = {"val": s["val"]["nrmse_rollout"], "selected_step": s["selected_step"],
                                  "wall_s": round(wall(s))}
    print(json.dumps(t, indent=1))
    return t


def cmd_plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = json.loads(json.dumps(cmd_table()))
    lrc = {"1e-3": 1, "3e-3": 10, "1e-2": 100}
    for theme, th in ppt.THEMES.items():
        plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                             "text.color": th["ink"], "axes.labelcolor": th["ink2"], "xtick.color": th["muted"],
                             "ytick.color": th["muted"], "axes.edgecolor": th["axis"]})
        fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
        fig.patch.set_facecolor(th["bg"])
        for ax in axs:
            ax.set_facecolor(th["bg"])
            ax.grid(True, color=th["grid"], lw=0.6)
            ax.set_axisbelow(True)
        ax = axs[0]
        for tag, c in lrc.items():
            s = summary(sweep_spec(tag)["id"])
            if s:
                ck = [(c_["step"], c_["val_nrmse_rollout"]) for c_ in s["checkpoints"]
                      if math.isfinite(c_["val_nrmse_rollout"]) and c_["val_nrmse_rollout"] < 10]
                ax.plot(*zip(*ck), color=th["N"][c], lw=2, label=f"lr {tag}")
        old = json.loads((ppt.OUT / "S1_s4_N100" / "summary.json").read_text())
        ck = [(c_["step"], c_["val_nrmse_rollout"]) for c_ in old["checkpoints"]
              if math.isfinite(c_["val_nrmse_rollout"]) and c_["val_nrmse_rollout"] < 10]
        ax.plot(*zip(*ck), color=th["muted"], lw=1.5, ls=(0, (4, 3)), label="old (lr 1e-3, readout x0.1)")
        ax.set(yscale="log", xlabel="training step", ylabel="validation rollout nRMSE (finite, < 10)",
               title="S1 setup 4 LR sweep, N = 100")
        ax.legend(frameon=False, fontsize=7, labelcolor=th["ink2"])
        for ax, system in zip(axs[1:], ("S0", "S1", "S2")):
            row = {n: t["setup4"][f"{system}_N{n}"] for n in (1, 10, 100)}
            series = [("fix", "setup 4, lr chosen on val", th["N"][100], "o", "-"),
                      ("old", "setup 4 old (D3)", th["muted"], "s", (0, (4, 3))),
                      ("old_C_a5", "C approach 5 (phase 1 arch)", th["muted"], "s", (0, (4, 3))),
                      ("setup3", "setup 3 (diffusion programmed)", th["N"][1], "^", "-"),
                      ("fno", "FNO", th["ink2"], "v", ":"), ("unet", "U-Net", th["ink2"], "D", ":")]
            for key, lab, col, mk, ls in series:
                pts = [(n, row[n][key]) for n in (1, 10, 100) if row[n].get(key) is not None
                       and math.isfinite(row[n][key])]
                if pts:
                    ax.plot(*zip(*pts), color=col, marker=mk, ls=ls, lw=1.8, ms=5, label=lab)
            ax.set(xscale="log", yscale="log", xlabel="training trajectories N", title=f"{system}: validation rollout")
            ax.legend(frameon=False, fontsize=7, labelcolor=th["ink2"])
        axs[0].title.set_color(th["ink"])
        fig.tight_layout()
        fig.savefig(ppt.FIGDIR / f"phase5_overnight_setup4_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)
        # C grid: approaches 4/5 val vs N for all four pairs (now complete)
        tb = pbd.table()
        fig, axs = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
        fig.patch.set_facecolor(th["bg"])
        for ax, pr in zip(axs, [tuple(p) for p in pbd.load_cfg()["pairs"]]):
            ax.set_facecolor(th["bg"])
            ax.grid(True, color=th["grid"], lw=0.6)
            for key, col, mk in (("4", th["N"][100], "o"), ("5", th["N"][1], "s"), ("FNO", th["ink2"], "v"),
                                 ("U-Net", th["muted"], "D")):
                pts = []
                for n in (1, 10, 100, 1000):
                    var = f"data-N{n}" if n < 1000 else ("v2-100k" if key in ("4", "5") else "phase1")
                    if (pr, key, n, var) in tb:
                        pts.append((n, tb[(pr, key, n, var)]))
                if pts:
                    lab = {"4": "approach 4", "5": "approach 5"}.get(key, f"6 {key}")
                    ax.plot(*zip(*pts), color=col, marker=mk, lw=1.8, ms=5, label=lab)
            ax.set(xscale="log", yscale="log", xlabel="training trajectories N", title=f"nu = {pr[0]:g}, rho = {pr[1]:g}")
        axs[0].set_ylabel("validation rollout nRMSE")
        axs[0].legend(frameon=False, fontsize=7, labelcolor=th["ink2"])
        fig.tight_layout()
        fig.savefig(ppt.FIGDIR / f"phase5_overnight_C_{theme}.png", dpi=150, facecolor=th["bg"])
        plt.close(fig)
    print("ok")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--kind", required=True, choices=["S0_s4", "S1_s4", "S2_s4", "rho1", "rho10"])
    t.add_argument("--out", required=True)
    sub.add_parser("schedule")
    sub.add_parser("run").add_argument("--spec", required=True)
    sub.add_parser("jobA")
    sub.add_parser("jobB")
    sub.add_parser("record")
    sub.add_parser("table")
    sub.add_parser("plot")
    sub.add_parser("sweepx").add_argument("--est_s", type=float, required=True)
    a = p.parse_args()
    if a.cmd == "time":
        cmd_time(a.kind, Path(a.out))
    elif a.cmd == "schedule":
        cmd_schedule()
    elif a.cmd == "run":
        cmd_run(json.loads(a.spec))
    elif a.cmd == "jobA":
        cmd_job_a()
    elif a.cmd == "record":
        cmd_record()
    elif a.cmd == "table":
        cmd_table()
    elif a.cmd == "plot":
        cmd_plot()
    elif a.cmd == "sweepx":
        cmd_sweep_ext(a.est_s)
    else:
        cmd_job_b()


if __name__ == "__main__":
    main()
