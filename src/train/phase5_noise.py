"""Phase 5 F: half-known physics with noisy training data (brief: briefs/phase5_F_noise.md).

Setups 2 and 3 of D3 (src/train/phase5_pp_train.py, imported: same written networks, recipe, subsets, selection),
systems S0, S1, S2, N = 1, 10, 100, trained on noisy data: additive Gaussian noise, absolute sigma in {0.01, 0.03, 0.1},
i.i.d. per grid point and stored time level (initial states included), drawn once per (system, sigma) from a fixed seed
for the whole training split (the nested N-subsets share it) and, from a separate child stream, for the validation split.
No clipping. Selection uses the noisy validation split; the selected checkpoint is also evaluated on the clean
validation split (val_clean). sigma = 0 is D3 (not rerun). Validation only; the test split is never opened
(ppt.load_split refuses it); test data are never noised.

Usage (repo root):
  scripts/run_limited.sh uv run python -m src.train.phase5_noise time          # 4 concurrent MPS timing workers
  uv run python -m src.train.phase5_noise schedule --deadline 2026-12-10T11:55  # results/phase5/schedule_noise.json
  nohup scripts/run_limited.sh uv run python -m src.train.phase5_noise queue --deadline ISO >> results/phase5/logs/f_driver.log 2>&1 &
The queue skips runs with DONE.json, starts a run only if now + its estimate <= deadline, at most 4 processes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from src.train import phase5_budget_data as pbd
from src.train import phase5_pp_train as ppt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "models" / "phase5_noise"
LOGS = ROOT / "results" / "phase5" / "logs"
SCHEDULE = ROOT / "results" / "phase5" / "schedule_noise.json"
TIMING = LOGS / "f_timing.json"
SIGMAS_W1 = (0.1, 0.03, 0.01)              # window 1 grid (10 runs finished: S0, 0.1 all N, 0.03 N = 1, 10)
SIGMAS = (0.01, 0.001, 0.0001)             # window 2 grid (brief addendum 2026-12-10): decades, descending
NS = (1, 10, 100)
SETUPS = (2, 3)
SETUPS_OF = {"S0": (2,), "S1": (2, 3), "S2": (2, 3)}   # S0: known term linear, setups 2 and 3 coincide
SYSTEMS = ("S0", "S1", "S2")
NOISE_SEED = 20261210
SLOTS = 4
SLOWDOWN = 1.25                            # safety factor on the concurrent step timing (as E)
STARTUP_S = 45                             # process start, data load, noise draw, final evaluations
MARGIN = 1.1                               # on measured wall-clock of finished runs
ALIVE_S = 1200                             # a run dir/log touched this recently without DONE counts as running elsewhere
_clean_load = ppt.load_split


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def log(obj) -> None:
    print(json.dumps({**obj, "time": now()}), flush=True)


def noise_seed(system: str, sigma: float, rep: int = 0) -> list[int]:
    """Rep 0 = the original tuple (existing runs unchanged); repeats extend it by rep (Addendum 3)."""
    return [NOISE_SEED, SYSTEMS.index(system), int(round(sigma * 10000))] + ([rep] if rep else [])


def noise(system: str, sigma: float, split: str, shape: tuple, rep: int = 0) -> np.ndarray:
    """Fixed draw per (system, sigma, rep): child 0 of the seed sequence for train, child 1 for val."""
    ss = np.random.SeedSequence(noise_seed(system, sigma, rep))
    child = ss.spawn(2)[{"train": 0, "val": 1}[split]]
    return (sigma * np.random.default_rng(child).standard_normal(shape, dtype=np.float32)).astype(np.float32)


def noisy_loader(sigma: float, rep: int = 0):
    def load(system: str, split: str) -> np.ndarray:
        u = _clean_load(system, split)                 # refuses test
        return u + noise(system, sigma, split, u.shape, rep)
    return load


def sig(sigma: float) -> str:
    return f"{sigma:g}"


def spec_of(system: str, setup: int, sigma: float, n: int) -> dict:
    return {"id": f"{system}_s{setup}_noise{sig(sigma)}_N{n}", "system": system, "setup": setup, "approach": 4,
            "variant": f"pp-setup{setup}-noise{sig(sigma)}-N{n}", "n_train": n, "sigma": sigma,
            "steps": ppt.load_cfg()["steps"], "lr": ppt.LR, "readout_lr_factor": ppt.FACTOR[setup]}


def done(rid: str) -> bool:
    return (OUT / rid / "DONE.json").exists()


# ---------------------------------------------------------------- one run (subprocess)
def cmd_run(spec: dict, smoke_steps: int | None = None) -> None:
    import torch
    from src.train import posttrain_fisher_kpp as v1
    cfg = ppt.load_cfg()
    out = OUT
    if smoke_steps:
        out = OUT / "_smoke"
        spec = {**spec, "steps": smoke_steps}
        cfg = {**cfg, "steps": smoke_steps, "eval_every": smoke_steps // 2, "save_every": smoke_steps // 2}
        ppt.load_cfg = lambda: cfg                          # phase5_ude.run reads steps from ppt.load_cfg()
    d = out / spec["id"]
    if (d / "DONE.json").exists():
        return
    try:
        t0 = time.perf_counter()
        log({"start": spec["id"]})
        dev = v1.device()
        if "model" in spec:                                 # UDE baselines (phase5_ude), Addendum 2
            from src.train import phase5_ude as ude
            ude.OUT = out
            ude.load_split = noisy_loader(spec["sigma"])
            s = ude.run(spec, dev)
            net = ude.make_model(spec["model"], spec["system"])
        else:
            rep = spec.get("rep", 0)
            if rep:                                         # Addendum 3: batch-order seed changes with the repeat
                from src.train import posttrain_fisher_kpp_v2 as v2
                c2 = v2.load_cfg()
                v2.load_cfg = lambda: {**c2, "seed_batch": c2["seed_batch"] + REP_BATCH_STRIDE * rep}
            ppt.OUT = out
            ppt.load_split = noisy_loader(spec["sigma"], rep)
            s = ppt.run_net(spec, cfg)
            net = ppt.build(spec["system"], spec["setup"])
        net.load_state_dict(torch.load(ROOT / s["weights"], map_location="cpu"))
        s["val_clean"] = v1.evaluate(net, _clean_load(spec["system"], "val"), dev)
        s.update(sigma=spec["sigma"], noise={
            "kind": "additive Gaussian, absolute sigma, i.i.d. per grid point and stored time level, no clipping",
            "seed": noise_seed(spec["system"], spec["sigma"], spec.get("rep", 0)), "rep": spec.get("rep", 0),
            "streams": "SeedSequence(seed).spawn(2): child 0 whole training split (subsets share it), child 1 validation",
            "applied_to": "training subset (incl. initial states) and validation split (selection); val_clean = "
                          "selected checkpoint on the clean validation split; test never noised or opened"})
        s["wall_script_s_last_session"] = time.perf_counter() - t0
        pbd.atomic_json(d / "summary.json", s)
        pbd.atomic_json(d / "DONE.json", {"id": spec["id"], "finished": now(), "val_nrmse_rollout": s["val"]["nrmse_rollout"],
                                          "val_clean_nrmse_rollout": s["val_clean"]["nrmse_rollout"]})
        if (d / "ckpt.pt").exists():
            (d / "ckpt.pt").unlink()
        log({"done": spec["id"], "val_rollout": s["val"]["nrmse_rollout"],
             "val_clean_rollout": s["val_clean"]["nrmse_rollout"], "selected_step": s["selected_step"],
             "wall_s": round(s["wall_script_s_last_session"])})
    except Exception:
        log({"failed": spec["id"]})
        traceback.print_exc()
        sys.exit(1)


# ---------------------------------------------------------------- timing (4 concurrent workers)
COMBOS = [(s, k) for s in SYSTEMS for k in SETUPS]


def cmd_time_worker(k: int, n: int, out: Path) -> None:
    import torch
    from src.train import posttrain_fisher_kpp as v1
    from src.train import posttrain_fisher_kpp_v2 as v2
    torch.set_num_threads(2)
    cfg, c2, dev = ppt.load_cfg(), v2.load_cfg(), v1.device()
    res = {}
    for system, setup in COMBOS[k % len(COMBOS):] + COMBOS[:k % len(COMBOS)]:
        u = torch.as_tensor(_clean_load(system, "train")[ppt.subset(system, 100, cfg["subset_seed"])], device=dev)
        u_val = _clean_load(system, "val")
        u_val_t, ref = torch.as_tensor(u_val, device=dev), u_val[:, 1:].astype(np.float64)
        net = ppt.build(system, setup).to(dev).train()
        opt, sched = ppt.make_opt(net, ppt.LR, ppt.FACTOR[setup], 10**6)
        ii, tt = v1.batch_indices(100, n + 3, c2["batch_size"], 0)
        ii, tt = torch.as_tensor(ii, device=dev), torch.as_tensor(tt, device=dev)
        row = {}
        for m in (1, 5, 20):
            ts = []
            for r in range(n + 3):
                v1.sync(dev)
                t0 = time.perf_counter()
                ppt.train_step(net, opt, sched, u, ii[r], tt[r], m)
                v1.sync(dev)
                ts.append(time.perf_counter() - t0)
            row[f"m{m}"] = float(np.median(ts[3:]))
        ts = []
        for _ in range(3):
            v1.sync(dev)
            t0 = time.perf_counter()
            v2.val_rollout(net.eval(), u_val_t, ref)
            ts.append(time.perf_counter() - t0)
        net.train()
        row["val_eval"] = float(np.median(ts))
        res[f"{system}_s{setup}"] = row
    out.write_text(json.dumps(res))


def cmd_time(n: int) -> None:
    files = [LOGS / f"f_timing_worker{k}.json" for k in range(SLOTS)]
    ps = [subprocess.Popen([sys.executable, "-m", "src.train.phase5_noise", "time_worker", "--k", str(k), "--n", str(n),
                            "--out", str(f)], cwd=ROOT) for k, f in enumerate(files)]
    assert all(p.wait() == 0 for p in ps)
    per = [json.loads(f.read_text()) for f in files]
    tm = {}
    for key in per[0]:
        row = {q: float(np.median([w[key][q] for w in per])) for q in per[0][key]}
        row["s_per_100k_train"] = 1e5 * (0.2 * row["m1"] + 0.3 * row["m5"] + 0.5 * row["m20"])
        row["est_s_run"] = SLOWDOWN * (row["s_per_100k_train"] + 101 * row["val_eval"]) + STARTUP_S
        tm[key] = row
    for f in files:
        f.unlink()
    pbd.atomic_json(TIMING, {"measured": now(), "device": "mps", "concurrent_processes": SLOTS, "n_reps": n,
                             "torch_threads_per_process": 2, "timing": tm})
    print(json.dumps({k: round(v["est_s_run"]) for k, v in tm.items()}))


# ---------------------------------------------------------------- schedule and queue
def ordered_specs(est: dict) -> list[dict]:
    """Shortest systems first (by estimate), then sigma descending, then N; setups 2 and 3 adjacent."""
    systems = sorted(SYSTEMS, key=lambda s: sum(est[f"{s}_s{k}"] for k in SETUPS))
    return [spec_of(s, k, sg, n) for s in systems for sg in SIGMAS for n in NS for k in SETUPS_OF[s]]


def simulate(specs: list[dict], est: dict, t0: dt.datetime, deadline: dt.datetime | None) -> list[dict]:
    free, out = [t0] * SLOTS, []
    for s in specs:
        i = min(range(SLOTS), key=lambda j: free[j])
        e = est[key_of(s)]
        end = free[i] + dt.timedelta(seconds=e)
        ok = deadline is None or end <= deadline
        out.append({"id": s["id"], "est_s": round(e), "est_start": free[i].isoformat(timespec="minutes"),
                    "est_end": end.isoformat(timespec="minutes"), "will_run": ok})
        if ok:
            free[i] = end
    return out


def cmd_schedule(deadline: str) -> None:
    tm = json.loads(TIMING.read_text())
    est = {k: v["est_s_run"] for k, v in tm["timing"].items()}
    specs = ordered_specs(est)
    t0 = dt.datetime.now()
    w1 = simulate(specs, est, t0, dt.datetime.fromisoformat(deadline))
    rest = [s for s, p in zip(specs, w1) if not p["will_run"]]
    w2 = simulate(rest, est, t0, None)
    w2_h = (max(dt.datetime.fromisoformat(p["est_end"]) for p in w2) - t0).total_seconds() / 3600 if w2 else 0.0
    sch = {"created": now(), "brief": "briefs/phase5_F_noise.md", "slots": SLOTS, "torch_threads_per_process": 2,
           "rule": f"a run starts only if now + its estimate <= --deadline; estimate = {SLOWDOWN} x (measured concurrent "
                   f"step time, 0.2 m1 + 0.3 m5 + 0.5 m20, x 100,000 + 101 validation evals) + {STARTUP_S} s; once runs "
                   f"finish, {MARGIN} x the max measured wall-clock of finished runs of the same (system, setup), and "
                   "unmeasured (system, setup) scaled by the largest measured/estimated ratio",
           "order": "systems by estimated duration (shortest first), then sigma 0.1, 0.03, 0.01, then N = 1, 10, 100; "
                    "setups 2 and 3 of the same (system, sigma, N) adjacent",
           "timing": tm, "est_s_per_run": {k: round(v) for k, v in est.items()},
           "specs": specs, "window1": {"deadline": deadline, "plan": w1,
                                      "n_runs": sum(p["will_run"] for p in w1),
                                      "est_end": max((p["est_end"] for p in w1 if p["will_run"]), default=None)},
           "window2": {"n_runs": len(rest), "est_total_h_4_parallel": round(w2_h, 2),
                       "ids": [s["id"] for s in rest]},
           "launch": "nohup scripts/run_limited.sh uv run python -m src.train.phase5_noise queue --deadline ISO "
                     ">> results/phase5/logs/f_driver.log 2>&1 &"}
    pbd.atomic_json(SCHEDULE, sch)
    print(json.dumps({"est_s": sch["est_s_per_run"], "window1": {k: v for k, v in sch["window1"].items() if k != "plan"},
                      "window2": {k: v for k, v in sch["window2"].items() if k != "ids"}}))


def cmd_schedule2() -> None:
    """Window 2 (addendum): new grid, estimates from measured window-1 wall-clock (estimates())."""
    sch = json.loads(SCHEDULE.read_text())
    base = {k: float(v) for k, v in sch["est_s_per_run"].items()}
    if "window1_specs" not in sch:
        sch["window1_specs"] = sch["specs"]
    est, info = estimates(base)
    specs = ordered_specs(est)
    todo = [s for s in specs if not done(s["id"])]
    plan = simulate(todo, est, dt.datetime.now(), None)
    h = max((dt.datetime.fromisoformat(p["est_end"]) - dt.datetime.now()).total_seconds() for p in plan) / 3600
    sch.update(updated=now(), specs=specs, order="systems by estimated duration (S0, S2, S1), then sigma 0.01, 0.001, "
               "0.0001, then N = 1, 10, 100; setups 2 and 3 adjacent (S0 setup 2 only)")
    sch["window2"] = {"grid": "sigma in {1e-2, 1e-3, 1e-4}, N = 1, 10, 100; S1/S2 setups 2 and 3, S0 setup 2 "
                              "(brief addendum 2026-12-10)", "n_runs": len(todo),
                      "est_s_per_run": {k: round(v) for k, v in est.items()},
                      "estimate_rule": f"{MARGIN} x max measured window-1 wall-clock (4 concurrent) per (system, setup); "
                                       "S1/S2 = timing estimate x largest measured/estimated ratio",
                      "measured_window1_s": {k: round(v) for k, v in info["measured"].items()},
                      "ratio": round(info["ratio"], 3), "est_total_h_4_parallel": round(h, 2), "plan": plan,
                      "dropped_from_window1_grid": "S0 setup 3 at 0.01/0.03, S0 sigma 0.03 N = 100, S1/S2 at 0.03/0.1"}
    pbd.atomic_json(SCHEDULE, sch)
    for p in plan:
        print(p["id"], p["est_s"], p["est_end"])
    print(json.dumps({"n_runs": len(todo), "est_total_h_4_parallel": round(h, 2)}))


# ---------------------------------------------------------------- Addendum 2: extra queue after window 2
UDE_VARIANTS = ("ude-unknown", "sitl", "ude-full")
EXTRA_SYSTEMS = ("S0", "S2", "S1")             # shortest first


def ude_spec(variant: str, system: str, sigma: float, n: int, lr: float) -> dict:
    return {"id": f"{system}_{variant}-noise{sig(sigma)}-N{n}", "variant": f"{variant}-noise{sig(sigma)}-N{n}",
            "model": variant, "system": system, "n_train": n, "lr": lr, "sweep": False, "sigma": sigma}


def extra_specs() -> list[dict]:
    from src.train import phase5_ude as ude
    lrs = {v: ude.chosen_lr(v)[0] for v in UDE_VARIANTS}             # E validation winners
    knee = lambda ns: [{**spec_of(s, k, 0.003, n), "priority": None} for s in EXTRA_SYSTEMS for n in ns
                       for k in SETUPS_OF[s]]
    udes = lambda sgs: [ude_spec(v, s, sg, n, lrs[v]) for sg in sgs for s in ("S2", "S1") for n in (10, 100)
                        for v in UDE_VARIANTS]
    groups = [knee((10, 100)), udes((0.01, 0.001)), knee((1,)), udes((0.003, 0.0001))]
    return [{**s, "priority": p + 1} for p, g in enumerate(groups) for s in g]


def extra_base() -> dict:
    """pp keys: window-1 timing estimates; UDE variants: max measured wall-clock of the E runs on S1/S2 (4 concurrent
    MPS processes, same recipe and data shapes)."""
    from src.train import phase5_ude as ude
    sch = json.loads(SCHEDULE.read_text())
    base = {k: float(v) for k, v in sch["est_s_per_run"].items()}
    for v in UDE_VARIANTS:
        ws = [json.loads(f.read_text()) for f in ude.OUT.glob(f"S[12]_{v}-*/summary.json")]
        base[v] = max(w["wall_script_s_last_session"] for w in ws)
    return base


def cmd_schedule_extra(deadline: str, timing: str | None) -> None:
    sch = json.loads(SCHEDULE.read_text())
    base = extra_base()
    est, info = estimates(base)
    for v in UDE_VARIANTS:
        est[v] = MARGIN * base[v] if v not in info["measured"] else est[v]
    now_ = dt.datetime.now()
    w2_left = [s for s in sch["specs"] if not done(s["id"])]
    w2 = simulate(w2_left, est, now_, None)
    w2_end = max((dt.datetime.fromisoformat(p["est_end"]) for p in w2), default=now_)
    specs = extra_specs()
    plan = simulate(specs, est, w2_end, dt.datetime.fromisoformat(deadline))
    sch["extra"] = {
        "brief": "briefs/phase5_F_noise.md, Addendum 2", "created": now(), "deadline": deadline,
        "after": "window-2 driver exits (--after-pid)", "est_window2_end": w2_end.isoformat(timespec="minutes"),
        "est_s_per_run": {k: round(v) for k, v in est.items()},
        "estimate_rule": f"pp: as window 2 (measured wall-clock x {MARGIN}); UDE: {MARGIN} x max measured E wall-clock "
                         "on S1/S2 (4 concurrent MPS), replaced by measured noise-UDE runs as they finish",
        "ude_timing_brief": json.loads(Path(timing).read_text()) if timing else None,
        "priority": "1 knee sigma 3e-3 N = 10, 100; 2 UDE sigma 1e-2, 1e-3 N = 10, 100; 3 knee N = 1; "
                    "4 UDE sigma 3e-3, 1e-4",
        "specs": specs, "plan": plan, "n_runs": len(specs), "n_expected": sum(p["will_run"] for p in plan),
        "est_end": max((p["est_end"] for p in plan if p["will_run"]), default=None),
        "expected_dropped": [p["id"] for p in plan if not p["will_run"]],
        "launch": "nohup scripts/run_limited.sh uv run python -m src.train.phase5_noise queue_extra --deadline "
                  f"{deadline} --after-pid PID >> results/phase5/logs/f_driver.log 2>&1 &"}
    pbd.atomic_json(SCHEDULE, sch)
    for s, p in zip(specs, plan):
        print(s["priority"], p["id"], p["est_s"], p["est_start"], p["est_end"], p["will_run"])
    print(json.dumps({k: sch["extra"][k] for k in ("est_window2_end", "n_runs", "n_expected", "est_end")}))


def cmd_queue_extra(deadline: str, after_pid: int | None) -> None:
    import os
    if after_pid:
        log({"extra_waiting_for_pid": after_pid})
        while True:
            try:
                os.kill(after_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(30)
    ex = json.loads(SCHEDULE.read_text())["extra"]
    run_queue(ex["specs"], dt.datetime.fromisoformat(deadline), "phase5_noise_extra", extra_base())


# ---------------------------------------------------------------- Addendum 3: repeats (rep 1, 2) for error bars
REP_BATCH_STRIDE = 100                     # seed_batch = 1 + 100 rep (rep 0 = 1, the existing runs)


def rep_specs() -> list[dict]:
    out = []
    for system in ("S2", "S1"):
        for sigma in (0.01, 0.001):
            for r in (1, 2):
                for k in (2, 3):
                    sp = spec_of(system, k, sigma, 10)
                    out.append({**sp, "id": sp["id"] + f"_rep{r}", "variant": sp["variant"] + f"-rep{r}", "rep": r})
    return out


def cmd_schedule_rep(deadline: str) -> None:
    sch = json.loads(SCHEDULE.read_text())
    base = {k: float(v) for k, v in sch["est_s_per_run"].items()}
    est, info = estimates(base)
    specs = rep_specs()
    plan = simulate([s for s in specs if not done(s["id"])], est, dt.datetime.now(), dt.datetime.fromisoformat(deadline))
    sch["repeats"] = {
        "brief": "briefs/phase5_F_noise.md, Addendum 3", "created": now(), "deadline": deadline,
        "seeds": "noise SeedSequence([20261210, system, sigma*1e4, rep]) (rep 0 = original tuple); seed_batch = 1 + "
                 f"{REP_BATCH_STRIDE} rep; subset, written start and recipe unchanged",
        "est_s_per_run": {k: round(v) for k, v in est.items() if k.startswith("S")}, "measured": info["measured"],
        "specs": specs, "plan": plan, "n_expected": sum(p["will_run"] for p in plan),
        "est_end": max((p["est_end"] for p in plan if p["will_run"]), default=None),
        "expected_dropped": [p["id"] for p in plan if not p["will_run"]],
        "launch": f"nohup scripts/run_limited.sh uv run python -m src.train.phase5_noise queue_rep --deadline {deadline} "
                  ">> results/phase5/logs/f_driver.log 2>&1 &"}
    pbd.atomic_json(SCHEDULE, sch)
    for p in plan:
        print(p["id"], p["est_s"], p["est_start"], p["est_end"], p["will_run"])
    print(json.dumps({k: sch["repeats"][k] for k in ("n_expected", "est_end", "expected_dropped")}))


def cmd_queue_rep(deadline: str) -> None:
    sch = json.loads(SCHEDULE.read_text())
    run_queue(sch["repeats"]["specs"], dt.datetime.fromisoformat(deadline), "phase5_noise_rep",
              {k: float(v) for k, v in sch["est_s_per_run"].items()})


def spawn(spec: dict) -> subprocess.Popen:
    LOGS.mkdir(parents=True, exist_ok=True)
    fh = (LOGS / f"f_{spec['id']}.log").open("a")
    return subprocess.Popen([sys.executable, "-m", "src.train.phase5_noise", "run", "--spec", json.dumps(spec)],
                            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)


def key_of(s: dict) -> str:
    return s["model"] if "model" in s else f"{s['system']}_s{s['setup']}"


def last_touch(rid: str) -> float:
    paths = [OUT / rid, OUT / rid / "ckpt.pt", LOGS / f"f_{rid}.log"]
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def estimates(base: dict) -> tuple[dict, dict]:
    """Measured wall-clock of finished runs (x MARGIN) per (system, setup); unmeasured keys: timing estimate x the
    largest measured/estimated ratio seen (1 if nothing finished yet)."""
    meas: dict[str, float] = {}
    for f in OUT.glob("*/summary.json"):
        s = json.loads(f.read_text())
        key = key_of(s)
        meas[key] = max(meas.get(key, 0.0), s["wall_script_s_last_session"])
    ratio = max((m / base[k] for k, m in meas.items() if k.startswith("S") and k in base), default=1.0)
    # UDE keys (no "S" prefix) have a measured E wall-clock as base: margin, not the timing ratio
    return ({k: MARGIN * meas[k] if k in meas else (ratio * base[k] if k.startswith("S") else MARGIN * base[k])
             for k in base}, {"ratio": ratio, "measured": meas})


def cmd_queue(deadline: str) -> None:
    sch = json.loads(SCHEDULE.read_text())
    run_queue(sch["specs"], dt.datetime.fromisoformat(deadline), "phase5_noise", dict(sch["est_s_per_run"]))


def run_queue(specs: list[dict], stop: dt.datetime, name: str, base: dict) -> None:
    deadline = stop.isoformat()
    est, info = estimates(base)
    todo = [s for s in specs if not done(s["id"])]
    running: dict[str, tuple] = {}
    for spec in list(todo):                               # runs still alive from a previous driver: occupy a slot
        if (OUT / spec["id"]).exists() and time.time() - last_touch(spec["id"]) < ALIVE_S:
            todo.remove(spec)
            running[spec["id"]] = (None, spec)
    log({"queue_start": len(todo), "slots": SLOTS, "deadline": deadline, "running_elsewhere": [*running],
         "est_s": {k: round(v) for k, v in est.items()}, **info})
    while todo or running:
        changed = False
        for rid, (p, spec) in list(running.items()):
            if p is None:
                if not done(rid) and time.time() - last_touch(rid) < ALIVE_S:
                    continue
            elif p.poll() is None:
                continue
            del running[rid]
            ok = done(rid)
            s = json.loads((OUT / rid / "summary.json").read_text()) if ok else None
            log({"exit": rid, "code": None if p is None else p.returncode, "val_rollout": s and s["val"]["nrmse_rollout"]})
            changed = True
        if changed:
            est, info = estimates(base)
            log({"est_s": {k: round(v) for k, v in est.items()}, "ratio": round(info["ratio"], 3)})
        while todo and len(running) < SLOTS:
            spec = todo.pop(0)
            e = est[key_of(spec)]
            if dt.datetime.now() + dt.timedelta(seconds=e) > stop:
                log({"skipped_deadline": spec["id"], "est_s": round(e)})
                continue
            log({"start": spec["id"], "est_s": round(e)})
            running[spec["id"]] = (spawn(spec), spec)
        time.sleep(15)
    log({"queue_finished": name, "done": sum(done(s["id"]) for s in specs), "of": len(specs)})


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    r.add_argument("--smoke", type=int, default=None)
    sub.add_parser("time").add_argument("--n", type=int, default=15)
    w = sub.add_parser("time_worker")
    w.add_argument("--k", type=int, required=True)
    w.add_argument("--n", type=int, required=True)
    w.add_argument("--out", required=True)
    sub.add_parser("schedule").add_argument("--deadline", required=True)
    sub.add_parser("queue").add_argument("--deadline", required=True)
    sub.add_parser("schedule2")
    e = sub.add_parser("schedule_extra")
    e.add_argument("--deadline", required=True)
    e.add_argument("--timing", default=None)
    q = sub.add_parser("queue_extra")
    q.add_argument("--deadline", required=True)
    q.add_argument("--after-pid", type=int, default=None)
    sub.add_parser("schedule_rep").add_argument("--deadline", required=True)
    sub.add_parser("queue_rep").add_argument("--deadline", required=True)
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run(json.loads(a.spec), a.smoke)
    elif a.cmd == "time":
        cmd_time(a.n)
    elif a.cmd == "time_worker":
        cmd_time_worker(a.k, a.n, Path(a.out))
    elif a.cmd == "schedule":
        cmd_schedule(a.deadline)
    elif a.cmd == "schedule2":
        cmd_schedule2()
    elif a.cmd == "schedule_extra":
        cmd_schedule_extra(a.deadline, a.timing)
    elif a.cmd == "queue_extra":
        cmd_queue_extra(a.deadline, a.after_pid)
    elif a.cmd == "schedule_rep":
        cmd_schedule_rep(a.deadline)
    elif a.cmd == "queue_rep":
        cmd_queue_rep(a.deadline)
    else:
        cmd_queue(a.deadline)


if __name__ == "__main__":
    main()
