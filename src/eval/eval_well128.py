"""Phase 4: one-time evaluation on The Well's gray_scott_reaction_diffusion split at 128 x 128 (briefs/phase4_eval_well128.md).

Models (each uses only the last of The Well's 4 input snapshots):
  persistence  copy the last input snapshot (reported as "approach": 0, not a numbered approach)
  1a           explicit Euler, 5-point Laplacian, dx = 2/128, dt = 1, 10 sub-steps per snapshot, NumPy float64
               (src.eval.well_data_check.euler_snapshot, the same function as the valid data check)
  3            the 128 x 128 weight-space programmed network (src.build.well128_wsp.make_net), float32 on MPS, looped
               10 times per snapshot. The forward pass is executed with src.train.hinge_mps.fused_step, which runs the
               network's own layers with its own parameter tensors in fused Metal kernels (no hidden activations are
               materialised); it equals net(x) up to float32 summation order. The plain module is 10x slower at
               128 x 128 (memory-bound); fused vs plain is checked on every regime ("fused_check").

Metrics: The Well's VRMSE (src.eval.well_data_check.well_vrmse_fields: per field, ddof = 1, eps = 1e-7, physical
units), mean over fields. One step: The Well's windows, targets at snapshots 4..1000 (997 per trajectory), all
trajectories, pooled over the six regimes; also t <= 1000 (targets 4..100) and without eps-dominated windows
(var(target) < 1e-5 in A or B). Rollouts from t = 0 (snapshot 0) over 100 snapshots: 30-snapshot means, windows
1-5 / 6-12 / 13-30, vrmse_horizon (mean VRMSE > 1), stable_horizon (mean nRMSE > 0.1), stability at 100 snapshots
(finite, range, hinge-box excursion for 3).

Usage (through scripts/run_limited.sh):
  uv run python -m src.eval.eval_well128 run --split valid [--a3-stride 10]   -> results/phase4/val_dry.json
  uv run python -m src.eval.eval_well128 run --split test                     -> results/phase4/eval_well128_test.json
  uv run python -m src.eval.eval_well128 report                               -> records, summary, figures
The test split is evaluated once: results/phase4/TEST_EVALUATED.json is written before the first test window and
any later 'run --split test' refuses (--resume continues an interrupted run, skipping finished regimes).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from src.build import well128_wsp as w128
from src.eval import well_data_check as wdc

ROOT = Path(__file__).resolve().parents[2]
WELL = ROOT / "data" / "the_well" / "gray_scott_reaction_diffusion"
OUT = ROOT / "results" / "phase4"
PRED = ROOT / "data" / "eval_phase4"
MARKER = OUT / "TEST_EVALUATED.json"
REGIMES = wdc.REGIMES
N_IN, SUB, N = wdc.N_IN, wdc.SUBSTEPS, wdc.N
N_ROLL, ROLL = 100, 30
VAR_EPS_DOM = 1e-5                     # eps-dominated window: var(target) < 100 eps in A or B
BOX = w128.BOX
MODELS = ("persistence", "1a", "3")
CHUNK = 64
SAVE_SNAPS = list(range(1, ROLL + 1)) + [50, 100]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def regime_path(split: str, regime: str) -> Path:
    f, k = REGIMES[regime]
    fs = {0.03: "0.03"}.get(f, f"{f:g}")
    return WELL / split / f"gray_scott_reaction_diffusion_{regime}_F_{fs}_k_{k:g}.hdf5"


def check_sha(split: str) -> dict:
    sums = dict(reversed(l.split()) for l in (WELL / split / "SHA256SUMS").read_text().splitlines() if l.strip())
    out = {}
    for regime in REGIMES:
        p = regime_path(split, regime)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for c in iter(lambda: fh.read(1 << 24), b""):
                h.update(c)
        out[p.name] = h.hexdigest() == sums[p.name]
    if not all(out.values()):
        raise SystemExit(f"sha256 mismatch: {out}")
    return out


def nrmse_win(p, t):
    return np.sqrt(np.mean((p - t) ** 2, axis=(-3, -2, -1)) / np.mean(t ** 2, axis=(-3, -2, -1)))


class Net3:
    """Approach 3 on MPS, float32, fused forward; tracks range and hinge-box excursions at every sub-step."""

    def __init__(self, f, k):
        from src.train.hinge_mps import fused_step
        self.net = w128.make_net(f, k, dtype=torch.float64).float().to("mps").eval()
        self.fs = fused_step

    @torch.no_grad()
    def snapshot(self, x: np.ndarray, track: dict | None = None) -> np.ndarray:
        z = torch.as_tensor(np.asarray(x, np.float32), device="mps")
        for _ in range(SUB):
            z = self.fs(self.net, z)
            if track is not None:
                mn = z.amin(dim=(0, 2, 3)).cpu().numpy(); mx = z.amax(dim=(0, 2, 3)).cpu().numpy()
                track["min"] = np.minimum(track["min"], mn); track["max"] = np.maximum(track["max"], mx)
                out = ((z[:, 0] < BOX[0][0]) | (z[:, 0] > BOX[0][1]) | (z[:, 1] < BOX[1][0]) | (z[:, 1] > BOX[1][1]))
                track["n_out"] += int(out.sum()); track["finite"] &= bool(torch.isfinite(z).all())
        return z.cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def fused_check(self, x: np.ndarray) -> dict:
        z = torch.as_tensor(np.asarray(x, np.float32), device="mps")
        a, b = z, z
        res = {}
        for s in range(1, SUB + 1):
            a, b = self.net(a), self.fs(self.net, b)
            if s in (1, SUB):
                res[f"max_abs_diff_{s}_substeps"] = float((a - b).abs().max())
        return res


def new_track():
    return {"min": np.full(2, np.inf), "max": np.full(2, -np.inf), "n_out": 0, "finite": True}


def eval_regime(split: str, regime: str, a3_stride: int, save: bool) -> dict:
    f, k = REGIMES[regime]
    net = Net3(f, k)
    one = {m: [] for m in MODELS}; nr = {m: [] for m in MODELS}
    var_t, d3_1a, a3_idx = [], [], None
    tr_one = new_track()
    roll_x0, roll_tg = [], []
    t0 = time.perf_counter()
    with h5py.File(regime_path(split, regime), "r") as h:
        nt = h["t0_fields/A"].shape[0]
        for i in range(nt):
            x = wdc.load_traj(h, i)                                  # (1001, 2, n, n) float32
            x64 = x.astype(np.float64)
            inp, tgt = x64[N_IN - 1:-1], x64[N_IN:]                  # 997 windows, targets 4..1000
            var_t.append(np.var(tgt, axis=(-2, -1), ddof=1))
            one["persistence"].append(wdc.well_vrmse_fields(inp, tgt)); nr["persistence"].append(nrmse_win(inp, tgt))
            p1 = np.concatenate([wdc.euler_snapshot(inp[s:s + 250], f, k) for s in range(0, len(inp), 250)])
            one["1a"].append(wdc.well_vrmse_fields(p1, tgt)); nr["1a"].append(nrmse_win(p1, tgt))
            a3_idx = np.arange(0, len(inp), a3_stride)
            p3 = np.concatenate([net.snapshot(x[N_IN - 1:-1][a3_idx[s:s + CHUNK]], tr_one)
                                 for s in range(0, len(a3_idx), CHUNK)])
            one["3"].append(wdc.well_vrmse_fields(p3, tgt[a3_idx])); nr["3"].append(nrmse_win(p3, tgt[a3_idx]))
            d3_1a.append(np.abs(p3 - p1[a3_idx]).max(axis=(-3, -2, -1)))
            roll_x0.append(x[0]); roll_tg.append(x[1:N_ROLL + 1])
            if i == 0:
                fused = net.fused_check(x[[N_IN - 1, 500]])
            log(f"{split} {regime} traj {i:2d}: persist {one['persistence'][-1].mean():.4f} 1a {one['1a'][-1].mean():.4f} "
                f"3 {one['3'][-1].mean():.4f} max|3-1a| {d3_1a[-1].max():.2e} [{time.perf_counter() - t0:.0f} s]")
    t_one = time.perf_counter() - t0
    # rollouts from snapshot 0, all trajectories batched
    x0 = np.stack(roll_x0).astype(np.float64); tg = np.stack(roll_tg).astype(np.float64)      # (nt, 100, 2, n, n)
    rv, rn, preds, tracks = {}, {}, {}, {}
    st1, st3 = x0.copy(), x0.copy()
    tracks["1a"], tracks["3"] = new_track(), new_track()
    p1s, p3s = [], []
    for j in range(N_ROLL):
        st1, lo, hi = wdc.euler_snapshot(st1, f, k, track=True)
        tracks["1a"]["min"] = np.minimum(tracks["1a"]["min"], lo); tracks["1a"]["max"] = np.maximum(tracks["1a"]["max"], hi)
        st3 = np.concatenate([net.snapshot(st3[s:s + CHUNK], tracks["3"]) for s in range(0, len(st3), CHUNK)])
        p1s.append(st1); p3s.append(st3)
    tracks["1a"]["finite"] = bool(np.isfinite(st1).all())
    tracks["1a"]["n_out"] = None
    for m, p in (("persistence", np.repeat(x0[:, None], N_ROLL, 1)), ("1a", np.stack(p1s, 1)), ("3", np.stack(p3s, 1))):
        rv[m] = wdc.vrmse(p, tg)                                     # (nt, 100)
        rn[m] = nrmse_win(p, tg)
        if save and m != "persistence":
            preds[m] = p[:, [s - 1 for s in SAVE_SNAPS]].astype(np.float32)
    t_roll = time.perf_counter() - t0 - t_one
    arr = {"one_" + m: np.stack(v) for m, v in one.items()} | {"nrmse_one_" + m: np.stack(v) for m, v in nr.items()}
    arr |= {"roll_vrmse_" + m: v for m, v in rv.items()} | {"roll_nrmse_" + m: v for m, v in rn.items()}
    arr |= {"var_target": np.stack(var_t), "a3_window_idx": a3_idx, "maxabs_3_minus_1a": np.stack(d3_1a)}
    (PRED / split).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED / split / f"metrics_{regime}.npz", **arr)
    if save:
        np.savez(PRED / split / f"rollout_pred_{regime}.npz", snapshots=np.array(SAVE_SNAPS), **preds)
    jt = lambda t: {"A": [float(t["min"][0]), float(t["max"][0])], "B": [float(t["min"][1]), float(t["max"][1])],
                    "finite": bool(t["finite"]), "n_out_of_box": t["n_out"]}
    return {"regime": regime, "n_traj": int(nt), "fused_check": fused, "a3_stride": a3_stride,
            "range_onestep_3": jt(tr_one), "range_rollout100": {m: jt(t) for m, t in tracks.items()},
            "wall_s": {"one_step": t_one, "rollouts": t_roll}}


def summarise(split: str, regimes) -> dict:
    out = {"regimes": {}, "pooled": {}}
    cat = {}
    for regime in list(regimes) + ["pooled"]:
        if regime != "pooled":
            z = dict(np.load(PRED / split / f"metrics_{regime}.npz"))
            for kk, v in z.items():
                cat.setdefault(kk, []).append(v)
        else:
            z = {kk: (v[0] if kk == "a3_window_idx" else np.concatenate(v)) for kk, v in cat.items()}
        idx = z["a3_window_idx"]
        var = z["var_target"]
        live = np.all(var >= VAR_EPS_DOM, axis=-1)                   # (nt, 997)
        res = {}
        for m in MODELS:
            v = z["one_" + m]                                        # (nt, nw, 2)
            w = slice(None) if m != "3" else idx
            vm, lv, tw = v.mean(-1), live[:, w], np.arange(997)[w] < 97
            rv, rn = z["roll_vrmse_" + m], z["roll_nrmse_" + m]
            mv, mn = rv.mean(0), rn.mean(0)
            over = np.nonzero(mv > 1.0)[0]
            res[m] = {"vrmse_onestep": float(vm.mean()), "vrmse_onestep_A": float(v[..., 0].mean()),
                      "vrmse_onestep_B": float(v[..., 1].mean()), "vrmse_onestep_t_le_1000": float(vm[:, tw].mean()),
                      "vrmse_onestep_no_eps_dominated": float(vm[lv].mean()), "vrmse_onestep_median": float(np.median(vm)),
                      "nrmse_step": float(z["nrmse_one_" + m].mean()), "n_windows": int(vm.size),
                      "n_eps_dominated_windows": int((~lv).sum()),
                      "vrmse_rollout": float(mv[:ROLL].mean()), "nrmse_rollout": float(mn[:ROLL].mean()),
                      "vrmse_1_5": float(mv[0:5].mean()), "vrmse_6_12": float(mv[5:12].mean()),
                      "vrmse_13_30": float(mv[12:30].mean()),
                      "vrmse_at": {str(s): float(mv[s - 1]) for s in (1, 5, 10, 30, 100)},
                      "vrmse_horizon": int(over[0]) if over.size else N_ROLL,
                      "stable_horizon": int(np.nonzero(mn > 0.1)[0][0]) if (mn > 0.1).any() else N_ROLL,
                      "roll_vrmse_mean_curve": mv.round(6).tolist()}
        res["3"]["maxabs_3_minus_1a_onestep"] = float(z["maxabs_3_minus_1a"].max())
        (out["regimes"].__setitem__(regime, res) if regime != "pooled" else out.__setitem__("pooled", res))
    return out


def cmd_run(args):
    split = args.split
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    done = []
    if split == "test":
        if MARKER.exists():
            m = json.loads(MARKER.read_text())
            if not (args.resume and m.get("status") == "started"):
                raise SystemExit(f"test split already evaluated ({MARKER}); refusing to rerun")
            done = m.get("regimes_done", [])
        else:
            if args.a3_stride != 1:
                raise SystemExit("test run uses every window")
            sha = check_sha("test")
            m = {"status": "started", "started": _dt.datetime.now().isoformat(timespec="seconds"),
                 "models": list(MODELS), "sha256_ok": sha, "regimes_done": []}
            MARKER.write_text(json.dumps(m, indent=1))
    detail_path = OUT / ("val_dry_detail.json" if split == "valid" else "eval_well128_test_detail.json")
    detail = json.loads(detail_path.read_text()) if done and detail_path.exists() else {}
    for regime in REGIMES:
        if regime in done:
            continue
        detail[regime] = eval_regime(split, regime, args.a3_stride, save=(split == "test"))
        detail_path.write_text(json.dumps(detail, indent=1))
        if split == "test":
            m["regimes_done"].append(regime); MARKER.write_text(json.dumps(m, indent=1))
    res = summarise(split, REGIMES)
    res["detail"] = detail
    res["wallclock_s"] = time.time() - t_start
    if split == "valid":
        ref = json.loads((ROOT / "results/well_check/defects.json").read_text())["pooled_all_regimes"]
        p, e = res["pooled"]["persistence"]["vrmse_onestep"], res["pooled"]["1a"]["vrmse_onestep"]
        res["reproduces_data_check"] = {"persistence": [p, ref["vrmse_persist_raw"]], "1a": [e, ref["vrmse_euler_raw"]],
                                        "ok": bool(abs(p - ref["vrmse_persist_raw"]) < 1e-6 and abs(e - ref["vrmse_euler_raw"]) < 1e-6)}
        (OUT / "val_dry.json").write_text(json.dumps(res, indent=1))
    else:
        (OUT / "eval_well128_test.json").write_text(json.dumps(res, indent=1))
        m["status"] = "complete"; m["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        m["wallclock_s"] = res["wallclock_s"]
        MARKER.write_text(json.dumps(m, indent=1))
    log(json.dumps({kk: {m: round(v["vrmse_onestep"], 5) for m, v in r.items() if isinstance(v, dict)}
                    for kk, r in [("pooled", res["pooled"])]}), res.get("reproduces_data_check"))


def cmd_time(args):
    """Wall-clock per time unit of 1a (NumPy CPU) and of 3 with the fused kernels (MPS), batch 1 and 4."""
    f, k = REGIMES["maze"]
    rng = np.random.default_rng(0)
    x = np.stack([rng.uniform(0.3, 1.0, (4, N, N)), rng.uniform(0.0, 0.4, (4, N, N))], 1)
    out = {}
    for b in (1, 4):
        wdc.euler_snapshot(x[:b], f, k, substeps=2)
        ts = []
        for _ in range(3):
            t = time.perf_counter(); wdc.euler_snapshot(x[:b], f, k, substeps=50); ts.append((time.perf_counter() - t) / 50)
        out[f"1a_cpu_float64_batch{b}"] = min(ts)
    net = Net3(f, k)
    for b in (1, 4):
        z = torch.as_tensor(x[:b], dtype=torch.float32, device="mps")
        for _ in range(3):
            z = net.fs(net.net, z)
        torch.mps.synchronize()
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(20):
                z = net.fs(net.net, z)
            torch.mps.synchronize(); ts.append((time.perf_counter() - t) / 20)
        out[f"3_mps_fused_float32_batch{b}"] = min(ts)
    out["hardware"] = "Apple M2 Pro (records.hardware)"
    (OUT / "eval_well128_timing.json").write_text(json.dumps(out, indent=1))
    log(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--split", choices=["valid", "test"], required=True)
    a.add_argument("--a3-stride", type=int, default=1, help="approach 3 on every n-th window (valid dry run only)")
    a.add_argument("--resume", action="store_true")
    sub.add_parser("time")
    args = ap.parse_args()
    {"run": cmd_run, "time": cmd_time}[args.cmd](args)


if __name__ == "__main__":
    main()
