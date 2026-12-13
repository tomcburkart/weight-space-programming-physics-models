"""Phase 4 data check of The Well's gray_scott_reaction_diffusion **valid** split (128 x 128).

Never touches The Well's test split or our own data/gray_scott/test/ (see briefs/phase4_well_data_check.md).

Subcommands (run CPU-heavy ones through scripts/run_limited.sh):
    format   HDF5 layout, attributes, grids, time axis, checksums           -> results/well_check/format.json
    defects  per-trajectory value ranges, NaN/inf, uniform / stationary states, IC type, eps-dominated snapshots,
             persistence and explicit-Euler one-step VRMSE over all Well windows (targets 4..1000),
             coarse-scheme (Euler, dt = 1, 10 sub-steps) ranges and stability from every snapshot,
             Euler rollouts from t = 0 for 100 snapshots                    -> results/well_check/defects.json
             (per-snapshot arrays in data/the_well/gray_scott_reaction_diffusion/check/per_snapshot.npz)
    solver   one-snapshot advances from Well snapshots (t = 0, 10, 50, 1000, 5000) with Exponax at 128 and 256
             (spectral upsampling), a re-implementation of The Well's Chebfun generator (well_solver) and explicit
             Euler at 128; 10-snapshot rollouts from t = 0; well_solver, Exponax 256 and Euler on every 10th Well
             window of every trajectory                                     -> results/well_check/solver.json

VRMSE is The Well's definition (the_well/benchmark/metrics/spatial.py): per field sqrt(mean_space((x - y)^2) /
(std_space(y)^2 + 1e-7)) with torch.std, i.e. ddof = 1, then the mean over the two fields. "raw" means the metric
on physical values (current Well code denormalises before the metric; the paper-era test loader never normalised);
"znorm" means on z-scored values with The Well's stats.yaml std (paper-era validation), which only changes eps.

Usage: scripts/run_limited.sh uv run python -m src.eval.well_data_check {format,defects,solver}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np

from src.reference.coarse_scheme import lap2d

ROOT = Path(__file__).resolve().parents[2]
WELL_DIR = ROOT / "data" / "the_well" / "gray_scott_reaction_diffusion"
VALID_DIR = WELL_DIR / "valid"
CHECK_DIR = WELL_DIR / "check"
OUT_DIR = ROOT / "results" / "well_check"

REGIMES = {"gliders": (0.014, 0.054), "bubbles": (0.098, 0.057), "maze": (0.029, 0.057),
           "worms": (0.058, 0.065), "spirals": (0.018, 0.051), "spots": (0.030, 0.062)}
D_A, D_B = 2e-5, 1e-5
L = 2.0
N = 128
DX = L / N
EPS = 1e-7
WELL_STD = {"A": 2.3989e-01, "B": 1.2366e-01}      # the_well datasets/gray_scott_reaction_diffusion/stats.yaml
N_IN = 4                                            # The Well benchmark: 4 input snapshots, targets 4..1000
SUBSTEPS, DT = 10, 1.0                              # coarse scheme: explicit Euler, dt = 1, 10 sub-steps per snapshot
README_DEAD = {"gliders": {7: 123, 8: 125, 10: 123, 11: 125, 12: 121, 14: 121, 15: 129, 16: 124, 17: 122, 18: 121,
                           19: 155},
               "spirals": {14: 109}}                # The Well README warning, valid set (trajectory: time index)


def regime_file(regime: str) -> Path:
    f, k = REGIMES[regime]
    fs = {0.03: "0.03"}.get(f, f"{f:g}")
    p = VALID_DIR / f"gray_scott_reaction_diffusion_{regime}_F_{fs}_k_{k:g}.hdf5"
    assert "test" not in p.parts, "never open the test split"
    return p


def load_traj(f: h5py.File, i: int) -> np.ndarray:
    """(1001, 2, 128, 128) float32, channels (A, B)."""
    return np.stack([f["t0_fields/A"][i], f["t0_fields/B"][i]], axis=1)


# ------------------------------------------------------------------------------------------------ metrics
def well_vrmse_fields(pred: np.ndarray, target: np.ndarray, eps_scale=(1.0, 1.0)) -> np.ndarray:
    """pred, target (..., 2, n, n). Returns (..., 2) per-field VRMSE, ddof = 1 as torch.std.
    eps_scale: per-field factor s^2 so that eps acts like on z-scored data (s = Well std)."""
    mse = np.mean((np.asarray(pred, np.float64) - target) ** 2, axis=(-2, -1))
    var = np.var(np.asarray(target, np.float64), axis=(-2, -1), ddof=1)
    return np.sqrt(mse / (var + EPS * np.asarray(eps_scale)))


ZSCALE = (WELL_STD["A"] ** 2, WELL_STD["B"] ** 2)


def vrmse(pred, target, mode="raw") -> np.ndarray:
    """Mean over the two fields (The Well's 'full' VRMSE)."""
    return well_vrmse_fields(pred, target, ZSCALE if mode == "znorm" else (1.0, 1.0)).mean(-1)


# ------------------------------------------------------------------------------------------------ coarse scheme
def euler_snapshot(x: np.ndarray, f: float, k: float, substeps: int = SUBSTEPS, dt: float = DT,
                   track: bool = False):
    """Explicit Euler (5-point Laplacian), x (..., 2, n, n) float64 -> state after 'substeps' steps.
    Same update as src.reference.coarse_scheme.gray_scott_step. If track: also min/max of A, B over sub-steps."""
    a, b = x[..., 0, :, :].astype(np.float64), x[..., 1, :, :].astype(np.float64)
    lo = np.array([np.inf, np.inf]); hi = -lo
    for _ in range(substeps):
        ab2 = a * b * b
        a, b = (a + dt * (D_A * lap2d(a, DX) - ab2 + f * (1.0 - a)),
                b + dt * (D_B * lap2d(b, DX) + ab2 - (f + k) * b))
        if track:
            lo = np.minimum(lo, [np.nanmin(a), np.nanmin(b)])
            hi = np.maximum(hi, [np.nanmax(a), np.nanmax(b)])
    out = np.stack([a, b], axis=-3)
    return (out, lo, hi) if track else out


def reaction_jacobian_stats(x: np.ndarray, f: float, k: float) -> dict:
    """Eigenvalues of the pointwise reaction Jacobian on states x (..., 2, n, n); explicit Euler with dt = 1 needs
    |1 + dt lambda| <= 1 for the decaying modes (the diffusion part adds at most -8 d dt / dx^2)."""
    a, b = x[..., 0, :, :].ravel().astype(np.float64), x[..., 1, :, :].ravel().astype(np.float64)
    j11, j12, j21, j22 = -b * b - f, -2 * a * b, b * b, 2 * a * b - (f + k)
    tr, det = j11 + j22, j11 * j22 - j12 * j21
    disc = np.sqrt((tr * tr / 4 - det).astype(complex))
    lam = np.stack([tr / 2 + disc, tr / 2 - disc])
    amp = np.abs(1 + DT * lam)
    return {"max_abs_lambda": float(np.abs(lam).max()), "max_re_lambda": float(lam.real.max()),
            "min_re_lambda": float(lam.real.min()), "max_amp_euler_dt1": float(amp.max())}


# ------------------------------------------------------------------------------------------------ format
def cmd_format(args) -> None:
    sums = {}
    sumfile = VALID_DIR / "SHA256SUMS"
    if sumfile.exists():
        for line in sumfile.read_text().split("\n"):
            if line.strip():
                h, name = line.split()
                sums[name] = h
    out = {"files": {}}
    for regime, (f, k) in REGIMES.items():
        p = regime_file(regime)
        if args.sha or p.name not in sums:
            hsh = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    hsh.update(chunk)
            sums[p.name] = hsh.hexdigest()
        with h5py.File(p, "r") as h:
            rec = {"file": p.name, "size_bytes": p.stat().st_size, "sha256": sums[p.name],
                   "root_attrs": {kk: (v.tolist() if hasattr(v, "tolist") else v) for kk, v in h.attrs.items()},
                   "scalars": {s: float(h["scalars"][s][()]) for s in h["scalars"].attrs["field_names"]},
                   "fields": {}}
            for fld in h["t0_fields"].attrs["field_names"]:
                d = h["t0_fields"][fld]
                rec["fields"][fld] = {"shape": list(d.shape), "dtype": str(d.dtype), "chunks": d.chunks,
                                      "compression": d.compression,
                                      "attrs": {kk: np.asarray(v).tolist() for kk, v in d.attrs.items()}}
            rec["t1_fields"] = list(np.asarray(h["t1_fields"].attrs["field_names"]).tolist())
            rec["t2_fields"] = list(np.asarray(h["t2_fields"].attrs["field_names"]).tolist())
            t = h["dimensions/time"][:].astype(np.float64)
            x = h["dimensions/x"][:].astype(np.float64)
            y = h["dimensions/y"][:].astype(np.float64)
            rec["time"] = {"n": len(t), "first": t[0], "last": t[-1], "dt_unique": np.unique(np.round(np.diff(t), 6)).tolist()}
            rec["x"] = {"n": len(x), "first": x[0], "last": x[-1], "dx_unique": np.unique(np.round(np.diff(x), 7)).tolist()}
            rec["y"] = {"n": len(y), "first": y[0], "last": y[-1], "dy_unique": np.unique(np.round(np.diff(y), 7)).tolist()}
            rec["boundary_conditions"] = {bc: {"bc_type": h["boundary_conditions"][bc].attrs["bc_type"],
                                               "dims": list(h["boundary_conditions"][bc].attrs["associated_dims"]),
                                               "mask_true": int(h["boundary_conditions"][bc]["mask"][:].sum())}
                                          for bc in h["boundary_conditions"]}
            rec["scalar_matches_regime"] = bool(abs(rec["scalars"]["F"] - f) < 1e-6 and abs(rec["scalars"]["k"] - k) < 1e-6)
        out["files"][regime] = rec
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "format.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str)[:6000])


# ------------------------------------------------------------------------------------------------ defects
def classify_ic(x0: np.ndarray) -> str:
    """Gaussian ICs (gen_gs.m): A = normalize(1 - G1), B = normalize(G2), both span [0, 1].
    Fourier ICs (init_fourier.m): small perturbation of a homogeneous state, B max well below 1 or B < 0."""
    a, b = x0[0], x0[1]
    if b.max() > 0.9 and b.min() > -0.02 and a.min() < 0.1 and a.max() > 0.9:
        return "gaussians"
    return "fourier"


def first_index(mask: np.ndarray) -> int | None:
    idx = np.nonzero(mask)[0]
    return int(idx[0]) if idx.size else None


def onset_forever(mask: np.ndarray) -> int | None:
    """First index from which mask stays True to the end."""
    if not mask[-1]:
        return None
    bad = np.nonzero(~mask)[0]
    return int(bad[-1] + 1) if bad.size else 0


def traj_stats(x: np.ndarray, f: float, k: float) -> tuple[dict, dict]:
    """x (1001, 2, n, n) float32. Returns (summary, per-snapshot arrays)."""
    x64 = x.astype(np.float64)
    nt = x.shape[0]
    per = {}
    per["mean"] = x64.mean(axis=(-2, -1))                          # (nt, 2)
    per["std"] = x64.std(axis=(-2, -1))
    per["var1"] = x64.var(axis=(-2, -1), ddof=1)
    per["min"] = x64.min(axis=(-2, -1))
    per["max"] = x64.max(axis=(-2, -1))
    per["n_nonfinite"] = (~np.isfinite(x)).sum(axis=(-2, -1))
    per["frac_out01"] = ((x < 0) | (x > 1)).mean(axis=(-2, -1))
    d = np.diff(x64, axis=0)
    per["d_rms"] = np.sqrt((d ** 2).mean(axis=(-2, -1)))           # (nt-1, 2), change per 10 time units
    per["d_max"] = np.abs(d).max(axis=(-2, -1))
    # The Well's own checks (scripts/check_thewell_data.py): np.allclose(frame, frame.item(0)), np.allclose(frame, prev)
    first = x64[..., :1, :1]
    per["well_constant"] = np.all(np.abs(x64 - first) <= 1e-8 + 1e-5 * np.abs(first), axis=(-2, -1))
    per["well_close_prev"] = np.all(np.abs(d) <= 1e-8 + 1e-5 * np.abs(x64[:-1]), axis=(-2, -1))
    # persistence (copy last input snapshot) and Euler one-step VRMSE on all Well windows: targets N_IN .. nt-1
    tgt = x64[N_IN:]
    per["vrmse_persist_raw"] = well_vrmse_fields(x64[N_IN - 1:-1], tgt)                     # (997, 2)
    per["vrmse_persist_znorm"] = well_vrmse_fields(x64[N_IN - 1:-1], tgt, ZSCALE)
    eu_lo, eu_hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    eu_pred = np.empty_like(x64[:-1])
    for s in range(0, nt - 1, 250):                                  # every snapshot 0..999 -> 1..1000
        p, lo, hi = euler_snapshot(x64[s:min(s + 250, nt - 1)], f, k, track=True)
        eu_pred[s:s + p.shape[0]] = p
        eu_lo, eu_hi = np.minimum(eu_lo, lo), np.maximum(eu_hi, hi)
    per["euler_nonfinite"] = (~np.isfinite(eu_pred)).sum(axis=(-3, -2, -1))
    per["vrmse_euler_raw_all"] = well_vrmse_fields(eu_pred, x64[1:])                         # (1000, 2), targets 1..1000
    per["vrmse_euler_znorm_all"] = well_vrmse_fields(eu_pred, x64[1:], ZSCALE)
    # Euler rollout from t = 0 over 100 snapshots
    st = x64[0]
    r_lo, r_hi = st.min(axis=(-2, -1)), st.max(axis=(-2, -1))
    roll_vr = []
    for j in range(1, 101):
        st, lo, hi = euler_snapshot(st, f, k, track=True)
        r_lo, r_hi = np.minimum(r_lo, lo), np.maximum(r_hi, hi)
        roll_vr.append(vrmse(st, x64[j]))
    roll_vr = np.array(roll_vr)

    sA = per["std"][:, 0]
    late = slice(5, None)                                            # t >= 50
    still = np.all(per["d_rms"] < 1e-6, axis=1)                      # change below 1e-6 per snapshot (both fields)
    still4 = np.all(per["d_rms"] < 1e-4, axis=1)
    o6, o4 = onset_forever(still), onset_forever(still4)
    summ = {
        "ic_type": classify_ic(x64[0]),
        "t0": {"A": [float(per["min"][0, 0]), float(per["max"][0, 0])], "B": [float(per["min"][0, 1]), float(per["max"][0, 1])],
               "frac_out01": per["frac_out01"][0].round(4).tolist()},
        "range_all": {"A": [float(per["min"][:, 0].min()), float(per["max"][:, 0].max())],
                      "B": [float(per["min"][:, 1].min()), float(per["max"][:, 1].max())]},
        "range_t_ge_50": {"A": [float(per["min"][late, 0].min()), float(per["max"][late, 0].max())],
                          "B": [float(per["min"][late, 1].min()), float(per["max"][late, 1].max())]},
        "max_frac_out01_t_ge_50": per["frac_out01"][late].max(0).round(4).tolist(),
        "last_index_out01": int(np.nonzero(per["frac_out01"].max(1) > 0)[0].max()) if (per["frac_out01"] > 0).any() else None,
        "n_nonfinite": int(per["n_nonfinite"].sum()),
        "std_final": [float(per["std"][-1, 0]), float(per["std"][-1, 1])],
        "mean_final": per["mean"][-1].round(6).tolist(),
        "first_idx_stdA_lt_1e-3": first_index(sA < 1e-3),
        "first_idx_stdA_lt_1e-6": first_index(sA < 1e-6),
        "first_idx_well_constant_A": first_index(per["well_constant"][1:, 0]) + 1 if per["well_constant"][1:, 0].any() else None,
        "first_idx_well_constant_B": first_index(per["well_constant"][1:, 1]) + 1 if per["well_constant"][1:, 1].any() else None,
        "first_idx_well_close_prev_A": first_index(per["well_close_prev"][:, 0]) + 1 if per["well_close_prev"][:, 0].any() else None,
        "stationary_from_idx_drms_lt_1e-6": None if o6 is None else o6 + 1,
        "stationary_from_idx_drms_lt_1e-4": None if o4 is None else o4 + 1,
        "uniform_from_idx_stdA_lt_1e-3": onset_forever(sA < 1e-3),
        "windows": {   # Well one-step windows: targets 4..1000 (997 per trajectory)
            "frac_var_lt_eps_raw": (per["var1"][N_IN:] < EPS).mean(0).round(4).tolist(),
            "frac_var_lt_100eps_raw": (per["var1"][N_IN:] < 100 * EPS).mean(0).round(4).tolist(),
            "frac_var_lt_100eps_znorm": (per["var1"][N_IN:] < 100 * EPS * np.array(ZSCALE)).mean(0).round(4).tolist(),
            "vrmse_persist_raw": float(per["vrmse_persist_raw"].mean()),
            "vrmse_persist_znorm": float(per["vrmse_persist_znorm"].mean()),
            "vrmse_persist_raw_t_le_1000": float(per["vrmse_persist_raw"][:97].mean()),
            "vrmse_euler_raw": float(per["vrmse_euler_raw_all"][N_IN - 1:].mean()),
            "vrmse_euler_znorm": float(per["vrmse_euler_znorm_all"][N_IN - 1:].mean()),
            "vrmse_euler_raw_t_le_1000": float(per["vrmse_euler_raw_all"][N_IN - 1:100].mean()),
            "vrmse_euler_raw_median": float(np.median(per["vrmse_euler_raw_all"][N_IN - 1:].mean(-1))),
            "vrmse_euler_raw_max": float(per["vrmse_euler_raw_all"][N_IN - 1:].mean(-1).max()),
        },
        "euler_from_every_snapshot": {"A": [float(eu_lo[0]), float(eu_hi[0])], "B": [float(eu_lo[1]), float(eu_hi[1])],
                                      "n_nonfinite": int(per["euler_nonfinite"].sum()),
                                      "vrmse_t0_raw": float(per["vrmse_euler_raw_all"][0].mean())},
        "euler_rollout_from_t0": {"A": [float(r_lo[0]), float(r_hi[0])], "B": [float(r_lo[1]), float(r_hi[1])],
                                  "finite": bool(np.isfinite(st).all()),
                                  "vrmse_at_snap": {str(j): float(roll_vr[j - 1]) for j in (1, 5, 10, 30, 100)}},
    }
    return summ, per


WINDOWS = {"t_40_1000": (4, 101), "t_1000_5000": (101, 501), "t_5000_10000": (501, 1001)}   # target indices


def cmd_defects(args) -> None:
    t_start = time.time()
    out = {"regimes": {}, "notes": {"windows": "Well one-step windows: 4 input snapshots, targets at indices 4..1000 "
                                               "(997 per trajectory); persistence and Euler use only the last input",
                                    "vrmse": "The Well VRMSE, ddof=1, eps=1e-7, mean over fields A and B"}}
    per_all = {}
    for regime, (f, k) in REGIMES.items():
        p = regime_file(regime)
        trajs = []
        with h5py.File(p, "r") as h:
            n_traj = h["t0_fields/A"].shape[0]
            for i in range(n_traj):
                x = load_traj(h, i)
                summ, per = traj_stats(x, f, k)
                summ["traj"] = i
                summ["readme_dead_index"] = README_DEAD.get(regime, {}).get(i)
                trajs.append(summ)
                for kk, v in per.items():
                    per_all.setdefault(f"{regime}/{kk}", []).append(v)
                print(f"{regime} {i:2d} {summ['ic_type']:9s} stdA_end={summ['std_final'][0]:.2e} "
                      f"const_A={summ['first_idx_well_constant_A']} readme={summ['readme_dead_index']} "
                      f"persist={summ['windows']['vrmse_persist_raw']:.4f} euler={summ['windows']['vrmse_euler_raw']:.4f} "
                      f"[{time.time() - t_start:.0f}s]", flush=True)
        pr = np.stack(per_all[f"{regime}/vrmse_persist_raw"]).mean(-1)                      # (20, 997)
        eu = np.stack(per_all[f"{regime}/vrmse_euler_raw_all"])[:, N_IN - 1:].mean(-1)       # (20, 997)
        prz = np.stack(per_all[f"{regime}/vrmse_persist_znorm"]).mean(-1)
        euz = np.stack(per_all[f"{regime}/vrmse_euler_znorm_all"])[:, N_IN - 1:].mean(-1)
        live = np.array([t["uniform_from_idx_stdA_lt_1e-3"] is None for t in trajs])
        out["regimes"][regime] = {
            "f": f, "k": k, "n_traj": len(trajs),
            "ic_types": {t: int(sum(tr["ic_type"] == t for tr in trajs)) for t in ("gaussians", "fourier")},
            "range_all": {c: [min(t["range_all"][c][0] for t in trajs), max(t["range_all"][c][1] for t in trajs)] for c in "AB"},
            "range_t_ge_50": {c: [min(t["range_t_ge_50"][c][0] for t in trajs), max(t["range_t_ge_50"][c][1] for t in trajs)] for c in "AB"},
            "range_t0": {c: [min(t["t0"][c][0] for t in trajs), max(t["t0"][c][1] for t in trajs)] for c in "AB"},
            "euler_substep_range": {c: [min(t["euler_from_every_snapshot"][c][0] for t in trajs),
                                        max(t["euler_from_every_snapshot"][c][1] for t in trajs)] for c in "AB"},
            "euler_rollout_range": {c: [min(t["euler_rollout_from_t0"][c][0] for t in trajs),
                                        max(t["euler_rollout_from_t0"][c][1] for t in trajs)] for c in "AB"},
            "n_nonfinite": int(sum(t["n_nonfinite"] for t in trajs)),
            "uniform_trajs": {t["traj"]: t["uniform_from_idx_stdA_lt_1e-3"] for t in trajs if t["uniform_from_idx_stdA_lt_1e-3"] is not None},
            "well_constant_A_trajs": {t["traj"]: t["first_idx_well_constant_A"] for t in trajs if t["first_idx_well_constant_A"] is not None},
            "stationary_1e-6_trajs": {t["traj"]: t["stationary_from_idx_drms_lt_1e-6"] for t in trajs if t["stationary_from_idx_drms_lt_1e-6"] is not None},
            "pooled": {"vrmse_persist_raw": float(pr.mean()), "vrmse_persist_znorm": float(prz.mean()),
                       "vrmse_euler_raw": float(eu.mean()), "vrmse_euler_znorm": float(euz.mean()),
                       "vrmse_persist_raw_live_trajs": float(pr[live].mean()) if live.any() else None,
                       "vrmse_euler_raw_live_trajs": float(eu[live].mean()) if live.any() else None,
                       "vrmse_persist_raw_by_window": {w: float(pr[:, a - N_IN:b - N_IN].mean()) for w, (a, b) in WINDOWS.items()},
                       "vrmse_euler_raw_by_window": {w: float(eu[:, a - N_IN:b - N_IN].mean()) for w, (a, b) in WINDOWS.items()}},
            "trajectories": trajs,
        }
    pr_all = np.concatenate([np.stack(per_all[f"{r}/vrmse_persist_raw"]).mean(-1) for r in REGIMES])
    eu_all = np.concatenate([np.stack(per_all[f"{r}/vrmse_euler_raw_all"])[:, N_IN - 1:].mean(-1) for r in REGIMES])
    out["pooled_all_regimes"] = {"vrmse_persist_raw": float(pr_all.mean()), "vrmse_euler_raw": float(eu_all.mean()),
                                 "n_windows": int(pr_all.size)}
    out["wallclock_s"] = time.time() - t_start
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "defects.json").write_text(json.dumps(out, indent=1))
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CHECK_DIR / "per_snapshot.npz", **{kk: np.stack(v) for kk, v in per_all.items()})
    print(json.dumps(out["pooled_all_regimes"]), f"{out['wallclock_s']:.0f}s")


# ------------------------------------------------------------------------------------------------ solver
def spectral_upsample(u: np.ndarray, m: int) -> np.ndarray:
    """Trigonometric interpolation of periodic (..., n, n) samples onto an m x m grid (m >= n, even n);
    the Nyquist mode is split evenly between +-n/2. Sample points of the n-grid are every (m/n)-th point."""
    n = u.shape[-1]
    U = np.fft.fftshift(np.fft.fft2(u), axes=(-2, -1))
    pad = (m - n) // 2
    big = np.zeros(u.shape[:-2] + (m, m), dtype=complex)
    big[..., pad:pad + n, pad:pad + n] = U
    big[..., pad + n, :] = 0.5 * big[..., pad, :]
    big[..., pad, :] *= 0.5
    big[..., :, pad + n] = 0.5 * big[..., :, pad]
    big[..., :, pad] *= 0.5
    return np.real(np.fft.ifft2(np.fft.ifftshift(big, axes=(-2, -1)))) * (m * m) / (n * n)


_HI = np.zeros(N, bool)
_HI[42:86] = True                                   # Chebfun getDealiasingIndexes: floor(N/2)+1-ceil(N/6) .. floor(N/2)+ceil(N/6)
CORNER = _HI[:, None] & _HI[None, :]                # (1-based, fft order) -> |kx| and |ky| both in the top third


def well_solver(x: np.ndarray, f: float, k: float, n_snap: int = 1, n: int = N, contour: int = 64) -> np.ndarray:
    """Re-implementation of The Well's generator (danfortunato/spectral-gray-scott gen_gs.m with Chebfun spin2):
    Fourier pseudo-spectral, ETDRK4 (Cox-Matthews, contour-integral coefficients), dt = 1, n = 128, nonlinear terms
    evaluated pointwise with NO dealiasing in the time stepping. Chebfun's solvepde.m copies cOld = cNew *before*
    'cNew{1}(ind) = 0', so its 2/3-rule mask (a square block of modes with |kx| and |ky| both high) only touches the
    stored output. This function steps unmasked and applies the mask to each returned snapshot.
    x (b, 2, n, n) -> (b, n_snap, 2, n, n)."""
    m = np.fft.fftfreq(n, d=1.0 / n)
    kk = 2 * np.pi / L * m
    k2 = kk[:, None] ** 2 + kk[None, :] ** 2
    lop = np.stack([-D_A * k2, -D_B * k2])
    h = DT
    e, e2 = np.exp(h * lop), np.exp(h * lop / 2)
    r = np.exp(1j * np.pi * (np.arange(1, contour + 1) - 0.5) / contour)
    lr = h * lop[..., None] + r
    q = h * np.real(np.mean((np.exp(lr / 2) - 1) / lr, -1))
    f1 = h * np.real(np.mean((-4 - lr + np.exp(lr) * (4 - 3 * lr + lr ** 2)) / lr ** 3, -1))
    f2 = h * np.real(np.mean((2 + lr + np.exp(lr) * (-2 + lr)) / lr ** 3, -1))
    f3 = h * np.real(np.mean((-4 - 3 * lr - lr ** 2 + np.exp(lr) * (4 - lr)) / lr ** 3, -1))

    def nonlin(vh):
        u = np.real(np.fft.ifft2(vh))
        a, b = u[..., 0, :, :], u[..., 1, :, :]
        ab2 = a * b * b
        return np.fft.fft2(np.stack([-ab2 + f * (1 - a), ab2 - (f + k) * b], -3))

    v = np.fft.fft2(np.asarray(x, np.float64))
    out = []
    for _ in range(n_snap):
        for _ in range(SUBSTEPS):
            nv = nonlin(v)
            a = e2 * v + q * nv
            na = nonlin(a)
            b = e2 * v + q * na
            nb = nonlin(b)
            c = e2 * a + q * (2 * nb - nv)
            nc = nonlin(c)
            v = e * v + nv * f1 + 2 * (na + nb) * f2 + nc * f3
        vm = v.copy()
        vm[..., CORNER] = 0
        out.append(np.real(np.fft.ifft2(vm)))
    return np.stack(out, 1)


_STEPPERS = {}


def exponax_advance(x: np.ndarray, f: float, k: float, n: int, dealias: float, n_snap: int = 1,
                    batch: int = 50) -> np.ndarray:
    """ETDRK4, dt = 1, 10 steps per snapshot. x (b, 2, n, n) float64 -> (b, n_snap, 2, n, n)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import exponax as ex
    import jax.numpy as jnp
    key = (f, k, n, dealias, n_snap)
    if key not in _STEPPERS:
        st = ex.stepper.reaction.GrayScott(2, L, n, 1.0, diffusivity_1=D_A, diffusivity_2=D_B, feed_rate=f,
                                           kill_rate=k, order=4, dealiasing_fraction=dealias)
        _STEPPERS[key] = jax.jit(jax.vmap(ex.rollout(ex.repeat(st, SUBSTEPS), n_snap, include_init=False)))
    fn = _STEPPERS[key]
    return np.concatenate([np.asarray(fn(jnp.asarray(x[i:i + batch]))) for i in range(0, len(x), batch)], 0)


def cmd_solver(args) -> None:
    t_start = time.time()
    defects = json.loads((OUT_DIR / "defects.json").read_text())
    starts = [0, 1, 5, 100, 500]                       # t = 0, 10, 50, 1000, 5000
    out = {"starts_idx": starts, "regimes": {}}
    rng = np.random.default_rng(0)                     # self-check: n -> 2n -> every 2nd point reproduces the samples
    u = rng.random((N, N))
    out["upsample_roundtrip_maxerr"] = float(np.abs(spectral_upsample(u, 2 * N)[::2, ::2] - u).max())
    for regime, (f, k) in REGIMES.items():
        if args.regimes and regime not in args.regimes.split(","):
            continue
        trajs = defects["regimes"][regime]["trajectories"]
        pick = ([t["traj"] for t in trajs if t["ic_type"] == "gaussians"][:args.per_type]
                + [t["traj"] for t in trajs if t["ic_type"] == "fourier"][:args.per_type])
        res = {"trajs": pick, "ic_types": [trajs[i]["ic_type"] for i in pick], "one_step": {}, "rollout10_from_t0": {}}
        with h5py.File(regime_file(regime), "r") as h:
            X = np.stack([load_traj(h, i)[: max(starts) + 2] for i in pick]).astype(np.float64)
            x0 = X[:, starts].reshape(-1, 2, N, N)                    # (n_traj * n_starts, 2, n, n)
            tgt = X[:, [s + 1 for s in starts]].reshape(-1, 2, N, N)
            preds = {"persistence": x0, "euler_128": euler_snapshot(x0, f, k),
                     "well_solver_128": well_solver(x0, f, k)[:, 0]}
            for dl in (0.5, 2 / 3, 1.0):
                preds[f"exponax_128_dealias_{dl:.3f}"] = exponax_advance(x0, f, k, N, dl)[:, 0]
            up = spectral_upsample(x0, 2 * N)
            for dl in (0.5, 2 / 3):
                preds[f"exponax_256_dealias_{dl:.3f}"] = exponax_advance(up, f, k, 2 * N, dl)[:, 0, :, ::2, ::2]
            for name, p in preds.items():
                v = vrmse(p, tgt).reshape(len(pick), len(starts))
                res["one_step"][name] = {"by_start_t": {str(10 * s): v[:, j].round(6).tolist() for j, s in enumerate(starts)},
                                         "mean": float(v.mean()), "finite": bool(np.isfinite(p).all())}
            ref256 = preds["exponax_256_dealias_0.500"]
            res["one_step"]["exponax_128_dealias_0.667_vs_256"] = {"mean": float(vrmse(preds["exponax_128_dealias_0.667"], ref256).mean())}
            res["one_step"]["euler_128_vs_256"] = {"mean": float(vrmse(preds["euler_128"], ref256).mean())}
            res["one_step"]["well_solver_128_vs_256"] = {"mean": float(vrmse(preds["well_solver_128"], ref256).mean())}
            res["jacobian"] = reaction_jacobian_stats(x0, f, k)
            s0, tg = X[:, 0], X[:, 1:11]                                # 10-snapshot rollouts from t = 0
            r128 = exponax_advance(s0, f, k, N, 2 / 3, n_snap=10)
            r256 = exponax_advance(spectral_upsample(s0, 2 * N), f, k, 2 * N, 0.5, n_snap=10)[..., ::2, ::2]
            eu, st = [], s0
            for _ in range(10):
                st = euler_snapshot(st, f, k)
                eu.append(st)
            eu = np.stack(eu, 1)
            rws = well_solver(s0, f, k, n_snap=10)
            for name, p in {"well_solver_128": rws, "exponax_128_dealias_0.667": r128, "exponax_256_dealias_0.500": r256,
                            "euler_128": eu}.items():
                v = vrmse(p, tg)                                        # (n_traj, 10)
                res["rollout10_from_t0"][name] = {"by_snapshot_mean": v.mean(0).round(6).tolist(),
                                                  "by_traj_snapshot10": v[:, -1].round(6).tolist()}
            if args.stride:                                             # solvers on every stride-th Well window
                vs = {"well_solver_128": [], "exponax_256_dealias_0.500": [], "euler_128": []}
                for i in range(h["t0_fields/A"].shape[0]):
                    Xi = load_traj(h, i).astype(np.float64)
                    idx = np.arange(N_IN - 1, Xi.shape[0] - 1, args.stride)
                    vs["well_solver_128"].append(vrmse(well_solver(Xi[idx], f, k)[:, 0], Xi[idx + 1]))
                    p256 = exponax_advance(spectral_upsample(Xi[idx], 2 * N), f, k, 2 * N, 0.5)[:, 0, :, ::2, ::2]
                    vs["exponax_256_dealias_0.500"].append(vrmse(p256, Xi[idx + 1]))
                    vs["euler_128"].append(vrmse(euler_snapshot(Xi[idx], f, k), Xi[idx + 1]))
                res["windows"] = {"stride": args.stride, "target_idx_first": N_IN}
                for name, v in vs.items():
                    v = np.stack(v)                                     # (20, n_windows)
                    res["windows"][name] = {"pooled_mean": float(v.mean()), "per_traj_mean": v.mean(1).round(6).tolist(),
                                            "median": float(np.median(v)), "max": float(v.max()),
                                            "t_le_1000_mean": float(v[:, :10].mean())}
        out["regimes"][regime] = res
        print(regime, {kk: round(v["mean"], 5) for kk, v in res["one_step"].items()},
              {kk: round(v["pooled_mean"], 5) for kk, v in res.get("windows", {}).items() if isinstance(v, dict)},
              f"[{time.time() - t_start:.0f}s]", flush=True)
    out["diffusion_number_128_dt1"] = {"A": D_A * DT / DX ** 2, "B": D_B * DT / DX ** 2, "limit_2d_5pt": 0.25}
    out["wallclock_s"] = time.time() - t_start
    if not args.regimes:
        (OUT_DIR / "solver.json").write_text(json.dumps(out, indent=1))
    print(f"{out['wallclock_s']:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("format")
    a.add_argument("--sha", action="store_true", help="recompute sha256")
    sub.add_parser("defects")
    a = sub.add_parser("solver")
    a.add_argument("--per-type", type=int, default=2, help="trajectories per IC type and regime")
    a.add_argument("--stride", type=int, default=10, help="Exponax 128 on every stride-th window (0 = skip)")
    a.add_argument("--regimes", default="", help="comma list for a quick test run (no JSON written)")
    args = ap.parse_args()
    {"format": cmd_format, "defects": cmd_defects, "solver": cmd_solver}[args.cmd](args)


if __name__ == "__main__":
    main()
