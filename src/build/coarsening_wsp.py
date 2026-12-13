"""Phase 3 (sub-question 2): approach 3 rebuilt at 2x, 4x and 8x coarser grid and time step.

Same networks, same closed-form derivations as the phase 1 / phase 2 builds (src/build/fisher_kpp_wsp.py,
src/build/gray_scott_wsp.py); only dx, dt, the approximation ranges and the breakpoint counts change. No fitting.
The k = 1 networks are untouched: fisher_kpp_wsp.make_net / gray_scott_wsp.make_net with default arguments still
return exactly the phase 1 / phase 2 networks; the coarse networks pass dx, dt (and for Gray-Scott the box) as
arguments.

How to get a coarse network (approaches 4 and 5, evaluation):

    from src.build.coarsening_wsp import make_fisher_kpp_net, make_gray_scott_net, gs_build_model, fk_setup, gs_setup
    net = make_fisher_kpp_net(nu, rho, kc)              # one forward = one fisher_kpp_step at dx = kc/256, dt = 0.005 kc
    net = make_gray_scott_net(f, kill, kc)              # one forward = one gray_scott_step at dx = kc/32, dt = 2, 5, 10
    arch = gs_build_model(kc)                           # same architecture, PyTorch default init (approach 5)
    arch = fisher_kpp_wsp.build_model(fk_intervals(rho, kc))

Fisher-KPP at kc: grid 256 / kc, dx = kc / 256, dt = 0.005 kc, 200 / kc steps to t = 1.
* Range [0, 1] is kept. The coarse scheme maps [0, 1]^n into itself for every kc here: the update is
  u_i + r (u_{i-1} - 2 u_i + u_{i+1}) + a u_i (1 - u_i), r = nu dt / dx^2 = r_1 / kc, a = rho dt <= 0.4, whose
  partial derivatives are r, r and 1 - 2 r + a (1 - 2 u_i) >= 1 - 2 r - a >= 0.6 - 2 r > 0, so it is monotone with
  fixed points 0 and 1. The network inherits this (its u^2 interpolant has slopes in [0, 2 - h]).
* Breakpoints: the phase 1 rule K = ceil(1 / h_max), h_max = sqrt(4 * 0.5 * 1e-6 * 0.1 / (rho dt)). The pointwise
  step error is rho dt h^2 / 4, so K grows like sqrt(kc) (the error budget per step is fixed while rho dt grows).

Gray-Scott at kc: grid 64 / kc, dx = kc / 32, dt = 2, 5, 10 (5, 2, 1 sub-steps per 10-time-unit snapshot).
* The explicit coarse scheme is unstable at these dt on The Well's ICs (probe: gs_probe, own seeds >= 30000,
  32 Gaussian + 32 Fourier ICs per (kc, regime), generated at 64 x 64 and subsampled [::kc, ::kc]): 28 to 32 of 32
  Gaussian ICs leave any sensible range within 1 to 4 steps at every kc (A and B overshoot, then oscillate in sign
  and blow up to inf); Fourier ICs stay bounded at kc = 2 (all regimes) and for bubbles at kc = 4 (32 / 32) and
  kc = 8 (13 / 32), and blow up otherwise. Following the
  brief, the scheme and dt are not changed: the network is built for a capped box A in [-2, 3], B in [-2, 3]
  (GS_CAP), which contains every state the stable trajectories visit and every state of the failing trajectories
  before they leave it. Inside the box the per-step criterion is verified; when and how the scheme leaves the box
  is recorded (scheme_stability).
* Lattices: the phase 2 rule (gray_scott_wsp.choose_lattices), E = dt (max|A| h_B^2 / 4 + h^2 / 16)
  <= 0.5 * 1e-6 * 0.25, hinge count minimised, densities rounded up to multiples of 10, now with the larger box and
  larger dt. The hinge count grows like sqrt(dt) times the box size.

Gray-Scott grid-only variant (PLAN.md, added 2026-11-27 after this build): grid 64 / kc, dx = kc / 32, dt = 1,
10 sub-steps per snapshot, the phase 2 box A in [-0.5, 1.7], B in [-0.7, 2.2] and the phase 2 lattice rule (at dt = 1
and this box: m_B = 2930, m = 920, i.e. the phase 2 hinge banks 8,497 + 6,477 + 6,477). Only the 3x3 linear conv
changes with kc (r = d dt / dx^2 drops by kc^2). The probe (gs_probe(.., variant="grid-only"), the same seeds as the
grid-and-time probe) found the scheme stable on all 64 ICs for every (kc, regime), with all states inside the phase 2
box (A in [-0.35, 1.25], B in [-0.25, 2.06]), so the box was not widened. kc = 1 with variant="grid-only" returns the
phase 2 network bit for bit.

    net = make_gray_scott_net(f, kill, kc, variant="grid-only")    # one forward = gray_scott_step at dx = kc/32, dt = 1
    arch = gs_build_model(kc, variant="grid-only")                 # approach 5 architecture
    uv run python -m src.build.coarsening_wsp probe --variant grid-only --ks 2,4,8 --out DIR
    uv run python -m src.build.coarsening_wsp verify --case gray_scott --variant grid-only --ks 8 --out DIR

Verification (own inputs only, never data/): Fisher-KPP ICs initial_conditions(10000 + kc, 64)[:, ::4 kc], their
coarse rollouts to t = 1 and 256 uniform states; Gray-Scott ICs from ic_gaussians / ic_fourier at n = 64 with
default_rng(10000 + 1000 kc + 10 r), subsampled [::kc, ::kc], their coarse rollouts over 1000 time units (states
inside the box, i.e. before the scheme leaves it) and 64 uniform box states.

Usage:
    uv run python -m src.build.coarsening_wsp verify --case fisher_kpp --ks 2,4,8 --out DIR
    uv run python -m src.build.coarsening_wsp verify --case gray_scott --ks 2 --regimes maze --out DIR
    uv run python -m src.build.coarsening_wsp probe --ks 2,4,8 --out DIR
    uv run python -m src.build.coarsening_wsp record --verified DIR [--build-meta JSON] [--no-runs]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.build import fisher_kpp_wsp as fkw
from src.build import gray_scott_wsp as gsw
from src.eval.metrics import nrmse_per_time
from src.reference.coarse_scheme import fisher_kpp_rollout, fisher_kpp_stability, fisher_kpp_step, gray_scott_step

ROOT = Path(__file__).resolve().parents[2]
DETAIL = ROOT / "results" / "coarsening" / "phase3_build.jsonl"
KS = (2, 4, 8)
TOL = 1e-6

# ================================================================ Fisher-KPP
FK_NX1, FK_DT1, FK_T = 256, 0.005, 1.0
FK_RANGE = (0.0, 1.0)
FK_SEED, FK_N_IC, FK_N_UNI = 10000, 64, 256      # ICs: seed FK_SEED + kc; uniform: FK_SEED + 100 + kc


def fk_setup(kc: int) -> dict:
    nx = FK_NX1 // kc
    dt = FK_DT1 * kc
    return {"grid": nx, "dx": kc / FK_NX1, "dt": dt, "n_steps": round(FK_T / dt), "fine_stride": 4 * kc}


def fk_intervals(rho: float, kc: int) -> int:
    return fkw.choose_intervals(rho, fk_setup(kc)["dt"])


def make_fisher_kpp_net(nu: float, rho: float, kc: int, dtype=torch.float64) -> fkw.FisherKPPNet:
    s = fk_setup(kc)
    return fkw.make_net(nu, rho, dx=s["dx"], dt=s["dt"], dtype=dtype)


@torch.no_grad()
def fk_verify(nu: float, rho: float, kc: int) -> dict:
    from src.reference.generate_fisher_kpp import initial_conditions  # own seeds only
    s = fk_setup(kc)
    nx, dx, dt, n = s["grid"], s["dx"], s["dt"], s["n_steps"]
    kk = fk_intervals(rho, kc)
    h = (FK_RANGE[1] - FK_RANGE[0]) / kk
    u0 = np.asarray(initial_conditions(FK_SEED + kc, FK_N_IC), dtype=np.float64)[:, ::s["fine_stride"]]
    assert u0.shape == (FK_N_IC, nx)
    ref = fisher_kpp_rollout(u0, nu, rho, dx, dt, n)
    uni = np.random.default_rng(FK_SEED + 100 + kc).uniform(*FK_RANGE, (FK_N_UNI, nx))
    states = np.concatenate([ref.reshape(-1, nx), uni], 0)
    target = fisher_kpp_step(states, nu, rho, dx, dt)
    rms_min = float(np.sqrt(np.mean(target**2, axis=-1)).min())
    stab = fisher_kpp_stability(nu, rho, dx, dt)
    stab["monotone_coefficient_min"] = 1.0 - 2.0 * stab["diffusion_number"] - stab["reaction_number"]
    out = {"case": "fisher_kpp", "nu": nu, "rho": rho, "kc": kc, **s, "n_intervals": kk, "n_breakpoints": kk + 1,
           "hidden": kk + 2, "h": h, "bound_step_abs": dt * rho * h**2 / 4, "rms_target_min": rms_min,
           "rms_floor_ok": rms_min >= fkw.RMS_FLOOR, "n_states": int(states.shape[0]),
           "scheme_range": [float(ref.min()), float(ref.max())], "scheme_finite": bool(np.isfinite(ref).all()),
           "scheme_stability": stab,
           "seeds": {"ic": FK_SEED + kc, "uniform": FK_SEED + 100 + kc}}
    out["bound_step_nrmse"] = out["bound_step_abs"] / rms_min
    for name, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
        net = make_fisher_kpp_net(nu, rho, kc, dtype)
        pred = net(torch.as_tensor(states, dtype=dtype)[:, None, :])[:, 0, :].double().numpy()
        per = nrmse_per_time(pred[:, None, :], target[:, None, :])[:, 0]
        roll = fkw.net_rollout(net, u0, n, dtype)
        per_t = nrmse_per_time(roll[:, 1:], ref[:, 1:])
        out[name] = {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
                     "abs_step_err_max": float(np.abs(pred - target).max()),
                     "nrmse_rollout": float(per_t.mean()), "nrmse_rollout_final_step": float(per_t[:, -1].mean()),
                     "nrmse_rollout_max": float(per_t.max()),
                     "rollout_min": float(roll.min()), "rollout_max": float(roll.max()),
                     "finite": bool(np.isfinite(roll).all())}
    f64 = out["float64"]
    out["criterion_met"] = bool(out["rms_floor_ok"] and f64["nrmse_step_max"] < TOL and f64["finite"]
                                and f64["rollout_min"] >= FK_RANGE[0] - 1e-12
                                and f64["rollout_max"] <= FK_RANGE[1] + 1e-12)
    return out


@torch.no_grad()
def fk_inspect(nu: float, rho: float, kc: int) -> dict:
    s = fk_setup(kc)
    net = make_fisher_kpp_net(nu, rho, kc)
    kk = net.conv1.out_channels - 2
    r, a = nu * s["dt"] / s["dx"] ** 2, rho * s["dt"]
    w1 = net.conv1.weight.numpy()[:, 0, :]
    b1 = net.conv1.bias.numpy()
    w2 = net.conv2.weight.numpy()[0, :, 0]
    x = fkw.breakpoints(kk)
    kernel = w1[0]
    return {
        "r": r, "rho_dt": a, "conv1_ch0_kernel": kernel.tolist(),
        "ch0_plus_identity_minus_[0,dt*rho,0]": (kernel + np.array([0.0, 1.0 - a, 0.0])).tolist(),
        "[r,1-2r,r]": [r, 1 - 2 * r, r],
        "stencil_matches": bool(np.allclose(kernel + np.array([0.0, 1.0 - a, 0.0]), [r, 1 - 2 * r, r], rtol=0,
                                            atol=1e-15)),
        "ch1_is_minus_ch0": bool(np.array_equal(w1[1], -w1[0])),
        "hinge_kernels_all_[0,1,0]": bool(np.all(w1[2:] == np.array([0.0, 1.0, 0.0]))),
        "hinge_biases_equal_minus_breakpoints": bool(np.allclose(b1[2:], -x[:-1], rtol=0, atol=1e-15)),
        "n_breakpoints": int(x.size), "breakpoint_spacing": float(np.diff(x).mean()),
        "breakpoint_spacing_minmax": [float(np.diff(x).min()), float(np.diff(x).max())],
        "conv2_linear_ch0_ch1": w2[:2].tolist(),
        "conv2_hinge_distinct_values": sorted(set(np.round(w2[2:], 15).tolist())),
        "expected_-dt*rho*[h,2h]": [-a / kk, -2 * a / kk], "conv2_bias": float(net.conv2.bias.item()),
    }


def fk_timing(nu: float, rho: float, kc: int, device: str, dtype, batch: int, reps: int = 5) -> float:
    s = fk_setup(kc)
    net = make_fisher_kpp_net(nu, rho, kc).to(device=device, dtype=dtype)
    u0 = torch.rand(batch, 1, s["grid"], dtype=dtype, device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    best = float("inf")
    with torch.no_grad():
        for rep in range(reps + 1):
            u = u0
            sync()
            t0 = time.perf_counter()
            for _ in range(s["n_steps"]):
                u = net(u)
            sync()
            if rep > 0:
                best = min(best, time.perf_counter() - t0)
    return best / FK_T


def fk_memory_mb(net, nx: int, batch: int = 1, bytes_per: int = 4) -> float:
    total, _ = fkw.count_params(net)
    h = net.conv1.out_channels
    return (total + batch * (nx + (nx + 2) + 2 * h * nx + nx)) * bytes_per / 2**20


# ================================================================ Gray-Scott
GS_N1, GS_L, GS_SNAPSHOT, GS_T = 64, 2.0, 10.0, 1000.0
GS_DT = {2: 2.0, 4: 5.0, 8: 10.0}
GS_CAP = ((-2.0, 3.0), (-2.0, 3.0))                 # documented cap (brief): A in [-2, 3], B in [-2, 3]
GS_BOX = {2: GS_CAP, 4: GS_CAP, 8: GS_CAP}          # every (kc, regime) has ICs on which the scheme fails
# Grid-only variant (PLAN.md, added after the phase 3 build): grid 64 / kc, dt = 1, 10 sub-steps per snapshot,
# phase 2 box and lattice rule. kc = 1 gives exactly the phase 2 network.
GS_VARIANTS = ("grid-and-time", "grid-only")
GS_BOX_P2 = (tuple(gsw.A_RANGE), tuple(gsw.B_RANGE))
GS_BOX_GRIDONLY = {1: GS_BOX_P2, 2: GS_BOX_P2, 4: GS_BOX_P2, 8: GS_BOX_P2}
DETAIL_GRIDONLY = ROOT / "results" / "coarsening" / "phase3_build_gridonly.jsonl"
GS_SEED, GS_NG, GS_NF, GS_NU = 10000, 8, 8, 64      # seed GS_SEED + 1000 kc + 10 r (+1 for uniform states)
GS_PROBE_SEED, GS_PROBE_N = 30000, 32               # seed GS_PROBE_SEED + 100 kc + r
BLOWUP = 1e6


def gs_setup(kc: int, variant: str = "grid-and-time") -> dict:
    """variant "grid-and-time" (default): dt = GS_DT[kc], cap box; "grid-only": dt = 1, phase 2 box."""
    n = GS_N1 // kc
    if variant == "grid-and-time":
        dt, box = GS_DT[kc], GS_BOX[kc]
    elif variant == "grid-only":
        dt, box = 1.0, GS_BOX_GRIDONLY[kc]
    else:
        raise ValueError(f"unknown variant {variant!r}, expected one of {GS_VARIANTS}")
    return {"grid": n, "dx": GS_L / n, "dt": dt, "substeps": round(GS_SNAPSHOT / dt), "n_steps": round(GS_T / dt),
            "box": box, "variant": variant}


def gs_lattices(kc: int, variant: str = "grid-and-time") -> tuple[int, int]:
    s = gs_setup(kc, variant)
    return gsw.choose_lattices(s["dt"], *s["box"])


def gs_build_model(kc: int, variant: str = "grid-and-time") -> gsw.GrayScottNet:
    """Architecture only (PyTorch default init), same widths as make_gray_scott_net(.., kc, variant=variant)."""
    return gsw.build_model(*gs_lattices(kc, variant), *gs_setup(kc, variant)["box"])


def make_gray_scott_net(f: float, kill: float, kc: int, dtype=torch.float64,
                        variant: str = "grid-and-time") -> gsw.GrayScottNet:
    s = gs_setup(kc, variant)
    m_b, m = gs_lattices(kc, variant)
    return gsw.make_net(f, kill, m_b, m, dtype=dtype, dx=s["dx"], dt=s["dt"], a_range=s["box"][0],
                        b_range=s["box"][1])


def gs_ics(seed: int, f: float, kill: float, kc: int, n_g: int, n_f: int) -> np.ndarray:
    from src.reference.exponax_gray_scott import ic_fourier, ic_gaussians  # own seeds only
    rng = np.random.default_rng(seed)
    ics = [ic_gaussians(rng, GS_N1) for _ in range(n_g)] + [ic_fourier(rng, GS_N1, f, kill) for _ in range(n_f)]
    return np.stack(ics).astype(np.float64)[:, :, ::kc, ::kc]


def outside(x: np.ndarray, box) -> np.ndarray:
    """x: (..., 2, n, n). True where the state is not finite, |x| > BLOWUP or outside the box."""
    with np.errstate(invalid="ignore"):
        mn, mx = x.min((-2, -1)), x.max((-2, -1))
        bad = ~(np.isfinite(mn) & np.isfinite(mx)).all(-1)
        bad |= (mn[..., 0] < box[0][0]) | (mx[..., 0] > box[0][1]) | (mn[..., 1] < box[1][0]) | (mx[..., 1] > box[1][1])
    return bad


def violation(x: np.ndarray, box) -> str:
    """Which bound a single state (2, n, n) violates first, e.g. 'B>3.0' or 'nonfinite'."""
    if not np.isfinite(x).all():
        return "nonfinite"
    v = []
    for c, nm in enumerate("AB"):
        if x[c].min() < box[c][0]:
            v.append(f"{nm}<{box[c][0]}({x[c].min():.3g})")
        if x[c].max() > box[c][1]:
            v.append(f"{nm}>{box[c][1]}({x[c].max():.3g})")
    return " ".join(v)


def gs_probe(regime: str, kc: int, variant: str = "grid-and-time") -> dict:
    """Stream the NumPy coarse scheme on 32 Gaussian + 32 Fourier ICs over 1000 time units; per IC the first step
    outside the box, the first step with |x| > BLOWUP or non-finite, and the range visited before leaving.
    Also the range visited by all trajectories (before they leave the box), for widening the box if needed."""
    s = gs_setup(kc, variant)
    f, kill = gsw.REGIMES[regime]
    ri = list(gsw.REGIMES).index(regime)
    seed = GS_PROBE_SEED + 100 * kc + ri
    x0 = gs_ics(seed, f, kill, kc, GS_PROBE_N, GS_PROBE_N)
    box, nst = s["box"], s["n_steps"]
    nic = len(x0)
    a, b = x0[:, 0].copy(), x0[:, 1].copy()
    lo, hi = np.full((nic, 2), np.inf), np.full((nic, 2), -np.inf)
    t_exit, t_blow = np.full(nic, -1), np.full(nic, -1)
    how = [""] * nic
    with np.errstate(all="ignore"):
        for t in range(nst + 1):
            x = np.stack([a, b], 1)
            out = outside(x, box)
            for i in np.nonzero(out & (t_exit < 0))[0]:
                t_exit[i], how[i] = t, violation(x[i], box)
            blow = ~np.isfinite(x).all((1, 2, 3)) | (np.nan_to_num(np.abs(x), nan=np.inf).max((1, 2, 3)) > BLOWUP)
            t_blow[blow & (t_blow < 0)] = t
            ins = t_exit < 0
            lo[ins] = np.minimum(lo[ins], x[ins].min((2, 3)))
            hi[ins] = np.maximum(hi[ins], x[ins].max((2, 3)))
            if t < nst:
                a, b = gray_scott_step(a, b, gsw.D_A, gsw.D_B, f, kill, s["dx"], s["dt"])

    def fam(sl):
        te, tb, ok = t_exit[sl], t_blow[sl], t_exit[sl] < 0
        hw = [h.split("(")[0] for h, o in zip(how[sl], ok) if not o]
        d = {"n": int(te.size), "n_leave_box": int((~ok).sum()),
             "n_blowup": int((tb >= 0).sum())}
        if (~ok).any():
            d["leave_box_time"] = {q: float(np.quantile(te[~ok], p) * s["dt"]) for q, p in
                                   (("min", 0), ("median", 0.5), ("max", 1))}
            d["first_violation_counts"] = {v: hw.count(v) for v in sorted(set(hw))}
        if (tb >= 0).any():
            d["blowup_time_median"] = float(np.median(tb[tb >= 0]) * s["dt"])
        if ok.any():
            d["range_stable_trajectories"] = {"A": [float(lo[sl][ok, 0].min()), float(hi[sl][ok, 0].max())],
                                              "B": [float(lo[sl][ok, 1].min()), float(hi[sl][ok, 1].max())]}
        return d

    g, fo = slice(0, GS_PROBE_N), slice(GS_PROBE_N, None)
    seen = np.isfinite(lo).all(1)
    return {"kind": "probe", "case": "gray_scott", "regime": regime, "kc": kc, "variant": variant, "dt": s["dt"],
            "grid": s["grid"], "box": box,
            "range_all_before_exit": {"A": [float(lo[seen, 0].min()), float(hi[seen, 0].max())],
                                      "B": [float(lo[seen, 1].min()), float(hi[seen, 1].max())]}, "seed": seed, "horizon_time_units": GS_T, "gaussian": fam(g), "fourier": fam(fo),
            "stable": bool((t_exit < 0).all())}


@torch.no_grad()
def net_apply(net, x: np.ndarray, dtype, chunk: int) -> np.ndarray:
    dev = next(net.parameters()).device
    return np.concatenate([net(torch.as_tensor(x[i:i + chunk], dtype=dtype).to(dev)).cpu().double().numpy()
                           for i in range(0, len(x), chunk)], 0)


GS_CHUNK_ELEMS = 3e8           # hidden activations per forward chunk; verify --chunk-elems lowers it (memory)


def gs_chunk(net, n: int) -> int:
    return max(1, int(GS_CHUNK_ELEMS // ((net.sq.out_channels + net.prod.out_channels) * n * n)))


def per_sample_nrmse(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((p - r) ** 2, axis=(1, 2, 3)) / np.mean(r**2, axis=(1, 2, 3)))


@torch.no_grad()
def gs_rollout_compare(net, x0, traj, s_exit, s, dtype, chunk) -> dict:
    """Network rollout vs the stored NumPy coarse rollout traj (n_steps + 1, n_ic, 2, n, n). Errors at step t are
    taken only for ICs whose scheme state at t is still inside the box (t < s_exit)."""
    nst, box, nic = s["n_steps"], s["box"], len(x0)
    n_exit = np.full(nic, nst + 1)
    err = np.full((nst + 1, nic), np.nan)
    vr = np.full((nst + 1, nic), np.nan)
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for c0 in range(0, nic, chunk):
        idx = np.arange(c0, min(c0 + chunk, nic))
        u = torch.as_tensor(x0[idx], dtype=dtype).to(next(net.parameters()).device)
        for t in range(1, nst + 1):
            u = net(u)
            p = u.cpu().double().numpy()
            out = outside(p, box)
            for j in np.nonzero(out)[0]:
                n_exit[idx[j]] = min(n_exit[idx[j]], t)
            valid = t < s_exit[idx]
            if valid.any():
                pv, rv = p[valid], traj[t, idx[valid]]
                err[t, idx[valid]] = per_sample_nrmse(pv, rv)
                vr[t, idx[valid]] = gsw.vrmse_per_sample(pv, rv)
                okn = valid & ~out
                if okn.any():
                    lo = np.minimum(lo, p[okn].min((0, 2, 3)))
                    hi = np.maximum(hi, p[okn].max((0, 2, 3)))
            if np.all((t >= s_exit[idx]) & (t >= n_exit[idx])):
                break
    cps = {}
    for snap in (1, 10, 100):
        t = snap * s["substeps"]
        if t <= nst:
            v = ~np.isnan(err[t])
            cps[str(snap)] = {"n_ic": int(v.sum()), "nrmse": float(np.nanmean(err[t])) if v.any() else None,
                              "vrmse": float(np.nanmean(vr[t])) if v.any() else None}
    stable = s_exit > nst
    return {"checkpoints_snapshot": cps, "nrmse_rollout": float(np.nanmean(err[1:])),
            "nrmse_rollout_max": float(np.nanmax(err[1:])), "n_compared": int((~np.isnan(err)).sum()),
            "net_exit_step": n_exit.tolist(), "net_range_inside": {"A": [lo[0], hi[0]], "B": [lo[1], hi[1]]},
            "stable_ics_inside_box": bool((n_exit[stable] > nst).all()),
            "exit_steps_match": bool((n_exit[~stable] == s_exit[~stable]).all()),
            "n_exit_mismatch": int((n_exit[~stable] != s_exit[~stable]).sum())}


@torch.no_grad()
def gs_verify(regime: str, kc: int, log=print, variant: str = "grid-and-time", step_states: str = "all",
              f32_device: str = "cpu") -> dict:
    """step_states "all": every rollout state inside the box enters the per-step check; "check": only the phase 2
    subset gsw.CHECK_STEPS (steps 0..20 and every 25th), to save time on the larger grids. The rollout comparison
    always covers every step."""
    s = gs_setup(kc, variant)
    f, kill = gsw.REGIMES[regime]
    ri = list(gsw.REGIMES).index(regime)
    n, nst, box = s["grid"], s["n_steps"], s["box"]
    m_b, m = gs_lattices(kc, variant)
    t0 = time.perf_counter()
    seed = GS_SEED + 1000 * kc + 10 * ri
    x0 = gs_ics(seed, f, kill, kc, GS_NG, GS_NF)
    nic = len(x0)
    traj = np.empty((nst + 1,) + x0.shape)
    traj[0] = x0
    a, b = x0[:, 0].copy(), x0[:, 1].copy()
    with np.errstate(all="ignore"):
        for t in range(nst):
            a, b = gray_scott_step(a, b, gsw.D_A, gsw.D_B, f, kill, s["dx"], s["dt"])
            traj[t + 1] = np.stack([a, b], 1)
    out = outside(traj, box)                                   # (nst + 1, nic)
    s_exit = np.where(out.any(0), out.argmax(0), nst + 1)
    how = [violation(traj[s_exit[i], i], box) if s_exit[i] <= nst else "" for i in range(nic)]
    rng = np.random.default_rng(seed + 1)
    uni = np.stack([rng.uniform(*box[0], (GS_NU, n, n)), rng.uniform(*box[1], (GS_NU, n, n))], 1)
    if step_states == "all":
        states = np.concatenate([traj[:s_exit[i], i] for i in range(nic)] + [uni], 0)
    else:
        states = np.concatenate([traj[[t for t in gsw.CHECK_STEPS if t < s_exit[i]], i] for i in range(nic)] + [uni], 0)
    target = np.stack(gray_scott_step(states[:, 0], states[:, 1], gsw.D_A, gsw.D_B, f, kill, s["dx"], s["dt"]), 1)
    rms_min = float(np.sqrt(np.mean(target**2, axis=(1, 2, 3))).min())
    bound = gsw.step_error_bound(m_b, m, s["dt"], *box)
    res = {"case": "gray_scott", "regime": regime, "f": f, "kill": kill, "kc": kc, "variant": variant,
           "step_states": step_states, "float32_device": f32_device,
           **{key: s[key] for key in ("grid", "dx", "dt", "substeps", "n_steps")}, "box": box,
           "m_b": m_b, "m": m, "h_B": 1 / m_b, "h": 1 / m, "n_states": int(len(states)),
           "n_states_rollout": int(len(states) - GS_NU), "states_in_box": bool(~outside(states, box).any()),
           "rms_target_min": rms_min, "rms_floor_ok": rms_min >= gsw.RMS_FLOOR, "bound_step_abs": bound,
           "bound_step_nrmse": bound / rms_min, "seeds": {"ic": seed, "uniform": seed + 1},
           "scheme_exit_step": s_exit.tolist(), "scheme_exit_how": how,
           "scheme_exit_time_gauss": [float(v * s["dt"]) if v <= nst else None for v in s_exit[:GS_NG]],
           "scheme_exit_time_fourier": [float(v * s["dt"]) if v <= nst else None for v in s_exit[GS_NG:]]}
    log(f"[{regime} k{kc}] scheme done ({time.perf_counter() - t0:.0f} s), {len(states)} states, exits {s_exit.tolist()}")
    for dname, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
        net = make_gray_scott_net(f, kill, kc, dtype, variant=variant)
        if dtype == torch.float32 and f32_device != "cpu":    # float32 on PyTorch CPU is 3-4x slower than float64 here
            net = net.to(f32_device)
        chunk = gs_chunk(net, n)
        pred = net_apply(net, states, dtype, chunk)
        per = per_sample_nrmse(pred, target)
        r = {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
             "abs_step_err_max": float(np.abs(pred - target).max()),
             "nrmse_step_max_rollout_states": float(per[:-GS_NU].max()) if len(per) > GS_NU else None,
             "nrmse_step_max_uniform_states": float(per[-GS_NU:].max())}
        log(f"[{regime} k{kc} {dname}] step check ({time.perf_counter() - t0:.0f} s): {json.dumps(r)}")
        r["rollout"] = gs_rollout_compare(net, x0, traj, s_exit, s, dtype, chunk)
        log(f"[{regime} k{kc} {dname}] rollout ({time.perf_counter() - t0:.0f} s): {json.dumps(r['rollout'])}")
        res[dname] = r
    f64 = res["float64"]
    res["criterion_met"] = bool(res["states_in_box"] and res["rms_floor_ok"] and f64["nrmse_step_max"] < TOL
                                and f64["rollout"]["stable_ics_inside_box"] and f64["rollout"]["exit_steps_match"])
    res["verify_seconds"] = time.perf_counter() - t0
    return res


@torch.no_grad()
def gs_inspect(regime: str, kc: int, variant: str = "grid-and-time") -> dict:
    s = gs_setup(kc, variant)
    f, kill = gsw.REGIMES[regime]
    dt, dx, box = s["dt"], s["dx"], s["box"]
    m_b, m = gs_lattices(kc, variant)
    net = make_gray_scott_net(f, kill, kc, variant=variant)
    r = gsw.derived_ranges(*box)
    ra, rb = gsw.D_A * dt / dx**2, gsw.D_B * dt / dx**2
    lap = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    wl = net.lin.weight.numpy()
    w_sq, b_sq = net.sq.weight.numpy()[:, :, 0, 0], net.sq.bias.numpy()
    w_mix = net.mix.weight.numpy()[:, :, 0, 0]
    w_prod, b_prod = net.prod.weight.numpy()[:, :, 0, 0], net.prod.bias.numpy()
    w_out = net.out.weight.numpy()[:, :, 0, 0]
    k_s = gsw.bank(*r["s"], m)[0].size
    bp_b = np.unique(np.round(-b_sq[2:] / w_sq[2:, 1], 12))
    bp_sd = np.unique(np.round(np.concatenate([-b_prod[:k_s] / w_prod[:k_s, 0], -b_prod[k_s:] / w_prod[k_s:, 1]]), 12))

    def q_net(bv, chunk=2000):                       # chunked: hidden width x points can be large
        res = []
        for i in range(0, bv.size, chunk):
            x = torch.zeros(1, 2, 1, bv[i:i + chunk].size, dtype=torch.float64)
            x[0, 1, 0] = torch.as_tensor(bv[i:i + chunk])
            sd = net.mix(torch.relu(net.sq(x)))[0, :, 0].numpy()
            res.append((sd[0] - sd[1]) / 2.0)
        return np.concatenate(res)

    def aq_net(av, qv, chunk=2000):
        res = []
        for i in range(0, av.size, chunk):
            a_, q_ = av[i:i + chunk], qv[i:i + chunk]
            sd = torch.as_tensor(np.stack([a_ + q_, a_ - q_])[None, :, None, :])
            res.append(-net.out(torch.relu(net.prod(sd)))[0, 0, 0].numpy())
        return np.concatenate(res)

    xb = gsw.bank_breakpoints(*r["B"], m_b)
    mid = (xb[1:] + xb[:-1]) / 2
    rng = np.random.default_rng(GS_SEED + 999)
    av, qv = rng.uniform(*r["A"], 20000), rng.uniform(*r["q"], 20000)
    vals = np.concatenate([p.numpy().ravel() for p in net.parameters()])
    centre = (lap == -4)
    return {
        "regime": regime, "kc": kc, "variant": variant, "r_A": ra, "r_B": rb,
        "lin_kernel_A_from_A": wl[0, 0].tolist(), "lin_kernel_B_from_B": wl[1, 1].tolist(),
        "lin_kernel_A_plus_dt_f_centre_over_r_A": ((wl[0, 0] + dt * f * centre) / ra).tolist(),
        "lin_stencils_exact": bool(np.allclose(wl[0, 0], ra * lap - dt * f * centre, rtol=0, atol=1e-15)
                                   and np.allclose(wl[1, 1], rb * lap - dt * (f + kill) * centre, rtol=0, atol=1e-15)),
        "lin_cross_kernels_zero": bool((wl[0, 1] == 0).all() and (wl[1, 0] == 0).all()),
        "lin_bias": net.lin.bias.numpy().tolist(), "expected_lin_bias": [dt * f, 0.0],
        "sq_A_pair_weights": w_sq[:2].tolist(),
        "sq_B_hinge_weights_distinct": sorted(set(w_sq[2:, 1].tolist())),
        "sq_B_hinges_read_A": bool((w_sq[2:, 0] != 0).any()),
        "B_breakpoints_n": int(bp_b.size), "B_breakpoints_first_last": [float(bp_b[0]), float(bp_b[-1])],
        "B_breakpoint_spacing_minmax": [float(np.diff(bp_b).min()), float(np.diff(bp_b).max())],
        "mix_weights_distinct": sorted(set(np.round(w_mix.ravel(), 15).tolist())),
        "expected_mix": [-1.0, -2.0 / m_b, -1.0 / m_b, 0.0, 1.0 / m_b, 2.0 / m_b, 1.0],
        "prod_weights_distinct": sorted(set(w_prod.ravel().tolist())),
        "sd_breakpoints_n": int(bp_sd.size), "sd_breakpoints_first_last": [float(bp_sd[0]), float(bp_sd[-1])],
        "sd_breakpoint_spacing_minmax": [float(np.diff(bp_sd).min()), float(np.diff(bp_sd).max())],
        "out_weights_distinct": sorted(set(np.round(w_out.ravel(), 15).tolist())),
        "expected_out": [-dt / (2 * m), -dt / (4 * m), 0.0, dt / (4 * m), dt / (2 * m)],
        "all_biases_out_mix_zero": bool((net.mix.bias == 0).all() and (net.out.bias == 0).all()),
        "n_distinct_values_all_params": int(np.unique(np.round(vals, 14)).size), "n_params": int(vals.size),
        "q_err_at_breakpoints_max": float(np.abs(q_net(xb) - xb**2).max()),
        "q_err_at_midpoints_minmax": [float((q_net(mid) - mid**2).min()), float((q_net(mid) - mid**2).max())],
        "q_err_theory_midpoint_h2_over_4": 0.25 / m_b**2,
        "dtAq_err_random_maxabs": float(np.abs(aq_net(av, qv) - dt * av * qv).max()),
        "dtAq_err_theory_bound_dt_h2_over_16": dt / (16 * m**2),
        "dtAq_err_at_A0_or_q0_maxabs": float(max(np.abs(aq_net(np.zeros(1000), qv[:1000])).max(),
                                                 np.abs(aq_net(av[:1000], np.zeros(1000))).max())),
    }


def gs_timing(f: float, kill: float, kc: int, device: str, dtype, batch: int, steps: int = 10, reps: int = 3,
              variant: str = "grid-and-time") -> float:
    s = gs_setup(kc, variant)
    net = make_gray_scott_net(f, kill, kc, variant=variant).to(device=device, dtype=dtype)
    u0 = torch.rand(batch, 2, s["grid"], s["grid"], dtype=dtype, device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    best = float("inf")
    with torch.no_grad():
        for rep in range(reps + 1):
            u = u0
            sync()
            t0 = time.perf_counter()
            for _ in range(steps):
                u = net(u)
            sync()
            if rep > 0:
                best = min(best, time.perf_counter() - t0)
    return best / (steps * s["dt"])


def gs_memory_mb(net, n: int, batch: int = 1, bytes_per: int = 4) -> float:
    """Analytic upper bound as in gray_scott_wsp.memory_mb, on an n x n grid."""
    total, _ = gsw.count_params(net)
    h1, h2 = net.sq.out_channels, net.prod.out_channels
    acts = batch * (2 * n * n + 2 * (n + 2) ** 2 + 2 * n * n + h1 * n * n + 2 * n * n + h2 * n * n + 3 * 2 * n * n)
    return (total + acts) * bytes_per / 2**20


# ================================================================ driver
FK_PAIRS = fkw.PAIRS
LLM_DEFAULT = {"model_id": "claude-opus-5-5", "effort": "not exposed to the session",
               "max_tokens": "not exposed to the session", "claude_code_version": "2.1.326",
               "plan": "subscription (ANTHROPIC_API_KEY unset)", "tools": "enabled (build session)",
               "date": "2026-11-27"}


def cmd_verify(args):
    global GS_CHUNK_ELEMS
    GS_CHUNK_ELEMS = args.chunk_elems
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)
    for kc in [int(v) for v in args.ks.split(",")]:
        if args.case == "fisher_kpp":
            for nu, rho in FK_PAIRS:
                v = fk_verify(nu, rho, kc)
                (out / f"fk_k{kc}_nu{nu}_rho{rho}.json").write_text(json.dumps(v))
                log(f"fk k{kc} nu{nu} rho{rho}: K={v['n_intervals']} criterion={v['criterion_met']} "
                    f"step_max64={v['float64']['nrmse_step_max']:.2e} step_max32={v['float32']['nrmse_step_max']:.2e} "
                    f"roll64={v['float64']['nrmse_rollout']:.2e} range={v['float64']['rollout_min']:.3g}.."
                    f"{v['float64']['rollout_max']:.3g} rms_min={v['rms_target_min']:.3f}")
        else:
            for name in args.regimes.split(","):
                v = gs_verify(name, kc, log, variant=args.variant, step_states=args.step_states,
                              f32_device=args.f32_device)
                (out / f"gs_k{kc}_{name}{_vsuffix(args.variant)}.json").write_text(json.dumps(v))
                log(f"gs k{kc} {name}: criterion={v['criterion_met']} step_max64={v['float64']['nrmse_step_max']:.2e}"
                    f" ({v['verify_seconds']:.0f} s)")


def cmd_probe(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for kc in [int(v) for v in args.ks.split(",")]:
        for name in args.regimes.split(","):
            p = gs_probe(name, kc, args.variant)
            (out / f"probe_k{kc}_{name}{_vsuffix(args.variant)}.json").write_text(json.dumps(p))
            print(json.dumps(p), flush=True)


def _vsuffix(variant: str) -> str:
    return "" if variant == "grid-and-time" else "_gridonly"


def _compact_wall(w: dict) -> dict:
    return {key: float(f"{v:.4g}") for key, v in w.items()}


def _g(x, n=3):
    return None if x is None else float(f"{x:.{n}g}")


def compact(rec: dict) -> dict:
    """Shrink a record for results/runs.jsonl (1 MB pre-commit limit); everything else is in the detail file."""
    r = dict(rec)
    r.pop("scheme_exit_time_verification", None)
    for key in ("nrmse_step_vs_coarse", "nrmse_step_vs_coarse_max", "nrmse_step_vs_coarse_max_float32",
                "nrmse_rollout_vs_coarse", "nrmse_rollout_vs_coarse_float32", "flops_per_time_unit",
                "flops_per_time_unit_nonzero_only", "peak_memory_mb"):
        r[key] = _g(r[key], 4)
    ap = r["approximation"]
    if "box" in ap:
        r["approximation"] = {"box_A_B": [ap["box"]["A"], ap["box"]["B"]], "m_B": ap["m_B"], "m_sd": ap["m_sd"],
                              "bound_step_abs": _g(ap["bound_step_abs"])}
    else:
        r["approximation"] = {"u2_range": ap["range"], "h": _g(ap["h"], 4), "bound_step_abs": _g(ap["bound_step_abs"])}
    r.pop("flops_method", None)
    r["flops_method"] = "analytic, dense; see detail"
    r["peak_memory_method"] = "analytic, batch 1, float32"
    w = r.get("wallclock_s_per_time_unit") or {}
    r["wallclock_s_per_time_unit"] = {key: w[key] for key in ("cpu_float32_batch1", "mps_float32_batch1",
                                                              "cpu_float64_batch1") if key in w}
    bc = r.get("build_cost") or {}
    r["build_cost"] = {"tokens": bc.get("tokens"), "session_wallclock_s": bc.get("session_wallclock_s_at_record"),
                       "iterations": bc.get("iterations"),
                       "note": bc.get("note", "shared by the 30 phase 3 approach-3 records; "
                                              "tokens filled from the transcript; details in detail file")}
    r["llm_settings"] = {"model_id": "claude-opus-5-5", "effort": "not exposed", "max_tokens": "not exposed",
                         "claude_code_version": "2.1.326", "plan": "subscription", "tools": "enabled",
                         "date": "2026-11-27"}
    s = r.get("scheme_stability") or {}
    if "range" in s:
        s = {key: (_g(v) if isinstance(v, float) else v) for key, v in s.items() if key != "range"}
    r["scheme_stability"] = s
    return r


def cmd_record(args):
    """Inspection, counts, FLOPs, memory and timing for every verified (case, kc, pair / regime); writes the full
    summary to results/coarsening/phase3_build.jsonl and one compact record to results/runs.jsonl."""
    from src.eval.records import append, hardware
    vdir = Path(args.verified)
    meta = json.loads(args.build_meta)
    bc = meta.get("build_cost")
    if bc and bc.get("session_start_utc"):                     # session wall-clock up to the record step
        import datetime as _dt
        start = _dt.datetime.fromisoformat(bc["session_start_utc"].replace("Z", "+00:00"))
        bc["session_wallclock_s_at_record"] = round((_dt.datetime.now(_dt.timezone.utc) - start).total_seconds())
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    hw = hardware() + f", torch {torch.__version__}; best of reps after warm-up; machine shared with other jobs"
    detail = Path(args.detail) if args.detail else DETAIL
    detail.parent.mkdir(parents=True, exist_ok=True)
    detail_rel = str(detail.relative_to(ROOT)) if detail.is_relative_to(ROOT) else str(detail)
    for p in sorted(vdir.glob("probe_*.json")):
        with detail.open("a") as fh:
            fh.write(p.read_text().strip() + "\n")
    for p in sorted(vdir.glob("fk_*.json")) + sorted(vdir.glob("gs_*.json")):
        v = json.loads(p.read_text())
        kc = v["kc"]
        if v["case"] == "fisher_kpp":
            nu, rho = v["nu"], v["rho"]
            net = make_fisher_kpp_net(nu, rho, kc)
            ins = fk_inspect(nu, rho, kc)
            fl = fkw.flops_per_point(net)
            per_unit = v["grid"] * v["n_steps"] / FK_T
            wall = {}
            if not args.no_timing:
                wall = {f"{d}_float32_batch{b}": fk_timing(nu, rho, kc, d, torch.float32, b) for d in devices
                        for b in (1, 64)}
                wall["cpu_float64_batch1"] = fk_timing(nu, rho, kc, "cpu", torch.float64, 1)
            mem = fk_memory_mb(net, v["grid"])
            hinges = {"u2": v["n_intervals"]}
            approx = {"function": "u^2", "range": list(FK_RANGE), "n_hinges": v["n_intervals"],
                      "n_breakpoints": v["n_breakpoints"], "h": v["h"], "bound_step_abs": v["bound_step_abs"],
                      "rms_target_min": v["rms_target_min"]}
            params = {"nu": nu, "rho": rho}
            test_case, stab = "fisher_kpp_1d", {
                "stable": bool(v["scheme_finite"] and v["scheme_range"][0] >= 0 and v["scheme_range"][1] <= 1),
                "diffusion_number": v["scheme_stability"]["diffusion_number"],
                "rho_dt": v["scheme_stability"]["reaction_number"], "range": v["scheme_range"]}
            extra = {"n_steps_to_t1": v["n_steps"]}
            arch = f"u + Conv1d({v['hidden']},1,1)(ReLU(Conv1d(1,{v['hidden']},3,circular)(u)))"
            roll64, roll32 = v["float64"]["nrmse_rollout"], v["float32"]["nrmse_rollout"]
            horizon = v["n_steps"] if v["criterion_met"] else None
        else:
            name, f, kill = v["regime"], v["f"], v["kill"]
            variant = v.get("variant", "grid-and-time")
            net = make_gray_scott_net(f, kill, kc, variant=variant)
            ins = gs_inspect(name, kc, variant) if (args.inspect_all or name == "maze") else None
            fl = gsw.flops_per_point(net)
            per_unit = v["grid"] ** 2 / v["dt"]
            wall = {}
            if not args.no_timing:
                wall = {f"{d}_float32_batch{b}": gs_timing(f, kill, kc, d, torch.float32, b, variant=variant)
                        for d in devices for b in (1, 8)}
                wall["cpu_float64_batch1"] = gs_timing(f, kill, kc, "cpu", torch.float64, 1, variant=variant)
            mem = gs_memory_mb(net, v["grid"])
            r = gsw.derived_ranges(*v["box"])
            kb = net.sq.out_channels - 2
            ks_, kd_ = gsw.bank(*r["s"], v["m"])[0].size, gsw.bank(*r["d"], v["m"])[0].size
            hinges = {"B2": kb, "s2": ks_, "d2": kd_}
            approx = {"box": {"A": list(v["box"][0]), "B": list(v["box"][1])},
                      "ranges_q_s_d": [list(r["q"]), list(r["s"]), list(r["d"])],
                      "m_B": v["m_b"], "m_sd": v["m"], "bound_step_abs": v["bound_step_abs"],
                      "rms_target_min": v["rms_target_min"]}
            params = {"regime": name, "f": f, "k": kill, "d_A": gsw.D_A, "d_B": gsw.D_B}
            pr_path = vdir / f"probe_k{kc}_{name}{_vsuffix(variant)}.json"
            pr = json.loads(pr_path.read_text()) if pr_path.exists() else None
            def fam(d):
                s_ = f"{d['n_leave_box']}/{d['n']} leave box"
                if d["n_leave_box"]:
                    s_ += f" (median t={d['leave_box_time']['median']:g}, first {d['leave_box_time']['min']:g})"
                    s_ += f", {d['n_blowup']} blow up"
                return s_
            stab = {"stable": pr["stable"] if pr else None,
                    "gaussian": fam(pr["gaussian"]) if pr else None, "fourier": fam(pr["fourier"]) if pr else None}
            extra = ({"variant": variant} if variant != "grid-and-time" else {}) | {
                     "substeps_per_snapshot": v["substeps"],
                     "scheme_exit_time_verification": {"gauss": v["scheme_exit_time_gauss"],
                                                       "fourier": v["scheme_exit_time_fourier"]}}
            arch = (f"x + Conv2d(2,2,3,circ)(x) + Conv2d({net.prod.out_channels},2,1)(ReLU(Conv2d(2,"
                    f"{net.prod.out_channels},1)(Conv2d({net.sq.out_channels},2,1)(ReLU(Conv2d(2,"
                    f"{net.sq.out_channels},1)(x))))))")
            roll64, roll32 = v["float64"]["rollout"]["nrmse_rollout"], v["float32"]["rollout"]["nrmse_rollout"]
            horizon = None
            test_case = "gray_scott_2d"
        total, nonzero = (fkw if v["case"] == "fisher_kpp" else gsw).count_params(net)
        summary = {**v, "kind": "build", "inspection": ins, "hinges": hinges, "params_total": total,
                   "params_nonzero": nonzero, "flops_per_point_step": fl,
                   "flops_per_time_unit": fl["dense"] * per_unit,
                   "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * per_unit,
                   "peak_memory_mb_batch1_float32": mem, "wallclock_s_per_time_unit": wall, "wallclock_hardware": hw,
                   "architecture": arch}
        with detail.open("a") as fh:
            fh.write(json.dumps(summary) + "\n")
        print(json.dumps({key: summary[key] for key in ("case", "kc", "hinges", "params_total", "params_nonzero",
                                                        "flops_per_time_unit", "criterion_met")}
                         | {"pair_or_regime": params}), flush=True)
        if args.no_runs:
            continue
        rec = {
            "approach": 3, "test_case": test_case, "params": params, "grid": v["grid"], "dt": v["dt"],
            "coarsening": kc, "phase": 3, **extra,
            "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
            "nrmse_step_vs_coarse": v["float64"]["nrmse_step_mean"],
            "nrmse_step_vs_coarse_max": v["float64"]["nrmse_step_max"],
            "nrmse_step_vs_coarse_max_float32": v["float32"]["nrmse_step_max"],
            "nrmse_rollout_vs_coarse": roll64, "nrmse_rollout_vs_coarse_float32": roll32,
            "stable_horizon_vs_coarse": horizon, "criterion_met": v["criterion_met"],
            "scheme_stability": stab, "hinges": hinges, "approximation": approx,
            "params_total": total, "params_nonzero": nonzero,
            "flops_per_time_unit": fl["dense"] * per_unit,
            "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * per_unit,
            "flops_method": "analytic per point per step (MAC=2, bias/ReLU/add=1) x points x steps per time unit",
            "peak_memory_mb": round(mem, 4), "peak_memory_method": "analytic, inference, batch 1, float32",
            "wallclock_s_per_time_unit": _compact_wall(wall),
            "build_cost": meta.get("build_cost"), "training_cost": None,
            "llm_settings": meta.get("llm_settings", LLM_DEFAULT),
            "provenance": {"seed": v["seeds"], "config": "src/build/coarsening_wsp.py",
                           "detail": detail_rel, "hardware": hw.split(",")[0]},
        }
        append(compact(rec))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("verify")
    a.add_argument("--case", choices=["fisher_kpp", "gray_scott"], required=True)
    a.add_argument("--ks", default="2,4,8")
    a.add_argument("--regimes", default=",".join(gsw.REGIMES))
    a.add_argument("--out", required=True)
    a.add_argument("--threads", type=int, default=0)
    a.add_argument("--variant", choices=GS_VARIANTS, default="grid-and-time")
    a.add_argument("--step-states", choices=["all", "check"], default="all")
    a.add_argument("--f32-device", default="cpu", help="device for the float32 pass (cpu or mps)")
    a.add_argument("--chunk-elems", type=float, default=3e8, help="hidden activations per chunk (memory)")
    b = sub.add_parser("probe")
    b.add_argument("--ks", default="2,4,8")
    b.add_argument("--regimes", default=",".join(gsw.REGIMES))
    b.add_argument("--out", required=True)
    b.add_argument("--threads", type=int, default=0)
    b.add_argument("--variant", choices=GS_VARIANTS, default="grid-and-time")
    c = sub.add_parser("record")
    c.add_argument("--verified", required=True)
    c.add_argument("--build-meta", default="{}")
    c.add_argument("--no-timing", action="store_true")
    c.add_argument("--no-runs", action="store_true")
    c.add_argument("--inspect-all", action="store_true")
    c.add_argument("--detail", default="", help="detail file (default results/coarsening/phase3_build.jsonl)")
    c.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    {"verify": cmd_verify, "probe": cmd_probe, "record": cmd_record}[args.cmd](args)


if __name__ == "__main__":
    main()
