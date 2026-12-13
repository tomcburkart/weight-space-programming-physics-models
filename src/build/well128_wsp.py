"""Phase 4: approach 3 for Gray-Scott 2D on The Well's 128 x 128 grid (weight-space programmed, no fitting).

The phase 2 network (src/build/gray_scott_wsp.py, derivation and error bound in its docstring) rebuilt for
128 x 128 on [-1, 1]^2 periodic, dx = 2 / 128 = 1/64, sub-step dt = 1, 10 sub-steps per stored snapshot.
One forward pass = one call of src.reference.coarse_scheme.gray_scott_step(a, b, d_A, d_B, f, k, dx=1/64, dt=1).
Diffusion numbers d_A dt / dx^2 = 0.08192, d_B dt / dx^2 = 0.04096 (explicit Euler limit 1/4 in 2D).

Nothing new is derived; only dx enters:
* lin (3x3 circular conv): r_A [[0,1,0],[1,-4,1],[0,1,0]] - dt f on the centre, r_B [...] - dt (f + k) on the
  centre, bias (dt f, 0). r = d dt / dx^2 is 4x the phase 2 value. Exact.
* Reaction sub-network (sq, mix, prod, out): A B^2 via q = P(B) ~ B^2 (lattice h_B = 1/m_B), then
  A q = (P(A + q) - P(A - q)) / 4 (lattice h = 1/m), closed-form mirrored hinge banks that pass exactly through
  v^2 at every breakpoint j h. Pointwise error bound per sub-step E = dt (max|A| h_B^2 / 4 + h^2 / 16), independent
  of dx. The phase 2 rule E <= 0.5 * 1e-6 * RMS_FLOOR (0.25), hinge count minimised, densities rounded up to
  multiples of 10, gives the same lattices as phase 2: m_B = 2930, m = 920 (8,497 + 6,477 + 6,477 hinges), so
  the reaction sub-network is bit-identical to the phase 2 network; only lin.weight differs.
* Box: the phase 2 box A in [-0.5, 1.7], B in [-0.7, 2.2] (brief; checked on our own 128 x 128 states).

Fixed point (A, B) = (1, 0). B = 0 is a breakpoint of the B bank (both mirrored banks start at t = 0), so every
B hinge relu(+-0 - j h_B) is exactly 0 and q = 0 exactly. Then s = d = A, and A = 1 = 920 h is a breakpoint of the
s and d lattices, where P(1) = 1 exactly; the s and d banks contain the same active hinges at v = 1, so
P(s) - P(d) = 0 in exact arithmetic, and the linear part maps (1, 0) to (1 - dt f + dt f, 0). The network maps
(1, 0) onto itself up to floating-point rounding (measured: see verify, "fixed_point"). Near the fixed point
q = h_B |B| (first hinge), a reaction term of size 3.4e-4 |B| against the -(f + k) B >= -0.065 B decay, so small
perturbations decay as in the scheme.

Verification (own inputs only, never data/): ICs from src.reference.exponax_gray_scott.ic_gaussians / ic_fourier
at n = 128 with np.random.default_rng(20000 + 10 r) (r = regime index), 4 + 4 per regime, their NumPy coarse
rollouts over 1000 sub-steps (range of every state checked against the box; states at gray_scott_wsp.CHECK_STEPS
enter the per-step check), 16 uniform box states (default_rng(20000 + 10 r + 1)); 1000-sub-step network rollouts
from 1 Gaussian and 1 Fourier IC, from the uniform state (1, 0) and from (1, 0) + 1e-3 uniform noise
(default_rng(20000 + 10 r + 2)), float64 on CPU and float32 on MPS (CPU float32 for the one-step fixed-point check).

Usage:
    uv run python -m src.build.well128_wsp verify --regimes maze --out DIR
    uv run python -m src.build.well128_wsp record --verified DIR [--build-meta JSON] [--no-runs]
Start heavy commands through scripts/run_limited.sh.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.build import gray_scott_wsp as gsw
from src.reference.coarse_scheme import gray_scott_step

ROOT = Path(__file__).resolve().parents[2]
DETAIL = ROOT / "results" / "phase4" / "build_well128.jsonl"
REGIMES = gsw.REGIMES
D_A, D_B = gsw.D_A, gsw.D_B
N, L = 128, 2.0
DX = L / N                       # 1/64
DT = 1.0
SUBSTEPS = 10                    # sub-steps per stored snapshot (10 time units)
BOX = (tuple(gsw.A_RANGE), tuple(gsw.B_RANGE))
TOL = gsw.TOL
SEED_BASE = 20000
N_GAUSS, N_FOURIER, N_UNIFORM = 4, 4, 16
N_ROLL = 1000
CHECK_STEPS = gsw.CHECK_STEPS
ROLL_CHECKPOINTS = (1, 10, 100, 1000)
PERTURB = 1e-3
FIXED = np.array([1.0, 0.0])


# ---------------------------------------------------------------- network
def lattices() -> tuple[int, int]:
    """(m_B, m): phase 2 rule; depends on dt and the box only, not on dx."""
    return gsw.choose_lattices(DT, *BOX)


def build_model() -> gsw.GrayScottNet:
    """Architecture only (PyTorch default init), for approach 5."""
    return gsw.build_model(*lattices(), *BOX)


def make_net(f: float, k: float, dtype=torch.float64) -> gsw.GrayScottNet:
    """One forward = gray_scott_step(a, b, D_A, D_B, f, k, dx=1/64, dt=1) up to the hinge interpolation error."""
    return gsw.make_net(f, k, *lattices(), dtype=dtype, dx=DX, dt=DT, a_range=BOX[0], b_range=BOX[1])


def memory_mb(net, batch: int = 1, bytes_per: int = 4) -> float:
    """Analytic inference upper bound (as gray_scott_wsp.memory_mb) at 128 x 128."""
    total, _ = gsw.count_params(net)
    h1, h2 = net.sq.out_channels, net.prod.out_channels
    acts = batch * (2 * N * N + 2 * (N + 2) ** 2 + 2 * N * N + h1 * N * N + 2 * N * N + h2 * N * N + 3 * 2 * N * N)
    return (total + acts) * bytes_per / 2**20


# ---------------------------------------------------------------- helpers
def per_sample_nrmse(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((p - r) ** 2, axis=(1, 2, 3)) / np.mean(r**2, axis=(1, 2, 3)))


def outside(x: np.ndarray) -> bool:
    return bool(not np.isfinite(x).all() or x[:, 0].min() < BOX[0][0] or x[:, 0].max() > BOX[0][1]
                or x[:, 1].min() < BOX[1][0] or x[:, 1].max() > BOX[1][1])


@torch.no_grad()
def net_apply(net, x: np.ndarray, dtype, device: str, chunk: int) -> np.ndarray:
    return np.concatenate([net(torch.as_tensor(x[i:i + chunk], dtype=dtype, device=device)).cpu().double().numpy()
                           for i in range(0, len(x), chunk)], 0)


def ics(regime_index: int, f: float, k: float) -> tuple[np.ndarray, int]:
    from src.reference.exponax_gray_scott import ic_fourier, ic_gaussians  # own seeds only
    seed = SEED_BASE + 10 * regime_index
    rng = np.random.default_rng(seed)
    x0 = [ic_gaussians(rng, N) for _ in range(N_GAUSS)] + [ic_fourier(rng, N, f, k) for _ in range(N_FOURIER)]
    x0 = np.stack(x0).astype(np.float64)
    assert x0.shape == (N_GAUSS + N_FOURIER, 2, N, N)
    return x0, seed


def fixed_point_states(seed: int) -> np.ndarray:
    """(1, 0) exactly, and (1, 0) + PERTURB * uniform[-1, 1] noise in both channels."""
    x = np.zeros((2, 2, N, N))
    x[:, 0] = 1.0
    x[1] += PERTURB * np.random.default_rng(seed).uniform(-1.0, 1.0, (2, N, N))
    return x


@torch.no_grad()
def rollout_compare(net, x0: np.ndarray, f: float, k: float, dtype, device: str, chunk: int) -> dict:
    """Network vs NumPy coarse rollout over N_ROLL sub-steps, per sample; scheme in lockstep."""
    ns = len(x0)
    err = np.zeros((N_ROLL, ns))
    vr_cp, abs_cp, dev_net, dev_ref = {}, {}, {}, {}
    lo, hi, finite = np.full(2, np.inf), np.full(2, -np.inf), True
    for c0 in range(0, ns, chunk):
        idx = slice(c0, min(c0 + chunk, ns))
        a, b = x0[idx, 0].copy(), x0[idx, 1].copy()
        u = torch.as_tensor(x0[idx], dtype=dtype, device=device)
        for t in range(1, N_ROLL + 1):
            a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
            u = net(u)
            p = u.cpu().double().numpy()
            ref = np.stack([a, b], 1)
            finite &= bool(np.isfinite(p).all())
            err[t - 1, idx] = per_sample_nrmse(p, ref)
            lo, hi = np.minimum(lo, p.min((0, 2, 3))), np.maximum(hi, p.max((0, 2, 3)))
            if t in ROLL_CHECKPOINTS:
                vr_cp.setdefault(t, []).extend(gsw.vrmse_per_sample(p, ref).tolist())
                abs_cp.setdefault(t, []).extend(np.abs(p - ref).max((1, 2, 3)).tolist())
                dev_net.setdefault(t, []).extend(np.abs(p - FIXED[None, :, None, None]).max((1, 2, 3)).tolist())
                dev_ref.setdefault(t, []).extend(np.abs(ref - FIXED[None, :, None, None]).max((1, 2, 3)).tolist())
    return {"err": err, "vrmse": vr_cp, "abs": abs_cp, "dev_net": dev_net, "dev_ref": dev_ref,
            "A_range": [float(lo[0]), float(hi[0])], "B_range": [float(lo[1]), float(hi[1])], "finite": finite}


def summarise_rollout(rc: dict, sel: list[int]) -> dict:
    err = rc["err"][:, sel]
    cps = {str(t): {"nrmse_at_t": float(err[t - 1].mean()), "nrmse_mean_1_to_t": float(err[:t].mean()),
                    "vrmse_at_t": float(np.mean([rc["vrmse"][t][i] for i in sel])),
                    "abs_err_max_at_t": float(max(rc["abs"][t][i] for i in sel))} for t in ROLL_CHECKPOINTS}
    over = np.nonzero(err.mean(1) > 0.1)[0]
    return {"checkpoints": cps, "nrmse_rollout": float(err.mean()), "nrmse_max_any_step": float(err.max()),
            "stable_horizon_vs_coarse": int(over[0]) if over.size else N_ROLL}


# ---------------------------------------------------------------- verification
def verify(name: str, log=print, f32_device: str = "mps") -> dict:
    ri = list(REGIMES).index(name)
    f, k = REGIMES[name]
    m_b, m = lattices()
    t0 = time.perf_counter()
    x0, seed = ics(ri, f, k)

    # NumPy coarse scheme on all ICs: range of every state, states at CHECK_STEPS, where trajectories end
    a, b = x0[:, 0].copy(), x0[:, 1].copy()
    keep, kept = set(CHECK_STEPS), []
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for t in range(N_ROLL + 1):
        x = np.stack([a, b], 1)
        lo, hi = np.minimum(lo, x.min((0, 2, 3))), np.maximum(hi, x.max((0, 2, 3)))
        if t in keep:
            kept.append(x)
        if t < N_ROLL:
            a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
    dev_end = np.abs(x - FIXED[None, :, None, None]).max((1, 2, 3))
    rng = np.random.default_rng(seed + 1)
    uni = np.stack([rng.uniform(*BOX[0], (N_UNIFORM, N, N)), rng.uniform(*BOX[1], (N_UNIFORM, N, N))], 1)
    states = np.concatenate(kept + [uni], 0)
    target = np.stack(gray_scott_step(states[:, 0], states[:, 1], D_A, D_B, f, k, DX, DT), 1)
    rms_min = float(np.sqrt(np.mean(target**2, axis=(1, 2, 3))).min())
    bound = gsw.step_error_bound(m_b, m, DT, *BOX)
    out = {"regime": name, "f": f, "k": k, "grid": N, "dx": DX, "dt": DT, "substeps": SUBSTEPS,
           "diffusion_numbers": [D_A * DT / DX**2, D_B * DT / DX**2], "box": BOX, "m_b": m_b, "m": m,
           "n_states": int(len(states)), "n_states_rollout": int(len(states) - N_UNIFORM),
           "scheme_range_all_1000_steps": {"A": [float(lo[0]), float(hi[0])], "B": [float(lo[1]), float(hi[1])]},
           "scheme_inside_box": bool(lo[0] >= BOX[0][0] and hi[0] <= BOX[0][1] and lo[1] >= BOX[1][0]
                                     and hi[1] <= BOX[1][1]),
           "scheme_finite": bool(np.isfinite(lo).all() and np.isfinite(hi).all()),
           "scheme_end_maxdev_from_1_0": dev_end.tolist(),
           "n_ics_ending_at_1_0_tol1e-3": int((dev_end < 1e-3).sum()),
           "rms_target_min": rms_min, "rms_floor_ok": rms_min >= gsw.RMS_FLOOR,
           "bound_step_abs": bound, "bound_step_nrmse": bound / rms_min,
           "seeds": {"ic": seed, "uniform": seed + 1, "perturbation": seed + 2}}
    log(f"[{name}] scheme done ({time.perf_counter() - t0:.0f} s): range {out['scheme_range_all_1000_steps']}, "
        f"ended at (1,0): {out['n_ics_ending_at_1_0_tol1e-3']}/{len(x0)}, rms_min {rms_min:.3f}")

    fp = fixed_point_states(seed + 2)
    roll_x0 = np.concatenate([x0[[0, N_GAUSS]], fp], 0)          # Gaussian IC, Fourier IC, (1, 0), perturbed
    fp_target = np.stack(gray_scott_step(fp[:, 0], fp[:, 1], D_A, D_B, f, k, DX, DT), 1)
    for dname, dtype, device, chunk in [("float64", torch.float64, "cpu", 2), ("float32", torch.float32, f32_device, 2)]:
        net = make_net(f, k, dtype).to(device)
        pred = net_apply(net, states, dtype, device, chunk)
        per = per_sample_nrmse(pred, target)
        r = {"device": device, "nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
             "abs_step_err_max": float(np.abs(pred - target).max()),
             "nrmse_step_max_rollout_states": float(per[:-N_UNIFORM].max()),
             "nrmse_step_max_uniform_states": float(per[-N_UNIFORM:].max())}
        log(f"[{name} {dname}] step check ({time.perf_counter() - t0:.0f} s): {json.dumps(r)}")
        # one step from the fixed point and its perturbation (also on CPU for float32)
        one = {}
        for dev in sorted({device, "cpu"}):
            p1 = net_apply(net.to(dev), fp, dtype, dev, 2)
            one[dev] = {"fixed_maxdev_A_B": np.abs(p1[0] - FIXED[:, None, None]).max((1, 2)).tolist(),
                        "perturbed_maxabs_net_minus_scheme": float(np.abs(p1[1] - fp_target[1]).max()),
                        "perturbed_maxdev_net": float(np.abs(p1[1] - FIXED[:, None, None]).max()),
                        "perturbed_maxdev_scheme": float(np.abs(fp_target[1] - FIXED[:, None, None]).max())}
        net = net.to(device)
        rc = rollout_compare(net, roll_x0, f, k, dtype, device, chunk)
        r["rollout"] = summarise_rollout(rc, [0, 1]) | {"A_range": rc["A_range"], "B_range": rc["B_range"],
                                                       "finite": rc["finite"]}
        r["rollout"]["inside_box"] = bool(rc["finite"] and rc["A_range"][0] >= BOX[0][0] and rc["A_range"][1] <= BOX[0][1]
                                          and rc["B_range"][0] >= BOX[1][0] and rc["B_range"][1] <= BOX[1][1])
        r["fixed_point"] = {
            "one_step": one,
            "fixed_maxdev_net": {str(t): rc["dev_net"][t][2] for t in ROLL_CHECKPOINTS},
            "fixed_maxdev_scheme": {str(t): rc["dev_ref"][t][2] for t in ROLL_CHECKPOINTS},
            "perturbed_maxdev_net": {str(t): rc["dev_net"][t][3] for t in ROLL_CHECKPOINTS},
            "perturbed_maxdev_scheme": {str(t): rc["dev_ref"][t][3] for t in ROLL_CHECKPOINTS},
            "perturbed_maxabs_net_minus_scheme": {str(t): rc["abs"][t][3] for t in ROLL_CHECKPOINTS},
            "perturbation": f"(1, 0) + {PERTURB} * uniform[-1, 1] in both channels",
        }
        log(f"[{name} {dname}] rollout ({time.perf_counter() - t0:.0f} s): {json.dumps(r['rollout'])}")
        log(f"[{name} {dname}] fixed point: {json.dumps(r['fixed_point'])}")
        out[dname] = r
    f64 = out["float64"]
    fp1 = f64["fixed_point"]["one_step"]["cpu"]["fixed_maxdev_A_B"]
    out["criterion_met"] = bool(out["scheme_inside_box"] and out["rms_floor_ok"] and f64["nrmse_step_max"] < TOL
                                and f64["rollout"]["finite"] and f64["rollout"]["inside_box"]
                                and out["float32"]["rollout"]["inside_box"] and max(fp1) < 1e-7)
    out["verify_seconds"] = time.perf_counter() - t0
    return out


# ---------------------------------------------------------------- weight inspection
@torch.no_grad()
def inspect(f: float, k: float) -> dict:
    m_b, m = lattices()
    net = make_net(f, k)
    p2 = gsw.make_net(f, k)                                       # phase 2 network (64 x 64), defaults
    r = gsw.derived_ranges(*BOX)
    ra, rb = D_A * DT / DX**2, D_B * DT / DX**2
    lap = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    centre = lap == -4
    wl = net.lin.weight.numpy()
    w_sq, b_sq = net.sq.weight.numpy()[:, :, 0, 0], net.sq.bias.numpy()
    w_prod, b_prod = net.prod.weight.numpy()[:, :, 0, 0], net.prod.bias.numpy()
    w_mix, w_out = net.mix.weight.numpy()[:, :, 0, 0], net.out.weight.numpy()[:, :, 0, 0]
    k_s = gsw.bank(*r["s"], m)[0].size
    bp_b = np.unique(np.round(-b_sq[2:] / w_sq[2:, 1], 12))
    bp_s = np.unique(np.round(-b_prod[:k_s] / w_prod[:k_s, 0], 12))
    bp_d = np.unique(np.round(-b_prod[k_s:] / w_prod[k_s:, 1], 12))

    def q_net(bv, chunk=2000):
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
    rng = np.random.default_rng(SEED_BASE + 999)
    av, qv = rng.uniform(*r["A"], 20000), rng.uniform(*r["q"], 20000)
    vals = np.concatenate([p.numpy().ravel() for p in net.parameters()])
    same = {nm: bool(torch.equal(getattr(net, nm).weight, getattr(p2, nm).weight)
                     and torch.equal(getattr(net, nm).bias, getattr(p2, nm).bias)) for nm in ("sq", "mix", "prod", "out")}
    on = lambda bp, v: bool(np.any(np.abs(bp - v) < 1e-12))
    return {
        "r_A": ra, "r_B": rb,
        "lin_kernel_A_from_A": wl[0, 0].tolist(), "lin_kernel_B_from_B": wl[1, 1].tolist(),
        "lin_kernel_A_plus_dt_f_centre_over_r_A": ((wl[0, 0] + DT * f * centre) / ra).tolist(),
        "lin_kernel_B_plus_dt_fk_centre_over_r_B": ((wl[1, 1] + DT * (f + k) * centre) / rb).tolist(),
        "lin_stencils_exact": bool(np.allclose(wl[0, 0], ra * lap - DT * f * centre, rtol=0, atol=1e-15)
                                   and np.allclose(wl[1, 1], rb * lap - DT * (f + k) * centre, rtol=0, atol=1e-15)),
        "lin_cross_kernels_zero": bool((wl[0, 1] == 0).all() and (wl[1, 0] == 0).all()),
        "lin_bias": net.lin.bias.numpy().tolist(), "expected_lin_bias": [DT * f, 0.0],
        "lin_weight_ratio_to_phase2_offcentre": float(wl[0, 0, 0, 1] / p2.lin.weight.numpy()[0, 0, 0, 1]),
        "reaction_subnetwork_identical_to_phase2": same,
        "hidden_widths": [net.sq.out_channels, net.prod.out_channels],
        "sq_A_pair_weights": w_sq[:2].tolist(),
        "sq_B_hinge_weights_distinct": sorted(set(w_sq[2:, 1].tolist())),
        "sq_B_hinges_read_A": bool((w_sq[2:, 0] != 0).any()),
        "B_breakpoints_n": int(bp_b.size), "B_breakpoints_first_last": [float(bp_b[0]), float(bp_b[-1])],
        "B_breakpoint_spacing_minmax": [float(np.diff(bp_b).min()), float(np.diff(bp_b).max())],
        "s_breakpoints_n": int(bp_s.size), "s_breakpoints_first_last": [float(bp_s[0]), float(bp_s[-1])],
        "d_breakpoints_n": int(bp_d.size), "d_breakpoints_first_last": [float(bp_d[0]), float(bp_d[-1])],
        "sd_breakpoint_spacing_minmax": [float(min(np.diff(bp_s).min(), np.diff(bp_d).min())),
                                         float(max(np.diff(bp_s).max(), np.diff(bp_d).max()))],
        "fixed_point_breakpoints": {"B=0_in_B_bank": on(bp_b, 0.0), "A=1_in_s_bank": on(bp_s, 1.0),
                                    "A=1_in_d_bank": on(bp_d, 1.0), "A=0_in_s_and_d_banks": on(bp_s, 0.0) and on(bp_d, 0.0)},
        "q_net_at_B0_exact": float(q_net(np.zeros(1))[0]),
        "dtAq_net_at_A1_q0_exact": float(aq_net(np.ones(1), np.zeros(1))[0]),
        "mix_weights_distinct": sorted(set(np.round(w_mix.ravel(), 15).tolist())),
        "expected_mix": [-1.0, -2.0 / m_b, -1.0 / m_b, 0.0, 1.0 / m_b, 2.0 / m_b, 1.0],
        "prod_weights_distinct": sorted(set(w_prod.ravel().tolist())),
        "out_weights_distinct": sorted(set(np.round(w_out.ravel(), 15).tolist())),
        "expected_out": [-DT / (2 * m), -DT / (4 * m), 0.0, DT / (4 * m), DT / (2 * m)],
        "all_biases_out_mix_zero": bool((net.mix.bias == 0).all() and (net.out.bias == 0).all()),
        "n_distinct_values_all_params": int(np.unique(np.round(vals, 14)).size), "n_params": int(vals.size),
        "q_err_at_breakpoints_max": float(np.abs(q_net(xb) - xb**2).max()),
        "q_err_at_midpoints_minmax": [float((q_net(mid) - mid**2).min()), float((q_net(mid) - mid**2).max())],
        "q_err_theory_midpoint_h2_over_4": 0.25 / m_b**2,
        "dtAq_err_random_maxabs": float(np.abs(aq_net(av, qv) - DT * av * qv).max()),
        "dtAq_err_theory_bound_dt_h2_over_16": DT / (16 * m**2),
    }


# ---------------------------------------------------------------- timing and memory
def timing(f: float, k: float, device: str, dtype, batch: int, steps: int = 10, reps: int = 3) -> float:
    """Seconds per time unit (1 / DT forwards) for a batch, best of reps after one warm-up."""
    net = make_net(f, k).to(device=device, dtype=dtype)
    u0 = torch.rand(batch, 2, N, N, dtype=dtype, device=device)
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
    return best / (steps * DT)


@torch.no_grad()
def mps_memory_mb(f: float, k: float, batch: int) -> float | None:
    """MPS driver-allocated memory after one float32 forward (includes the allocator cache)."""
    if not torch.backends.mps.is_available():
        return None
    torch.mps.empty_cache()
    net = make_net(f, k).to(device="mps", dtype=torch.float32)
    y = net(torch.rand(batch, 2, N, N, device="mps"))
    torch.mps.synchronize()
    mb = torch.mps.driver_allocated_memory() / 2**20
    del net, y
    torch.mps.empty_cache()
    return mb


# ---------------------------------------------------------------- driver
LLM_SETTINGS = {"model_id": "claude-opus-5-5", "effort": "not exposed to the session",
                "max_tokens": "not exposed to the session", "claude_code_version": "2.1.326",
                "plan": "subscription (ANTHROPIC_API_KEY unset)", "tools": "enabled (build session)",
                "date": "2026-12-04", "role": "phase 4 build session; no LLM call at inference"}


def cmd_verify(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.regimes.split(","):
        v = verify(name, lambda s: print(s, flush=True), f32_device=args.f32_device)
        (out / f"well128_{name}.json").write_text(json.dumps(v))
        print(f"{name}: criterion={v['criterion_met']} step_max64={v['float64']['nrmse_step_max']:.2e} "
              f"step_max32={v['float32']['nrmse_step_max']:.2e} ({v['verify_seconds']:.0f} s)", flush=True)


def _g(x, n=4):
    return None if x is None else float(f"{x:.{n}g}")


def cmd_record(args):
    from src.eval.records import append, hardware
    vdir = Path(args.verified)
    meta = json.loads(args.build_meta)
    bc = meta.get("build_cost") or {}
    if bc.get("session_start_utc"):
        start = _dt.datetime.fromisoformat(bc["session_start_utc"].replace("Z", "+00:00"))
        bc["session_wallclock_s_at_record"] = round((_dt.datetime.now(_dt.timezone.utc) - start).total_seconds())
    hw = hardware() + f", torch {torch.__version__}; best of 3 after warm-up, 10 forwards; machine shared with other jobs"
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    # timing and measured memory are regime-independent (same architecture, same op count): measured once
    f0, k0 = REGIMES["maze"]
    wall = {}
    if not args.no_timing:
        wall = {f"{d}_float32_batch{b}": timing(f0, k0, d, torch.float32, b) for d in devices for b in (1, 4)}
        wall["cpu_float64_batch1"] = timing(f0, k0, "cpu", torch.float64, 1)
        print("timing", json.dumps(wall), flush=True)
    mps_mem = {f"batch{b}": mps_memory_mb(f0, k0, b) for b in (1, 4)}
    DETAIL.parent.mkdir(parents=True, exist_ok=True)
    m_b, m = lattices()
    r = gsw.derived_ranges(*BOX)
    for name in REGIMES:
        p = vdir / f"well128_{name}.json"
        if not p.exists():
            continue
        v = json.loads(p.read_text())
        f, k = REGIMES[name]
        net = make_net(f, k)
        ins = inspect(f, k)
        total, nonzero = gsw.count_params(net)
        fl = gsw.flops_per_point(net)
        per_unit = N * N / DT
        hinges = {"B2": net.sq.out_channels - 2, "s2": gsw.bank(*r["s"], m)[0].size, "d2": gsw.bank(*r["d"], m)[0].size}
        arch = (f"x + Conv2d(2,2,3,circ)(x) + Conv2d({net.prod.out_channels},2,1)(ReLU(Conv2d(2,"
                f"{net.prod.out_channels},1)(Conv2d({net.sq.out_channels},2,1)(ReLU(Conv2d(2,"
                f"{net.sq.out_channels},1)(x))))))")
        mem = memory_mb(net)
        summary = {**v, "kind": "build", "inspection": ins, "hinges": hinges, "params_total": total,
                   "params_nonzero": nonzero, "flops_per_point_step": fl, "flops_per_time_unit": fl["dense"] * per_unit,
                   "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * per_unit,
                   "peak_memory_mb_analytic_batch1_float32": mem,
                   "peak_memory_mb_analytic_batch1_float64": memory_mb(net, 1, 8),
                   "mps_driver_allocated_mb_float32": mps_mem, "wallclock_s_per_time_unit": wall,
                   "wallclock_hardware": hw, "architecture": arch}
        with DETAIL.open("a") as fh:
            fh.write(json.dumps(summary) + "\n")
        print(json.dumps({key: summary[key] for key in ("regime", "hinges", "params_total", "params_nonzero",
                                                        "flops_per_time_unit", "criterion_met")}), flush=True)
        if args.no_runs:
            continue
        f64, f32 = v["float64"], v["float32"]
        cp = lambda d: {t: {"nrmse": _g(c["nrmse_at_t"], 3), "vrmse": _g(c["vrmse_at_t"], 3)}
                        for t, c in d["rollout"]["checkpoints"].items() if t in ("10", "100", "1000")}
        fp = lambda d: {"one_step_maxdev": max(d["fixed_point"]["one_step"]["cpu"]["fixed_maxdev_A_B"]),
                        "maxdev_1000": d["fixed_point"]["fixed_maxdev_net"]["1000"],
                        "perturbed_maxdev_1000_net_scheme": [d["fixed_point"]["perturbed_maxdev_net"]["1000"],
                                                             d["fixed_point"]["perturbed_maxdev_scheme"]["1000"]]}
        rec = {
            "approach": 3, "test_case": "gray_scott_2d", "params": {"regime": name, "f": f, "k": k, "d_A": D_A,
                                                                    "d_B": D_B},
            "grid": N, "dt": DT, "coarsening": None, "variant": "well128", "phase": 4, "substeps_per_snapshot": SUBSTEPS,
            "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
            "note": "build verification only; errors vs src.reference.coarse_scheme.gray_scott_step at dx = 1/64, dt = 1 "
                    "on own states (seeds >= 20000); test metrics null",
            "nrmse_step_vs_coarse": _g(f64["nrmse_step_mean"]), "nrmse_step_vs_coarse_max": _g(f64["nrmse_step_max"]),
            "nrmse_step_vs_coarse_max_float32": _g(f32["nrmse_step_max"]),
            "nrmse_rollout_vs_coarse": _g(f64["rollout"]["nrmse_rollout"]),
            "nrmse_rollout_vs_coarse_float32": _g(f32["rollout"]["nrmse_rollout"]),
            "nrmse_rollout_vs_coarse_checkpoints_substeps": {"float64": cp(f64), "float32": cp(f32)},
            "stable_horizon_vs_coarse": f64["rollout"]["stable_horizon_vs_coarse"],
            "criterion_met": v["criterion_met"],
            "fixed_point_1_0": {"float64": fp(f64), "float32_mps": fp(f32)},
            "scheme_range_1000_substeps": v["scheme_range_all_1000_steps"],
            "rollout_inside_box": [f64["rollout"]["inside_box"], f32["rollout"]["inside_box"]],
            "hinges": hinges,
            "approximation": {"box_A_B": [list(BOX[0]), list(BOX[1])], "m_B": m_b, "m_sd": m,
                              "n_breakpoints": {key: val + 1 for key, val in hinges.items()},
                              "bound_step_abs": _g(v["bound_step_abs"], 3), "rms_target_min": _g(v["rms_target_min"], 3)},
            "params_total": total, "params_nonzero": nonzero,
            "flops_per_time_unit": fl["dense"] * per_unit,
            "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * per_unit,
            "flops_method": "analytic per point per step (MAC=2, bias/ReLU/add=1) x 16384 points x 1 step per time unit",
            "peak_memory_mb": _g(mem, 5),
            "peak_memory_method": "analytic, inference, batch 1, float32 (params + all activations of one step); "
                                  f"MPS driver-allocated after one forward: {_g(mps_mem['batch1'], 5)} MB",
            "wallclock_s_per_time_unit": {key: _g(val) for key, val in wall.items()},
            "build_cost": {"tokens": bc.get("tokens"), "session_wallclock_s": bc.get("session_wallclock_s_at_record"),
                           "iterations": bc.get("iterations"),
                           "note": "shared by the 6 phase 4 well128 approach-3 records; tokens filled from the transcript"
                                   + (f"; {bc['note']}" if bc.get("note") else "")},
            "training_cost": None, "llm_settings": meta.get("llm_settings", LLM_SETTINGS),
            "provenance": {"seed": v["seeds"], "config": "src/build/well128_wsp.py",
                           "detail": str(DETAIL.relative_to(ROOT)), "hardware": hw.split(",")[0],
                           "weights": "closed form, regenerate with well128_wsp.make_net(f, k); no weight file stored"},
        }
        append(rec)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("verify")
    a.add_argument("--regimes", default=",".join(REGIMES))
    a.add_argument("--out", required=True)
    a.add_argument("--f32-device", default="mps" if torch.backends.mps.is_available() else "cpu")
    c = sub.add_parser("record")
    c.add_argument("--verified", required=True)
    c.add_argument("--build-meta", default="{}")
    c.add_argument("--no-timing", action="store_true")
    c.add_argument("--no-runs", action="store_true")
    args = ap.parse_args()
    {"verify": cmd_verify, "record": cmd_record}[args.cmd](args)


if __name__ == "__main__":
    main()
