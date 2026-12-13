"""Approach 3 for Fisher-KPP 1D with an exact logistic reaction step (labels a3-lie, a3-strang).

Weight-space programmed, no training, no fitting. Same grid and dt as the phase 1 build
(src/build/fisher_kpp_wsp.py): x in [0, 1) periodic, 256 points, dt = 0.005, one loop = one time step.

Schemes (as logistic_flow / lie / strang in src/eval/rho10_dt_dx_check.py), with
g_a(v) = v e^a / (1 + v (e^a - 1)) the exact flow map of du/dt = rho u (1 - u) over time a / rho:

    lie:     v = u + nu dt Lap(u),  u_next = g_a(v),                        a = rho dt
    strang:  w = g_{a/2}(u),  v = w + nu dt Lap(w),  u_next = g_{a/2}(v)

Architecture. Both reuse the block FisherKPPNet of fisher_kpp_wsp (u + conv2(relu(conv1(u))), standard
layers, trainable as is) with hidden width K + 1:

    lie    = FisherKPPNet(K + 1, kernel 3)
    strang = FisherKPPNet(K + 1, kernel 1)  then  FisherKPPNet(K + 1, kernel 3)    (two hinge banks)

Weights of one block (write_block), closed form from nu, dt, dx, a, range [lo, hi] = [0, 1] and K.
s = [r, 1 - 2r, r] with r = nu dt / dx^2 (kernel 3) or s = [1] (kernel 1, pure reaction); v = s * u.
p = piecewise-linear interpolant of g_a on K evenly spaced intervals, breakpoints x_k = lo + k h, h = (hi - lo) / K,
written as p(v) = g(x_0) + s_0 (v - x_0) + sum_{k=1}^{K-1} c_k relu(v - x_k), s_k = (g(x_{k+1}) - g(x_k)) / h,
c_k = s_k - s_{k-1}, so p(x_k) = g(x_k) exactly at every breakpoint (no fitting).
  * channels 0, 1: kernel +-(s_0 s - e_centre), bias +-(g(x_0) - s_0 x_0); conv2 weights +1, -1, so
    relu(z) - relu(-z) = z = s_0 v + g(x_0) - s_0 x_0 - u exactly (the first segment, extended linearly below x_0).
  * hinge channel 1 + k (k = 1..K-1): kernel s (the stencil itself), bias -x_k; conv2 weight c_k; conv2 bias 0.
  With the residual u the block returns p(v). Above x_K p continues with its last slope.

Error bound and K. On [0, 1], |g_a''(v)| = 2E(E - 1) / (1 + v(E - 1))^3 <= M_a = 2E(E - 1), E = e^a (a > 0), so
|p - g_a| <= h^2 M_a / 8 pointwise. Lie: per-step error e <= h^2 M_a / 8. Strang: the first bank's error passes the
diffusion (max-norm non-expansive, nonnegative stencil) and the second interpolant (slopes <= max g' = e^{a/2}), so
e <= h^2 M_{a/2} (1 + e^{a/2}) / 8. Require e <= SAFETY * TOL * RMS_FLOOR (0.5 * 1e-6 * 0.1); per-step nRMSE is then
<= e / rms(target) < 1e-6 whenever rms(target) >= RMS_FLOOR (checked on every verification state).

Range. [0, 1]. Every bank input stays in [0, 1]: g_a and its interpolant are increasing with g(0) = 0, g(1) = 1, so
they map [0, 1] into itself, and v = s * u is a convex combination (r <= 0.33, 1 - 2r >= 0.34). Only roundoff
(~1e-16) can leave the range; there p is linear (slope s_0 = (e^a)-ish below 0, last secant slope above 1), and
the error is of the order of the excursion times |g' - slope|, i.e. negligible. Verified on the rollouts.

Check (rule 2/5, never data/): NumPy reference of the same scheme with exact g on own synthetic fields
(random smooth Fourier fields, periodic tanh bumps, both in [0, 1]), their 200-step reference rollouts, and
random uniform states.

Usage:  scripts/run_limited.sh uv run python -m src.build.fisher_kpp_exact_reaction
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.build.fisher_kpp_wsp import FisherKPPNet, breakpoints, count_params, flops_per_point, net_rollout
from src.eval.metrics import nrmse, nrmse_per_time
from src.reference.coarse_scheme import lap1d

PAIRS = [(2.5e-4, 1.0), (2.5e-4, 10.0), (1e-3, 1.0), (1e-3, 10.0)]
NX, DT, N_STEPS = 256, 0.005, 200
DX = 1.0 / NX
LO, HI = 0.0, 1.0
TOL, SAFETY, RMS_FLOOR = 1e-6, 0.5, 0.1
SEED_SMOOTH, SEED_BUMP, SEED_UNI = 2000, 2001, 2002     # own seeds
N_SMOOTH, N_BUMP, N_UNI = 64, 64, 256
VARIANTS = ("lie", "strang")
LABEL = {"lie": "a3-lie", "strang": "a3-strang"}
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "data" / "models" / "fisher_kpp_exact_reaction"   # write only
OUT = ROOT / "results" / "phase5" / "exact_reaction_build.json"


# ---------------------------------------------------------------- NumPy reference (exact g)
def logistic_flow(u, rho, h):
    """Exact flow map of du/dt = rho u (1 - u) over time h (closed form)."""
    e = math.exp(rho * h)
    return u * e / (1.0 + u * (e - 1.0))


def lie_step(u, nu, rho, dx, h):
    return logistic_flow(u + h * nu * lap1d(u, dx), rho, h)


def strang_step(u, nu, rho, dx, h):
    v = logistic_flow(u, rho, h / 2)
    return logistic_flow(v + h * nu * lap1d(v, dx), rho, h / 2)


REF = {"lie": lie_step, "strang": strang_step}


# ---------------------------------------------------------------- architecture
class StrangNet(nn.Module):
    """Half reaction (pointwise block, kernel 1), then diffusion + half reaction (kernel 3 block)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.react = FisherKPPNet(hidden, kernel_size=1)
        self.lie = FisherKPPNet(hidden, kernel_size=3)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.lie(self.react(u))


def build_model(variant: str, n_intervals: int) -> nn.Module:
    """Architecture only (PyTorch default init)."""
    return FisherKPPNet(n_intervals + 1) if variant == "lie" else StrangNet(n_intervals + 1)


# ---------------------------------------------------------------- weight writer (closed form)
def curvature_max(a: float) -> float:
    """max |g_a''| on [0, 1] (attained at v = 0 for a > 0)."""
    e = math.exp(a)
    return 2.0 * e * (e - 1.0)


def choose_intervals(variant: str, rho: float, dt: float = DT, lo: float = LO, hi: float = HI) -> int:
    a = rho * dt
    m = curvature_max(a) if variant == "lie" else curvature_max(a / 2) * (1.0 + math.exp(a / 2))
    h_max = math.sqrt(8.0 * SAFETY * TOL * RMS_FLOOR / m)
    return math.ceil((hi - lo) / h_max)


def step_bound(variant: str, rho: float, k: int) -> float:
    a, h = rho * DT, (HI - LO) / k
    m = curvature_max(a) if variant == "lie" else curvature_max(a / 2) * (1.0 + math.exp(a / 2))
    return h * h * m / 8.0


def interpolant(a: float, k: int, lo: float = LO, hi: float = HI):
    """Breakpoints x, values g_a(x), first slope s_0 and slope increments c_1..c_{K-1}."""
    x = breakpoints(k, lo, hi)
    gx = logistic_flow(x, 1.0, a)
    s = np.diff(gx) / np.diff(x)
    return x, gx, s[0], np.diff(s)


@torch.no_grad()
def write_block(block: FisherKPPNet, stencil, a: float, k: int, lo: float = LO, hi: float = HI) -> FisherKPPNet:
    stencil = np.asarray(stencil, dtype=np.float64)
    ks = stencil.size
    centre = np.zeros(ks)
    centre[ks // 2] = 1.0
    x, gx, s0, c = interpolant(a, k, lo, hi)
    w1, b1 = np.zeros((k + 1, 1, ks)), np.zeros(k + 1)
    w1[0, 0], w1[1, 0] = s0 * stencil - centre, -(s0 * stencil - centre)
    b1[0], b1[1] = gx[0] - s0 * x[0], -(gx[0] - s0 * x[0])
    w1[2:, 0] = stencil
    b1[2:] = -x[1:-1]
    w2 = np.zeros((1, k + 1, 1))
    w2[0, 0, 0], w2[0, 1, 0] = 1.0, -1.0
    w2[0, 2:, 0] = c
    b2 = np.zeros(1)
    dtype = block.conv1.weight.dtype
    for p, v in [(block.conv1.weight, w1), (block.conv1.bias, b1), (block.conv2.weight, w2), (block.conv2.bias, b2)]:
        p.copy_(torch.as_tensor(v, dtype=dtype))
    return block


def make_net(variant: str, nu: float, rho: float, n_intervals: int | None = None, dtype=torch.float64) -> nn.Module:
    k = choose_intervals(variant, rho) if n_intervals is None else n_intervals
    net = build_model(variant, k).to(dtype)
    r, a = nu * DT / DX**2, rho * DT
    stencil = [r, 1.0 - 2.0 * r, r]
    if variant == "lie":
        write_block(net, stencil, a, k)
    else:
        write_block(net.react, [1.0], a / 2, k)
        write_block(net.lie, stencil, a / 2, k)
    return net


# ---------------------------------------------------------------- verification (own synthetic inputs)
def synthetic_ics() -> np.ndarray:
    x = np.arange(NX) / NX
    rng = np.random.default_rng(SEED_SMOOTH)
    m = np.arange(1, 9)
    amp = rng.normal(size=(N_SMOOTH, 8, 1)) / m[None, :, None]
    ph = rng.uniform(0, 2 * np.pi, (N_SMOOTH, 8, 1))
    f = (amp * np.sin(2 * np.pi * m[None, :, None] * x + ph)).sum(1)
    f = (f - f.min(1, keepdims=True)) / (f.max(1, keepdims=True) - f.min(1, keepdims=True))
    lo, hi = rng.uniform(0.0, 0.3, (N_SMOOTH, 1)), rng.uniform(0.7, 1.0, (N_SMOOTH, 1))
    smooth = lo + (hi - lo) * f
    rng = np.random.default_rng(SEED_BUMP)
    c, half, w = (rng.uniform(0, 1, (N_BUMP, 1)), rng.uniform(0.05, 0.3, (N_BUMP, 1)),
                  rng.uniform(0.005, 0.05, (N_BUMP, 1)))
    d = (x - c + 0.5) % 1.0 - 0.5
    bump = 0.5 * (np.tanh((d + half) / w) - np.tanh((d - half) / w))
    return np.concatenate([smooth, bump])


def ref_rollout(variant, u0, nu, rho):
    out = [u0]
    for _ in range(N_STEPS):
        out.append(REF[variant](out[-1], nu, rho, DX, DT))
    return np.stack(out, axis=1)


@torch.no_grad()
def bank_inputs(variant, net, states, nu, dtype):
    """Inputs of every hinge bank along the given states (for the range check)."""
    if variant == "lie":
        return [states + DT * nu * lap1d(states, DX)]
    w = np.concatenate([net.react(torch.as_tensor(s, dtype=dtype)[:, None, :])[:, 0, :].double().numpy()
                        for s in np.array_split(states, max(1, len(states) // 1024))])
    return [states, w + DT * nu * lap1d(w, DX)]


@torch.no_grad()
def verify(variant: str, nu: float, rho: float, n_intervals: int | None = None) -> dict:
    k = choose_intervals(variant, rho) if n_intervals is None else n_intervals
    u0 = synthetic_ics()
    ref = ref_rollout(variant, u0, nu, rho)
    uni = np.random.default_rng(SEED_UNI).uniform(0.0, 1.0, (N_UNI, NX))
    states = np.concatenate([ref.reshape(-1, NX), uni])
    target = REF[variant](states, nu, rho, DX, DT)
    rms_min = float(np.sqrt(np.mean(target**2, axis=-1)).min())
    out = {"variant": LABEL[variant], "nu": nu, "rho": rho, "n_intervals": k, "n_breakpoints": k + 1,
           "n_banks": 1 if variant == "lie" else 2, "h": (HI - LO) / k, "range": [LO, HI],
           "bound_step_abs": step_bound(variant, rho, k), "rms_target_min": rms_min,
           "rms_floor_ok": rms_min >= RMS_FLOOR, "n_states": int(states.shape[0])}
    for name, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
        net = make_net(variant, nu, rho, k, dtype)
        pred = np.concatenate([net(torch.as_tensor(s, dtype=dtype)[:, None, :])[:, 0, :].double().numpy()
                               for s in np.array_split(states, max(1, len(states) // 1024))])  # bound memory
        per = nrmse_per_time(pred[:, None, :], target[:, None, :])[:, 0]
        roll = net_rollout(net, u0, N_STEPS, dtype)
        per_t = nrmse_per_time(roll[:, 1:], ref[:, 1:])
        ins = bank_inputs(variant, net, roll.reshape(-1, NX), nu, dtype)
        out[name] = {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
                     "abs_step_err_max": float(np.abs(pred - target).max()),
                     "nrmse_rollout": nrmse(roll[:, 1:], ref[:, 1:]),
                     "nrmse_rollout_final_step": float(per_t[:, -1].mean()),
                     "rollout_min": float(roll.min()), "rollout_max": float(roll.max()),
                     "bank_input_min": float(min(i.min() for i in ins)),
                     "bank_input_max": float(max(i.max() for i in ins)),
                     "finite": bool(np.isfinite(roll).all())}
    f = out["float64"]
    out["criterion_met"] = bool(out["rms_floor_ok"] and f["nrmse_step_max"] < TOL and f["finite"]
                                and f["bank_input_min"] >= LO - 1e-12 and f["bank_input_max"] <= HI + 1e-12)
    return out


@torch.no_grad()
def inspect(variant: str, nu: float, rho: float) -> dict:
    """Rule 6: stencil in the weights, hinge biases = -breakpoints, bank output = g at the breakpoints."""
    net = make_net(variant, nu, rho)
    r, a = nu * DT / DX**2, rho * DT
    blocks = [("lie", net, [r, 1 - 2 * r, r], a)] if variant == "lie" else \
        [("react", net.react, [1.0], a / 2), ("lie", net.lie, [r, 1 - 2 * r, r], a / 2)]
    res = {"r": r}
    for name, blk, st, aa in blocks:
        k = blk.conv1.out_channels - 1
        x = breakpoints(k)
        w1 = blk.conv1.weight[:, 0, :].numpy()
        b1 = blk.conv1.bias.numpy()
        w2 = blk.conv2.weight[0, :, 0].numpy()
        const = torch.as_tensor(np.repeat(x[:, None], 8, 1))[:, None, :]          # constant fields u = x_k
        px = blk(const)[:, 0, 0].numpy()
        xm = (x[:-1] + x[1:]) / 2
        pm = blk(torch.as_tensor(np.repeat(xm[:, None], 8, 1))[:, None, :])[:, 0, 0].numpy()
        res[name] = {"hinge_kernels_equal_stencil": bool(np.all(w1[2:] == np.array(st))),
                     "stencil": list(map(float, st)), "linear_kernel_ch0": w1[0].tolist(),
                     "linear_ch1_is_minus_ch0": bool(np.array_equal(w1[1], -w1[0])),
                     "hinge_biases_equal_minus_x": bool(np.array_equal(b1[2:], -x[1:-1])),
                     "conv2_hinge_weight_range": [float(w2[2:].min()), float(w2[2:].max())],
                     "conv2_hinge_weights_all_negative": bool(np.all(w2[2:] < 0)),
                     "max_abs_p_minus_g_at_breakpoints": float(np.abs(px - logistic_flow(x, 1.0, aa)).max()),
                     "max_abs_p_minus_g_at_midpoints": float(np.abs(pm - logistic_flow(xm, 1.0, aa)).max()),
                     "bound_h2M/8": (1.0 / k) ** 2 * curvature_max(aa) / 8}
    return res


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for variant in VARIANTS:
        for nu, rho in PAIRS:
            v = verify(variant, nu, rho)
            net = make_net(variant, nu, rho)
            total, nonzero = count_params(net)
            blocks = [net] if variant == "lie" else [net.react, net.lie]
            fl = sum(flops_per_point(b)["dense"] for b in blocks)
            res = {**v, "inspection": inspect(variant, nu, rho), "params_total": total, "params_nonzero": nonzero,
                   "flops_per_point_step_dense": fl, "flops_per_time_unit": fl * NX * round(1 / DT)}
            fn = MODEL_DIR / f"{LABEL[variant]}_nu{nu:g}_rho{rho:g}_K{v['n_intervals']}.pt"
            torch.save(net.state_dict(), fn)
            res["weights_file"] = str(fn.relative_to(ROOT))
            print(json.dumps({kk: res[kk] for kk in ("variant", "nu", "rho", "n_intervals", "params_total",
                                                       "params_nonzero", "criterion_met")}
                             | {"step_max64": v["float64"]["nrmse_step_max"],
                                "step_max32": v["float32"]["nrmse_step_max"],
                                "roll64": v["float64"]["nrmse_rollout"]}), flush=True)
            results.append(res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
