"""Approach 3 for Gray-Scott 2D: a weight-space programmed looped conv net (no training, no fitting).

One forward pass = one call of src.reference.coarse_scheme.gray_scott_step(a, b, d_A, d_B, f, k, dx, dt):

    A <- A + dt * (d_A lap5(A) - A B^2 + f (1 - A))
    B <- B + dt * (d_B lap5(B) + A B^2 - (f + k) B)

on a 2-channel state x = (A, B) of shape (batch, 2, 64, 64), domain [-1, 1]^2 periodic, dx = 1/32, dt = 1.
One stored snapshot (10 time units) = 10 loops.

Architecture (constructor GrayScottNet / build_model, standard layers only, trainable as is):

    x_new = x + lin(x) + out(relu(prod(mix(relu(sq(x))))))
    lin  = Conv2d(2, 2, 3, circular padding)       linear part: diffusion stencil and linear reaction
    sq   = Conv2d(2, H1, 1)   H1 = K_B + 2         hinges for B^2 plus a +-A pass-through pair
    mix  = Conv2d(H1, 2, 1)                        linear bottleneck: s = A + q, d = A - q (q ~ B^2)
    prod = Conv2d(2, H2, 1)   H2 = K_s + K_d       hinges for s^2 and d^2
    out  = Conv2d(H2, 2, 1)                        dt (s^2 - d^2) / 4 = dt A q into -A, +B

Weights (writer write_weights, closed form from d_A, d_B, f, k, dx, dt, the ranges and the lattice spacings):

* Linear part, exact. r_A = d_A dt / dx^2, r_B = d_B dt / dx^2. lin.weight[0, 0] = r_A [[0,1,0],[1,-4,1],[0,1,0]]
  with -dt f added on the centre tap, lin.weight[1, 1] = r_B [...] with -dt (f + k) on the centre tap, cross
  kernels 0, bias (dt f, 0). With the residual this is A + dt (d_A lap5 A + f (1 - A)), B + dt (d_B lap5 B - (f + k) B).
* Squares, closed-form piecewise-linear interpolants with fixed evenly spaced breakpoints. For a lattice of
  spacing h containing 0 and a range [lo, hi] (lo <= 0 <= hi, both on the lattice) the interpolant of v^2 is
      P(v) = sum_{j=0}^{n_r-1} c_j relu(v - j h) + sum_{j=0}^{n_l-1} c_j relu(-v - j h),
      c_0 = h, c_j = 2 h (j >= 1),  n_r = hi / h, n_l = -lo / h,
  i.e. two mirrored hinge banks (slope increments of v^2 between neighbouring breakpoints). P(x_j) = x_j^2
  exactly at every breakpoint x_j = j h, P >= 0, no large constant and no cancellation. K = n_r + n_l hinges,
  K + 1 breakpoints. No least squares, no fitting, no gradient steps.
* Product. q = P_B(B) ~ B^2 (lattice h_B), then A q = (s^2 - d^2) / 4 with s = A + q, d = A - q, both squares
  with the same interpolant P (lattice h) on their own ranges. A reaches the bottleneck exactly through
  relu(A) - relu(-A). Because s and d use the same lattice and P is even, the product error is exactly 0
  where B = 0 (s = d) or A = 0 (s = -d).

Error bound and choice of the lattices. On every interval the interpolation error of v^2 is
(v - x_j)(x_{j+1} - v) in [0, h^2 / 4]. Hence for (A, B) in the box
    |A_net B^2_net - A B^2| <= |A| h_B^2 / 4 + h^2 / 16
(first term: error of q times A; second: (e(s) - e(d)) / 4 with e(s), e(d) in [0, h^2/4]) and the per-step
error of both channels is pointwise at most E = dt (a_max h_B^2 / 4 + h^2 / 16), a_max = max |A|. The per-step
nRMSE is at most E / rms(target). We require E <= SAFETY * TOL * RMS_FLOOR (TOL = 1e-6, SAFETY = 0.5,
RMS_FLOOR = 0.25) and minimise the hinge count K_B + K_s + K_d = L_B / h_B + L_sd / h under this constraint
(Lagrange: x / y = (alpha / beta)^(2/3) with x = a_max h_B^2 / 4, y = h^2 / 16, alpha = L_B sqrt(a_max / 4),
beta = L_sd / 4), then round the lattice densities 1 / h_B and 1 / h up to multiples of 10 (rounding up only
lowers E). RMS_FLOOR is an assumption on the states, checked on every verification state.
d_A, d_B, f, k do not enter the lattices (linear terms are exact), so all six regimes share the same reaction
sub-network and differ only in the 3x3 linear conv.

Approximation ranges (chosen from what the coarse scheme does on our own states, not [0, 1]). With dt = 1 the
explicit scheme has a strong transient: on The Well's Gaussian ICs (A = 1, B = 1 at the same points) B overshoots to
about 2.05 and A to -0.34 within 2 to 13 sub-steps; on the Fourier ICs (which already start with B in about
[-0.25, 0.25] and A up to 1.25) A reaches 1.53 and B -0.55 over the first 100 to 130 sub-steps. Observed over
6 regimes x 64 ICs x 300 sub-steps (seeds 20000+): A in [-0.34, 1.53], B in [-0.55, 2.05]. We take the box
    A in [-0.5, 1.7],  B in [-0.7, 2.2]
(margin about 0.15) and derive the other ranges from it: q in [0, 4.84], s in [-0.5, 6.54], d in [-5.34, 1.7].
Outside the box the banks extrapolate linearly with the last slope (error (v - hi)^2 beyond the end).

Verification (own inputs only, never data/): ICs from src.reference.exponax_gray_scott.ic_gaussians and ic_fourier
at n = 64 with np.random.default_rng(seed), seeds >= 10000, their NumPy coarse rollouts (1000 sub-steps), and random
uniform states in the box.

Usage:  uv run python -m src.build.gray_scott_wsp [--record --build-meta JSON] [--regimes gliders,maze]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from src.eval.metrics import nrmse_per_time
from src.reference.coarse_scheme import gray_scott_rollout, gray_scott_step

REGIMES = {"gliders": (0.014, 0.054), "bubbles": (0.098, 0.057), "maze": (0.029, 0.057),
           "worms": (0.058, 0.065), "spirals": (0.018, 0.051), "spots": (0.030, 0.062)}
D_A, D_B = 2e-5, 1e-5
N, L = 64, 2.0
DX = L / N                       # 1/32
DT = 1.0
A_RANGE = (-0.5, 1.7)
B_RANGE = (-0.7, 2.2)
TOL, SAFETY, RMS_FLOOR = 1e-6, 0.5, 0.25
SEED_BASE = 10000                # own seeds (>= 10000), never the dataset seeds 1000 r + {0, 1, 2}
N_GAUSS, N_FOURIER, N_UNIFORM = 4, 4, 16
N_ROLL = 1000                    # sub-steps of the verification rollouts
CHECK_STEPS = list(range(0, 21)) + list(range(25, N_ROLL + 1, 25))   # rollout states used in the step check
ROLL_CHECKPOINTS = (10, 100, 1000)


# ---------------------------------------------------------------- architecture (no weights)
class GrayScottNet(nn.Module):
    """x_new = x + lin(x) + out(relu(prod(mix(relu(sq(x)))))); x: (batch, 2, ny, nx). Loop it n times for n steps."""

    def __init__(self, hidden_sq: int, hidden_prod: int, kernel_size: int = 3):
        super().__init__()
        self.lin = nn.Conv2d(2, 2, kernel_size, padding=kernel_size // 2, padding_mode="circular")
        self.sq = nn.Conv2d(2, hidden_sq, 1)
        self.mix = nn.Conv2d(hidden_sq, 2, 1)
        self.prod = nn.Conv2d(2, hidden_prod, 1)
        self.out = nn.Conv2d(hidden_prod, 2, 1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.lin(x) + self.out(self.act(self.prod(self.mix(self.act(self.sq(x))))))


# ---------------------------------------------------------------- lattices and ranges (closed form)
def derived_ranges(a_range=A_RANGE, b_range=B_RANGE) -> dict:
    a_lo, a_hi = a_range
    b_lo, b_hi = b_range
    q_hi = max(b_lo**2, b_hi**2)
    return {"A": (a_lo, a_hi), "B": (b_lo, b_hi), "q": (0.0, q_hi),
            "s": (a_lo, a_hi + q_hi), "d": (a_lo - q_hi, a_hi), "a_max": max(abs(a_lo), abs(a_hi))}


def choose_lattices(dt: float = DT, a_range=A_RANGE, b_range=B_RANGE, tol: float = TOL, safety: float = SAFETY,
                    rms_floor: float = RMS_FLOOR) -> tuple[int, int]:
    """Lattice densities (breakpoints per unit) m_b = 1 / h_B and m = 1 / h, multiples of 10."""
    r = derived_ranges(a_range, b_range)
    eps = safety * tol * rms_floor / dt
    len_b = r["B"][1] - r["B"][0]
    len_sd = (r["s"][1] - r["s"][0]) + (r["d"][1] - r["d"][0])
    alpha, beta = len_b * math.sqrt(r["a_max"] / 4.0), len_sd / 4.0
    ratio = (alpha / beta) ** (2.0 / 3.0)            # x / y at the optimum
    x = eps * ratio / (1.0 + ratio)
    y = eps - x
    h_b, h = math.sqrt(4.0 * x / r["a_max"]), 4.0 * math.sqrt(y)
    return 10 * math.ceil(1.0 / h_b / 10.0), 10 * math.ceil(1.0 / h / 10.0)


def bank(lo: float, hi: float, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirrored hinge bank for v^2 on [lo, hi], lattice spacing 1/m (lo <= 0 <= hi rounded outward to the lattice).
    Returns sign sigma, offset t >= 0 and coefficient c per hinge: P(v) = sum c relu(sigma v - t)."""
    n_r = math.ceil(hi * m - 1e-9)
    n_l = math.ceil(-lo * m - 1e-9)
    h = 1.0 / m
    t = np.concatenate([np.arange(n_r), np.arange(n_l)]) * h
    sigma = np.concatenate([np.ones(n_r), -np.ones(n_l)])
    c = np.where(t == 0.0, h, 2.0 * h)
    return sigma, t, c


def bank_breakpoints(lo: float, hi: float, m: int) -> np.ndarray:
    return np.arange(-math.ceil(-lo * m - 1e-9), math.ceil(hi * m - 1e-9) + 1) / m


def widths(m_b: int, m: int, a_range=A_RANGE, b_range=B_RANGE) -> tuple[int, int]:
    r = derived_ranges(a_range, b_range)
    k_b = bank(*r["B"], m_b)[0].size
    k_s, k_d = bank(*r["s"], m)[0].size, bank(*r["d"], m)[0].size
    return k_b + 2, k_s + k_d


def build_model(m_b: int, m: int, a_range=A_RANGE, b_range=B_RANGE) -> GrayScottNet:
    """Architecture only (PyTorch default random init)."""
    return GrayScottNet(*widths(m_b, m, a_range, b_range))


def step_error_bound(m_b: int, m: int, dt: float = DT, a_range=A_RANGE, b_range=B_RANGE) -> float:
    a_max = derived_ranges(a_range, b_range)["a_max"]
    return dt * (a_max / (4.0 * m_b**2) + 1.0 / (16.0 * m**2))


# ---------------------------------------------------------------- weight writer (closed form)
@torch.no_grad()
def write_weights(model: GrayScottNet, d_a: float, d_b: float, f: float, k: float, dx: float, dt: float,
                  m_b: int, m: int, a_range=A_RANGE, b_range=B_RANGE) -> GrayScottNet:
    r = derived_ranges(a_range, b_range)
    lap = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    w_lin = np.zeros((2, 2, 3, 3))
    w_lin[0, 0] = d_a * dt / dx**2 * lap
    w_lin[0, 0, 1, 1] += -dt * f
    w_lin[1, 1] = d_b * dt / dx**2 * lap
    w_lin[1, 1, 1, 1] += -dt * (f + k)
    b_lin = np.array([dt * f, 0.0])

    # sq: channel 0 = relu(A), 1 = relu(-A), 2.. = B^2 hinges relu(sigma B - t)
    sg_b, t_b, c_b = bank(*r["B"], m_b)
    h1 = sg_b.size + 2
    w_sq = np.zeros((h1, 2, 1, 1))
    b_sq = np.zeros(h1)
    w_sq[0, 0], w_sq[1, 0] = 1.0, -1.0
    w_sq[2:, 1, 0, 0] = sg_b
    b_sq[2:] = -t_b

    # mix: s = A + q, d = A - q, q = sum c_b * hinge
    w_mix = np.zeros((2, h1, 1, 1))
    w_mix[:, 0, 0, 0], w_mix[:, 1, 0, 0] = 1.0, -1.0
    w_mix[0, 2:, 0, 0], w_mix[1, 2:, 0, 0] = c_b, -c_b
    b_mix = np.zeros(2)

    # prod: hinges of s (input 0) then of d (input 1), same lattice 1/m
    sg_s, t_s, c_s = bank(*r["s"], m)
    sg_d, t_d, c_d = bank(*r["d"], m)
    h2 = sg_s.size + sg_d.size
    w_prod = np.zeros((h2, 2, 1, 1))
    w_prod[:sg_s.size, 0, 0, 0] = sg_s
    w_prod[sg_s.size:, 1, 0, 0] = sg_d
    b_prod = -np.concatenate([t_s, t_d])

    # out: A q = (P(s) - P(d)) / 4 -> -dt A q into A, +dt A q into B
    coef = np.concatenate([c_s, -c_d]) * dt / 4.0
    w_out = np.zeros((2, h2, 1, 1))
    w_out[0, :, 0, 0], w_out[1, :, 0, 0] = -coef, coef
    b_out = np.zeros(2)

    assert model.sq.out_channels == h1 and model.prod.out_channels == h2, "build_model / write_weights mismatch"
    dtype = model.lin.weight.dtype
    for p, v in [(model.lin.weight, w_lin), (model.lin.bias, b_lin), (model.sq.weight, w_sq), (model.sq.bias, b_sq),
                 (model.mix.weight, w_mix), (model.mix.bias, b_mix), (model.prod.weight, w_prod),
                 (model.prod.bias, b_prod), (model.out.weight, w_out), (model.out.bias, b_out)]:
        p.copy_(torch.as_tensor(v, dtype=dtype))
    return model


def make_net(f: float, k: float, m_b: int | None = None, m: int | None = None, dtype=torch.float64,
             d_a: float = D_A, d_b: float = D_B, dx: float = DX, dt: float = DT,
             a_range=A_RANGE, b_range=B_RANGE) -> GrayScottNet:
    """Defaults = the phase 2 network (64 x 64, dt = 1, box A_RANGE x B_RANGE). The phase 3 coarse networks pass
    their own dx, dt and box (src/build/coarsening_wsp.py)."""
    if m_b is None or m is None:
        m_b, m = choose_lattices(dt, a_range, b_range)
    return write_weights(build_model(m_b, m, a_range, b_range).to(dtype), d_a, d_b, f, k, dx, dt, m_b, m,
                         a_range, b_range)


# ---------------------------------------------------------------- counting
def count_params(model: nn.Module) -> tuple[int, int]:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() for t in tensors), sum(int((t != 0).sum()) for t in tensors)


def flops_per_point(model: GrayScottNet) -> dict:
    """Analytic count per grid point per step. MAC = 2 FLOPs; bias add, ReLU, residual/branch add = 1 FLOP each."""
    h1, h2 = model.sq.out_channels, model.prod.out_channels
    ks = model.lin.kernel_size[0] * model.lin.kernel_size[1]
    dense = (2 * 2 * 2 * ks + 2) + (2 * 2 * h1 + h1 + h1) + (2 * h1 * 2 + 2) + (2 * 2 * h2 + h2 + h2) \
        + (2 * h2 * 2 + 2) + 2 * 2
    nz = lambda t: int((t != 0).sum())
    sparse = sum(2 * nz(c.weight) + nz(c.bias) for c in (model.lin, model.sq, model.mix, model.prod, model.out)) \
        + h1 + h2 + 2 * 2
    return {"dense": dense, "nonzero_only": sparse}


def memory_mb(net: GrayScottNet, batch: int, bytes_per: int) -> float:
    """Analytic inference memory upper bound: parameters + every activation of one step alive at once
    (input, padded input, lin out, sq out (ReLU in place), mix out, prod out (ReLU in place), out, two sums)."""
    total, _ = count_params(net)
    h1, h2 = net.sq.out_channels, net.prod.out_channels
    acts = batch * (2 * N * N + 2 * (N + 2) ** 2 + 2 * N * N + h1 * N * N + 2 * N * N + h2 * N * N + 3 * 2 * N * N)
    return (total + acts) * bytes_per / 2**20


# ---------------------------------------------------------------- metrics
def vrmse_per_sample(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """The Well's VRMSE: per sample and channel sqrt(mean((p - t)^2) / (var(t) + eps)), mean over channels.
    pred, target: (n, 2, ny, nx)."""
    mse = np.mean((pred - target) ** 2, axis=(-2, -1))
    var = np.var(target, axis=(-2, -1))
    return np.sqrt(mse / (var + eps)).mean(-1)


def in_box(x: np.ndarray, a_range=A_RANGE, b_range=B_RANGE) -> bool:
    return bool(x[:, 0].min() >= a_range[0] and x[:, 0].max() <= a_range[1]
                and x[:, 1].min() >= b_range[0] and x[:, 1].max() <= b_range[1])


# ---------------------------------------------------------------- verification
def verification_ics(regime_index: int, f: float, k: float) -> tuple[np.ndarray, list[int]]:
    from src.reference.exponax_gray_scott import ic_fourier, ic_gaussians  # own seeds only
    seed = SEED_BASE + 10 * regime_index
    rng = np.random.default_rng(seed)
    ics = [ic_gaussians(rng, N) for _ in range(N_GAUSS)] + [ic_fourier(rng, N, f, k) for _ in range(N_FOURIER)]
    x0 = np.stack(ics).astype(np.float64)
    assert x0.shape == (N_GAUSS + N_FOURIER, 2, N, N)
    return x0, [seed]


def coarse_states(x0: np.ndarray, f: float, k: float) -> np.ndarray:
    """States of the NumPy coarse rollouts at CHECK_STEPS: (len(CHECK_STEPS) * n_ic, 2, N, N)."""
    a, b = x0[:, 0].copy(), x0[:, 1].copy()
    keep = set(CHECK_STEPS)
    out = []
    for t in range(N_ROLL + 1):
        if t in keep:
            out.append(np.stack([a, b], 1))
        if t < N_ROLL:
            a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
    return np.concatenate(out, 0)


def uniform_states(regime_index: int) -> np.ndarray:
    rng = np.random.default_rng(SEED_BASE + 10 * regime_index + 1)
    a = rng.uniform(*A_RANGE, (N_UNIFORM, N, N))
    b = rng.uniform(*B_RANGE, (N_UNIFORM, N, N))
    return np.stack([a, b], 1)


@torch.no_grad()
def net_apply(net: GrayScottNet, x: np.ndarray, dtype, chunk: int = 8) -> np.ndarray:
    out = [net(torch.as_tensor(x[i:i + chunk], dtype=dtype)).double().numpy() for i in range(0, len(x), chunk)]
    return np.concatenate(out, 0)


@torch.no_grad()
def rollout_compare(net: GrayScottNet, x0: np.ndarray, f: float, k: float, dtype) -> dict:
    """Network rollout vs NumPy coarse rollout, N_ROLL sub-steps, error at every step."""
    a, b = x0[:, 0].copy(), x0[:, 1].copy()
    u = torch.as_tensor(x0, dtype=dtype)
    per_t, lo, hi, finite = [], [np.inf, np.inf], [-np.inf, -np.inf], True
    cps = {}
    for t in range(1, N_ROLL + 1):
        a, b = gray_scott_step(a, b, D_A, D_B, f, k, DX, DT)
        u = net(u)
        p = u.double().numpy()
        ref = np.stack([a, b], 1)
        finite &= bool(np.isfinite(p).all())
        per_t.append(nrmse_per_time(p[:, None], ref[:, None])[:, 0])
        for c in range(2):
            lo[c], hi[c] = min(lo[c], float(p[:, c].min())), max(hi[c], float(p[:, c].max()))
        if t in ROLL_CHECKPOINTS:
            pt = np.stack(per_t, 1)                       # (n, t)
            cps[str(t)] = {"nrmse_at_t": float(pt[:, -1].mean()), "nrmse_mean_1_to_t": float(pt.mean()),
                           "vrmse_at_t": float(vrmse_per_sample(p, ref).mean()),
                           "abs_err_max_at_t": float(np.abs(p - ref).max())}
    pt = np.stack(per_t, 1)
    over = np.nonzero(pt.mean(0) > 0.1)[0]
    return {"checkpoints": cps, "nrmse_rollout": float(pt.mean()), "nrmse_max_any_step": float(pt.max()),
            "stable_horizon_vs_coarse": int(over[0]) if over.size else N_ROLL,
            "A_range": [lo[0], hi[0]], "B_range": [lo[1], hi[1]], "finite": finite,
            "inside_box": bool(finite and lo[0] >= A_RANGE[0] and hi[0] <= A_RANGE[1]
                               and lo[1] >= B_RANGE[0] and hi[1] <= B_RANGE[1])}


def verify(name: str, log=print) -> dict:
    ri = list(REGIMES).index(name)
    f, k = REGIMES[name]
    m_b, m = choose_lattices(DT)
    t0 = time.perf_counter()
    x0, seeds = verification_ics(ri, f, k)
    states = np.concatenate([coarse_states(x0, f, k), uniform_states(ri)], 0)
    target = np.stack(gray_scott_step(states[:, 0], states[:, 1], D_A, D_B, f, k, DX, DT), 1)
    rms_min = float(np.sqrt(np.mean(target**2, axis=(1, 2, 3))).min())
    bound = step_error_bound(m_b, m)
    out = {"regime": name, "f": f, "k": k, "m_b": m_b, "m": m, "h_B": 1.0 / m_b, "h": 1.0 / m,
           "n_states": int(states.shape[0]), "states_in_box": in_box(states),
           "state_range_A": [float(states[:, 0].min()), float(states[:, 0].max())],
           "state_range_B": [float(states[:, 1].min()), float(states[:, 1].max())],
           "rms_target_min": rms_min, "rms_floor_ok": rms_min >= RMS_FLOOR,
           "bound_step_abs": bound, "bound_step_nrmse": bound / rms_min, "seeds": {"ic": seeds[0],
                                                                                   "uniform": seeds[0] + 1}}
    n_roll_ic = [0, N_GAUSS]                         # one Gaussian and one Fourier IC
    for dname, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
        net = make_net(f, k, m_b, m, dtype=dtype)
        pred = net_apply(net, states, dtype)
        per = nrmse_per_time(pred[:, None], target[:, None])[:, 0]
        r = {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
             "abs_step_err_max": float(np.abs(pred - target).max()),
             "nrmse_step_mean_ic_rollout_states": float(per[:-N_UNIFORM].mean()),
             "nrmse_step_mean_uniform_states": float(per[-N_UNIFORM:].mean())}
        log(f"[{name} {dname}] step check done ({time.perf_counter() - t0:.0f} s): {json.dumps(r)}")
        r["rollout"] = rollout_compare(net, x0[n_roll_ic], f, k, dtype)
        log(f"[{name} {dname}] rollout done ({time.perf_counter() - t0:.0f} s): {json.dumps(r['rollout'])}")
        out[dname] = r
    f64 = out["float64"]
    out["criterion_met"] = bool(out["states_in_box"] and out["rms_floor_ok"] and f64["nrmse_step_max"] < TOL
                                and f64["rollout"]["finite"] and f64["rollout"]["inside_box"])
    out["verify_seconds"] = time.perf_counter() - t0
    return out


# ---------------------------------------------------------------- weight inspection
@torch.no_grad()
def inspect(f: float, k: float) -> dict:
    m_b, m = choose_lattices(DT)
    net = make_net(f, k, m_b, m)
    r = derived_ranges()
    ra, rb = D_A * DT / DX**2, D_B * DT / DX**2
    lap = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    wl = net.lin.weight.numpy()
    w_sq, b_sq = net.sq.weight.numpy()[:, :, 0, 0], net.sq.bias.numpy()
    w_mix = net.mix.weight.numpy()[:, :, 0, 0]
    w_prod, b_prod = net.prod.weight.numpy()[:, :, 0, 0], net.prod.bias.numpy()
    w_out = net.out.weight.numpy()[:, :, 0, 0]
    k_s = bank(*r["s"], m)[0].size

    # breakpoints read back from the biases (hinge position = -bias / weight)
    bp_b = np.unique(np.round(-b_sq[2:] / w_sq[2:, 1], 12))
    bp_sd = np.unique(np.round(np.concatenate([-b_prod[:k_s] / w_prod[:k_s, 0], -b_prod[k_s:] / w_prod[k_s:, 1]]), 12))

    # exactness at breakpoints and max error in between, read off the network's own sub-blocks
    def q_net(bv):
        x = torch.zeros(1, 2, 1, bv.size, dtype=torch.float64)
        x[0, 1, 0] = torch.as_tensor(bv)
        sd = net.mix(torch.relu(net.sq(x)))[0, :, 0].numpy()
        return (sd[0] - sd[1]) / 2.0
    xb = bank_breakpoints(*r["B"], m_b)
    mid = (xb[1:] + xb[:-1]) / 2
    def aq_net(av, qv):                               # dt A q from the prod / out block, fed (s, d) directly
        sd = torch.as_tensor(np.stack([av + qv, av - qv])[None, :, None, :])
        return -net.out(torch.relu(net.prod(sd)))[0, 0, 0].numpy()
    rng = np.random.default_rng(SEED_BASE + 999)
    av, qv = rng.uniform(*r["A"], 20000), rng.uniform(*r["q"], 20000)
    vals = np.concatenate([p.numpy().ravel() for p in net.parameters()])
    return {
        "r_A": ra, "r_B": rb,
        "lin_kernel_A_from_A": wl[0, 0].tolist(), "lin_kernel_B_from_B": wl[1, 1].tolist(),
        "lin_kernel_A_from_A_plus_dt_f_centre_over_r_A": ((wl[0, 0] + DT * f * (lap == -4)) / ra).tolist(),
        "lin_kernel_B_from_B_plus_dt_fk_centre_over_r_B": ((wl[1, 1] + DT * (f + k) * (lap == -4)) / rb).tolist(),
        "lin_stencils_exact": bool(np.allclose(wl[0, 0], ra * lap - DT * f * (lap == -4), rtol=0, atol=1e-15)
                                   and np.allclose(wl[1, 1], rb * lap - DT * (f + k) * (lap == -4), rtol=0, atol=1e-15)),
        "lin_cross_kernels_zero": bool((wl[0, 1] == 0).all() and (wl[1, 0] == 0).all()),
        "lin_bias": net.lin.bias.numpy().tolist(), "expected_lin_bias": [DT * f, 0.0],
        "sq_A_pair_weights": w_sq[:2].tolist(),
        "sq_B_hinge_weights_distinct": sorted(set(w_sq[2:, 1].tolist())), "sq_B_hinges_read_A": bool((w_sq[2:, 0] != 0).any()),
        "B_breakpoints_n": int(bp_b.size), "B_breakpoints_first_last": [float(bp_b[0]), float(bp_b[-1])],
        "B_breakpoint_spacing_minmax": [float(np.diff(bp_b).min()), float(np.diff(bp_b).max())],
        "mix_weights_distinct": sorted(set(np.round(w_mix.ravel(), 15).tolist())),
        "expected_mix": [-1.0, -2.0 / m_b, -1.0 / m_b, 0.0, 1.0 / m_b, 2.0 / m_b, 1.0],
        "prod_weights_distinct": sorted(set(w_prod.ravel().tolist())),
        "sd_breakpoints_n": int(bp_sd.size), "sd_breakpoints_first_last": [float(bp_sd[0]), float(bp_sd[-1])],
        "sd_breakpoint_spacing_minmax": [float(np.diff(bp_sd).min()), float(np.diff(bp_sd).max())],
        "out_weights_distinct": sorted(set(np.round(w_out.ravel(), 15).tolist())),
        "expected_out": [-DT / (2 * m), -DT / (4 * m), 0.0, DT / (4 * m), DT / (2 * m)],
        "all_biases_out_mix_zero": bool((net.mix.bias == 0).all() and (net.out.bias == 0).all()),
        "n_distinct_values_all_params": int(np.unique(np.round(vals, 14)).size),
        "n_params": int(vals.size),
        "q_err_at_breakpoints_max": float(np.abs(q_net(xb) - xb**2).max()),
        "q_err_at_midpoints_minmax": [float((q_net(mid) - mid**2).min()), float((q_net(mid) - mid**2).max())],
        "q_err_theory_midpoint_h2_over_4": 0.25 / m_b**2,
        "dtAq_err_random_maxabs": float(np.abs(aq_net(av, qv) - DT * av * qv).max()),
        "dtAq_err_theory_bound_h2_over_16": DT / (16 * m**2),
        "dtAq_err_at_A0_or_q0_maxabs": float(max(np.abs(aq_net(np.zeros(1000), qv[:1000])).max(),
                                                 np.abs(aq_net(av[:1000], np.zeros(1000))).max())),
    }


# ---------------------------------------------------------------- timing
def timing(f: float, k: float, device: str, dtype, batch: int, steps: int = 10, reps: int = 3) -> float:
    """Seconds per time unit (1 / DT steps) for a batch of trajectories, best of reps after one warm-up."""
    net = make_net(f, k, dtype=torch.float64).to(device=device, dtype=dtype)
    u0 = torch.rand(batch, 2, N, N, dtype=dtype, device=device)
    sync = (torch.mps.synchronize if device == "mps" else (lambda: None))
    best = float("inf")
    with torch.no_grad():
        for rep in range(reps + 1):
            u = u0
            sync()
            t0 = time.perf_counter()
            for _ in range(steps):
                u = net(u)
            sync()
            el = time.perf_counter() - t0
            if rep > 0:
                best = min(best, el)
    return best / (steps * DT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="append one record per regime to results/runs.jsonl")
    ap.add_argument("--build-meta", default="{}", help="JSON with build_cost / llm_settings to store")
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args()
    meta = json.loads(args.build_meta)
    log = lambda s: print(s, flush=True)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    m_b, m = choose_lattices(DT)
    r = derived_ranges()
    for name in args.regimes.split(","):
        f, k = REGIMES[name]
        v = verify(name, log)
        ins = inspect(f, k)
        net = make_net(f, k)
        total, nonzero = count_params(net)
        fl = flops_per_point(net)
        steps_per_unit = round(1.0 / DT)
        wall = {}
        if not args.no_timing:
            wall = {f"{dev}_float32_batch{b}": timing(f, k, dev, torch.float32, b) for dev in devices for b in (1, 8)}
            wall["cpu_float64_batch1"] = timing(f, k, "cpu", torch.float64, 1)
        approx = {
            "functions": "q = B^2 (lattice h_B), then A q = ((A + q)^2 - (A - q)^2) / 4 (lattice h), "
                         "piecewise-linear interpolants, mirrored hinge banks around 0",
            "box": {"A": list(A_RANGE), "B": list(B_RANGE)},
            "ranges": {key: list(r[key]) for key in ("A", "B", "q", "s", "d")},
            "lattice_density_B": m_b, "lattice_density_sd": m, "h_B": 1.0 / m_b, "h": 1.0 / m,
            "n_hinges_B": net.sq.out_channels - 2, "n_breakpoints_B": net.sq.out_channels - 2 + 1,
            "n_hinges_s": bank(*r["s"], m)[0].size, "n_hinges_d": bank(*r["d"], m)[0].size,
            "n_breakpoints_s": bank(*r["s"], m)[0].size + 1, "n_breakpoints_d": bank(*r["d"], m)[0].size + 1,
            "rule": "E = dt (max|A| h_B^2 / 4 + h^2 / 16) <= 0.5 * 1e-6 * 0.25, hinge count minimised (Lagrange), "
                    "1/h_B and 1/h rounded up to multiples of 10",
            "bound_step_abs": v["bound_step_abs"], "rms_target_min": v["rms_target_min"],
        }
        summary = {**v, "inspection": ins, "approximation": approx, "params_total": total,
                   "params_nonzero": nonzero, "flops_per_point_step": fl,
                   "flops_per_time_unit": fl["dense"] * N * N * steps_per_unit,
                   "peak_memory_mb_batch1_float32": memory_mb(net, 1, 4), "wallclock_s_per_time_unit": wall}
        print("SUMMARY " + json.dumps(summary), flush=True)
        if args.record:
            from src.eval.records import append, hardware
            f64, f32 = v["float64"], v["float32"]
            cp = lambda d: {t: {"nrmse_at_t": c["nrmse_at_t"], "nrmse_mean_1_to_t": c["nrmse_mean_1_to_t"],
                                "vrmse_at_t": c["vrmse_at_t"]} for t, c in d["rollout"]["checkpoints"].items()}
            append({
                "approach": 3, "test_case": "gray_scott_2d",
                "params": {"regime": name, "f": f, "k": k, "d_A": D_A, "d_B": D_B},
                "grid": N, "dt": DT, "coarsening": 1,
                "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                "note": "nrmse_step / nrmse_rollout / stable_horizon vs the fine reference: left to the evaluation "
                        "session; *_vs_coarse fields are against src.reference.coarse_scheme.gray_scott_step (dt = 1)",
                "nrmse_step_vs_coarse": f64["nrmse_step_mean"], "nrmse_step_vs_coarse_max": f64["nrmse_step_max"],
                "nrmse_rollout_vs_coarse": f64["rollout"]["nrmse_rollout"],
                "nrmse_rollout_vs_coarse_checkpoints": cp(f64),
                "nrmse_step_vs_coarse_float32": f32["nrmse_step_mean"],
                "nrmse_step_vs_coarse_max_float32": f32["nrmse_step_max"],
                "nrmse_rollout_vs_coarse_float32": f32["rollout"]["nrmse_rollout"],
                "nrmse_rollout_vs_coarse_checkpoints_float32": cp(f32),
                "stable_horizon_vs_coarse": f64["rollout"]["stable_horizon_vs_coarse"],
                "stable_horizon_vs_coarse_float32": f32["rollout"]["stable_horizon_vs_coarse"],
                "float_precision": "float64 (headline fields); float32 in *_float32 fields",
                "approximation": approx,
                "architecture": f"x + Conv2d(2,2,3,circular)(x) + Conv2d({net.prod.out_channels},2,1)(ReLU(Conv2d(2,"
                                f"{net.prod.out_channels},1)(Conv2d({net.sq.out_channels},2,1)(ReLU(Conv2d(2,"
                                f"{net.sq.out_channels},1)(x))))))",
                "verification": {"states": f"{N_GAUSS} ic_gaussians + {N_FOURIER} ic_fourier (n=64, "
                                           f"default_rng({v['seeds']['ic']})), their NumPy coarse rollouts at sub-steps "
                                           f"0..20 and every 25 up to {N_ROLL}, + {N_UNIFORM} uniform box states "
                                           f"(default_rng({v['seeds']['uniform']})); rollouts: 1 Gaussian + 1 Fourier IC, "
                                           f"{N_ROLL} sub-steps",
                                 "n_states": v["n_states"], "criterion_met": v["criterion_met"],
                                 "rollout_range_float64": {"A": f64["rollout"]["A_range"], "B": f64["rollout"]["B_range"]},
                                 "rollout_range_float32": {"A": f32["rollout"]["A_range"], "B": f32["rollout"]["B_range"]},
                                 "rollout_inside_box": [f64["rollout"]["inside_box"], f32["rollout"]["inside_box"]]},
                "params_total": total, "params_nonzero": nonzero,
                "flops_per_time_unit": fl["dense"] * N * N * steps_per_unit,
                "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * N * N * steps_per_unit,
                "flops_method": "analytic per grid point per step (MAC = 2, bias/ReLU/add = 1) x 4096 points x 1 step "
                                "per time unit; dense = as executed by PyTorch, nonzero_only = structural",
                "peak_memory_mb": memory_mb(net, 1, 4),
                "peak_memory_method": "analytic upper bound, inference, batch 1, float32: parameters + all activations "
                                      "of one step alive at once",
                "wallclock_s_per_time_unit": wall,
                "wallclock_hardware": hardware() + f", torch {torch.__version__}; 10 steps, best of 3 after warm-up; "
                                      "machine shared with other jobs",
                "build_cost": meta.get("build_cost"), "training_cost": None,
                "llm_settings": meta.get("llm_settings"),
                "provenance": {"seed": v["seeds"], "config": "src/build/gray_scott_wsp.py (constants at top)",
                               "weights": "closed form, regenerate with make_net(f, k); no weight file stored"},
            })


if __name__ == "__main__":
    main()
