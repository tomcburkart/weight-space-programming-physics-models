"""Approach 3 for Fisher-KPP 1D: a weight-space programmed looped conv net (no training, no fitting).

One forward pass = one explicit Euler step of src.reference.coarse_scheme.fisher_kpp_step:

    u <- u + dt * (nu * (u[i+1] - 2 u[i] + u[i-1]) / dx^2 + rho * u * (1 - u))

Architecture (constructor FisherKPPNet / build_model, standard layers only, trainable as is):

    u_new = u + conv2(relu(conv1(u)))
    conv1 = Conv1d(1, H, kernel 3, circular padding)   H = K + 2 hidden channels
    conv2 = Conv1d(H, 1, kernel 1)

Weights (writer write_weights, closed form from nu, rho, dx, dt, range [lo, hi] and K):

* Linear part. With r = nu dt / dx^2 the update without the u^2 term is
  z = r u[i-1] + (dt rho - 2 r) u[i] + r u[i+1]. Channel 0 computes z, channel 1 computes -z
  (kernels [r, dt rho - 2r, r] and its negative, bias 0); conv2 weights +1 and -1 give
  relu(z) - relu(-z) = z exactly, for any sign of z. With the residual this is the kernel
  [r, 1 - 2r, r] (diffusion plus identity) plus dt rho on the centre tap (linear reaction).
* Nonlinear part. u^2 is replaced by its piecewise-linear interpolant p on K evenly spaced intervals of
  [lo, hi], h = (hi - lo) / K, breakpoints x_k = lo + k h (k = 0..K). Written as a hinge sum
      p(u) = x_0^2 + sum_{k=0}^{K-1} c_k relu(u - x_k),
      c_0 = x_0 + x_1 (slope on the first interval), c_k = 2 h for k >= 1 (slope increments of u^2),
  so p(x_k) = x_k^2 exactly at every breakpoint. Hinge channel 2 + k has kernel [0, 1, 0] and bias -x_k;
  its conv2 weight is -dt rho c_k, and the conv2 bias is -dt rho x_0^2 (0 for lo = 0).
  No least squares, no fitting, no gradient steps.

Error bound and choice of K. On [x_k, x_{k+1}] the interpolation error of u^2 is exactly
p(u) - u^2 = (u - x_k)(x_{k+1} - u) in [0, h^2 / 4] (the general bound h^2 max|f''| / 8 with f'' = 2).
The per-step error of the network is therefore pointwise at most e_max = dt rho h^2 / 4, and the per-step nRMSE
is at most e_max / rms(u_new). We require e_max <= SAFETY * TOL * RMS_FLOOR with TOL = 1e-6, SAFETY = 0.5
and RMS_FLOOR = 0.1, i.e.

    K = ceil((hi - lo) / h_max),   h_max = sqrt(4 SAFETY TOL RMS_FLOOR / (dt rho)).

RMS_FLOOR is an assumption on the states (every target state has rms >= 0.1); the verification checks it on
all its states and fails the criterion otherwise. nu does not enter K (diffusion is exact).

Approximation range. [lo, hi] = [0, 1]. The coarse scheme maps [0, 1]^n into itself here (all stencil
coefficients nonnegative: 1 - 2r - dt rho >= 0.29, and g(u) = u + dt rho u (1 - u) is increasing on [0, 1] with
g(1) = 1). The network keeps this property: on [0, 1], u^2 <= p(u) <= u (p interpolates a convex function
and lies below the chord u), so its reaction term lies in [0, dt rho u (1 - u)] and its update is still
monotone. Outside the range: for u < 0 all hinges are off, p = 0 (true u^2 > 0), error u^2; for u > 1, p continues
with the last slope 2 - h, error (u - 1)^2 + h (u - 1), and the reaction -(1 - h)(u - 1) still pulls u back
towards 1. At float roundoff excursions (1e-16 .. 1e-7) these errors are negligible.

Verification (own inputs only, never data/): ICs from src.reference.generate_fisher_kpp.initial_conditions
with seeds >= 1000, subsampled to 256 points, their 200-step NumPy coarse rollouts, and random uniform states.

Usage:  uv run python -m src.build.fisher_kpp_wsp [--record --build-meta JSON]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from src.eval.metrics import nrmse, nrmse_per_time
from src.reference.coarse_scheme import fisher_kpp_rollout, fisher_kpp_step

PAIRS = [(2.5e-4, 1.0), (2.5e-4, 10.0), (1e-3, 1.0), (1e-3, 10.0)]
NX, DT, N_STEPS = 256, 0.005, 200
DX = 1.0 / NX
LO, HI = 0.0, 1.0
TOL, SAFETY, RMS_FLOOR = 1e-6, 0.5, 0.1
IC_SEED, N_IC = 1000, 64          # own seeds (>= 1000), never the dataset seeds 0, 1, 2
UNIFORM_SEED, N_UNIFORM = 1001, 256


# ---------------------------------------------------------------- architecture (no weights)
class FisherKPPNet(nn.Module):
    """u_new = u + conv2(relu(conv1(u))); input/output shape (batch, 1, nx). Loop it n times for n steps."""

    def __init__(self, hidden: int, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden, kernel_size, padding=kernel_size // 2, padding_mode="circular")
        self.conv2 = nn.Conv1d(hidden, 1, 1)
        self.act = nn.ReLU()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return u + self.conv2(self.act(self.conv1(u)))


def build_model(n_intervals: int) -> FisherKPPNet:
    """Architecture only (PyTorch default random init); hidden width K + 2."""
    return FisherKPPNet(hidden=n_intervals + 2)


# ---------------------------------------------------------------- weight writer (closed form)
def choose_intervals(rho: float, dt: float, lo: float = LO, hi: float = HI, tol: float = TOL,
                     safety: float = SAFETY, rms_floor: float = RMS_FLOOR) -> int:
    h_max = math.sqrt(4.0 * safety * tol * rms_floor / (dt * rho))
    return math.ceil((hi - lo) / h_max)


def breakpoints(n_intervals: int, lo: float = LO, hi: float = HI) -> np.ndarray:
    return lo + (hi - lo) * np.arange(n_intervals + 1) / n_intervals


def hinge_coefficients(x: np.ndarray) -> np.ndarray:
    """Slope increments of the interpolant of u^2 at x_0..x_{K-1}: c_0 = x_0 + x_1, c_k = x_{k+1} - x_{k-1}."""
    slopes = x[1:] + x[:-1]               # (x_{k+1}^2 - x_k^2) / (x_{k+1} - x_k)
    return np.concatenate([slopes[:1], np.diff(slopes)])


@torch.no_grad()
def write_weights(model: FisherKPPNet, nu: float, rho: float, dx: float, dt: float, n_intervals: int,
                  lo: float = LO, hi: float = HI) -> FisherKPPNet:
    r = nu * dt / dx**2
    a = dt * rho
    x = breakpoints(n_intervals, lo, hi)
    c = hinge_coefficients(x)
    k = n_intervals
    w1 = np.zeros((k + 2, 1, 3))
    b1 = np.zeros(k + 2)
    w1[0, 0] = [r, a - 2.0 * r, r]
    w1[1, 0] = [-r, -(a - 2.0 * r), -r]
    w1[2:, 0, 1] = 1.0
    b1[2:] = -x[:-1]
    w2 = np.zeros((1, k + 2, 1))
    w2[0, 0, 0], w2[0, 1, 0] = 1.0, -1.0
    w2[0, 2:, 0] = -a * c
    b2 = np.array([-a * x[0] ** 2])
    dtype = model.conv1.weight.dtype
    for p, v in [(model.conv1.weight, w1), (model.conv1.bias, b1), (model.conv2.weight, w2), (model.conv2.bias, b2)]:
        p.copy_(torch.as_tensor(v, dtype=dtype))
    return model


def make_net(nu: float, rho: float, dx: float = DX, dt: float = DT, n_intervals: int | None = None,
             dtype=torch.float64) -> FisherKPPNet:
    k = choose_intervals(rho, dt) if n_intervals is None else n_intervals
    return write_weights(build_model(k).to(dtype), nu, rho, dx, dt, k)


# ---------------------------------------------------------------- counting
def count_params(model: nn.Module) -> tuple[int, int]:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() for t in tensors), sum(int((t != 0).sum()) for t in tensors)


def flops_per_point(model: FisherKPPNet) -> dict:
    """Analytic count per grid point per step. MAC = 2 FLOPs, bias add, ReLU and residual add = 1 FLOP each."""
    h = model.conv1.out_channels
    ks = model.conv1.kernel_size[0]
    dense = 2 * ks * h + h + h + 2 * h + 1 + 1
    nz = lambda t: int((t != 0).sum())
    sparse = (2 * nz(model.conv1.weight) + nz(model.conv1.bias) + h + 2 * nz(model.conv2.weight)
              + nz(model.conv2.bias) + 1)
    return {"dense": dense, "nonzero_only": sparse}


# ---------------------------------------------------------------- verification
def verification_states(nu: float, rho: float):
    from src.reference.generate_fisher_kpp import initial_conditions  # own seeds only
    u0 = np.asarray(initial_conditions(IC_SEED, N_IC), dtype=np.float64)[:, ::4]
    assert u0.shape == (N_IC, NX)
    ref = fisher_kpp_rollout(u0, nu, rho, DX, DT, N_STEPS)            # (N_IC, 201, NX)
    uni = np.random.default_rng(UNIFORM_SEED).uniform(0.0, 1.0, (N_UNIFORM, NX))
    states = np.concatenate([ref.reshape(-1, NX), uni], axis=0)
    return u0, ref, states


@torch.no_grad()
def net_rollout(net: FisherKPPNet, u0: np.ndarray, n_steps: int, dtype) -> np.ndarray:
    u = torch.as_tensor(u0, dtype=dtype)[:, None, :]
    out = [u]
    for _ in range(n_steps):
        u = net(u)
        out.append(u)
    return torch.stack(out, dim=1)[:, :, 0, :].double().numpy()


@torch.no_grad()
def verify(nu: float, rho: float, n_intervals: int | None = None) -> dict:
    k = choose_intervals(rho, DT) if n_intervals is None else n_intervals
    u0, ref, states = verification_states(nu, rho)
    target = fisher_kpp_step(states, nu, rho, DX, DT)
    rms_min = float(np.sqrt(np.mean(target**2, axis=-1)).min())
    out = {"nu": nu, "rho": rho, "n_intervals": k, "n_breakpoints": k + 1, "hidden": k + 2,
           "h": (HI - LO) / k, "bound_step_abs": DT * rho * ((HI - LO) / k) ** 2 / 4,
           "rms_target_min": rms_min, "rms_floor_ok": rms_min >= RMS_FLOOR,
           "n_states": int(states.shape[0])}
    out["bound_step_nrmse"] = out["bound_step_abs"] / rms_min
    for name, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
        net = make_net(nu, rho, n_intervals=k, dtype=dtype)
        pred = net(torch.as_tensor(states, dtype=dtype)[:, None, :])[:, 0, :].double().numpy()
        per = nrmse_per_time(pred[:, None, :], target[:, None, :])[:, 0]
        roll = net_rollout(net, u0, N_STEPS, dtype)
        per_t = nrmse_per_time(roll[:, 1:], ref[:, 1:])
        out[name] = {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
                     "abs_step_err_max": float(np.abs(pred - target).max()),
                     "nrmse_rollout": nrmse(roll[:, 1:], ref[:, 1:]),
                     "nrmse_rollout_final_step": float(per_t[:, -1].mean()),
                     "nrmse_rollout_max": float(per_t.max()),
                     "rollout_min": float(roll.min()), "rollout_max": float(roll.max()),
                     "finite": bool(np.isfinite(roll).all())}
    f64 = out["float64"]
    out["criterion_met"] = bool(out["rms_floor_ok"] and f64["nrmse_step_max"] < TOL and f64["finite"]
                                and f64["rollout_min"] >= LO - 1e-12 and f64["rollout_max"] <= HI + 1e-12)
    return out


def inspect(nu: float, rho: float, n_intervals: int | None = None) -> dict:
    net = make_net(nu, rho, n_intervals=n_intervals)
    k = net.conv1.out_channels - 2
    r = nu * DT / DX**2
    w1 = net.conv1.weight.detach().numpy()[:, 0, :]
    b1 = net.conv1.bias.detach().numpy()
    w2 = net.conv2.weight.detach().numpy()[0, :, 0]
    x = breakpoints(k)
    kernel = w1[0]
    stencil = np.array([r, 1.0 - 2.0 * r, r])
    return {
        "r": r,
        "conv1_ch0_kernel": kernel.tolist(),
        "ch0_plus_identity": (kernel + np.array([0.0, 1.0, 0.0])).tolist(),
        "ch0_plus_identity_minus_[0,dt*rho,0]": (kernel + np.array([0.0, 1.0 - DT * rho, 0.0])).tolist(),
        "[r,1-2r,r]": stencil.tolist(),
        "stencil_matches": bool(np.allclose(kernel + np.array([0.0, 1.0 - DT * rho, 0.0]), stencil, rtol=0, atol=1e-15)),
        "ch1_is_minus_ch0": bool(np.array_equal(w1[1], -w1[0])),
        "hinge_kernels_all_[0,1,0]": bool(np.all(w1[2:] == np.array([0.0, 1.0, 0.0]))),
        "hinge_biases_equal_minus_breakpoints": bool(np.allclose(b1[2:], -x[:-1], rtol=0, atol=1e-15)),
        "breakpoints_x0_x1_xKm1_xK": [float(x[0]), float(x[1]), float(x[-2]), float(x[-1])],
        "conv2_linear_ch0_ch1": w2[:2].tolist(),
        "conv2_hinge_first3": w2[2:5].tolist(),
        "conv2_hinge_distinct_values": sorted(set(np.round(w2[2:], 15).tolist())),
        "expected_-dt*rho*[h,2h]": [-DT * rho / k, -DT * rho * 2.0 / k],
        "conv2_bias": float(net.conv2.bias.item()),
    }


def timing(nu: float, rho: float, device: str, dtype, batch: int, reps: int = 5) -> float:
    """Seconds per time unit (200 steps) for a batch of trajectories, best of reps after one warm-up."""
    net = make_net(nu, rho, dtype=torch.float64).to(device=device, dtype=dtype)
    u0 = torch.rand(batch, 1, NX, dtype=dtype, device=device)
    sync = (torch.mps.synchronize if device == "mps" else (lambda: None))
    best = float("inf")
    with torch.no_grad():
        for rep in range(reps + 1):
            u = u0
            sync()
            t0 = time.perf_counter()
            for _ in range(N_STEPS):
                u = net(u)
            sync()
            el = time.perf_counter() - t0
            if rep > 0:
                best = min(best, el)
    return best / (N_STEPS * DT)


def memory_mb(net: FisherKPPNet, batch: int, bytes_per: int) -> float:
    """Analytic peak inference memory: parameters + input + padded input + hidden pre/post ReLU + output."""
    total, _ = count_params(net)
    h = net.conv1.out_channels
    acts = batch * (NX + (NX + 2) + 2 * h * NX + NX)
    return (total + acts) * bytes_per / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="append one record per (nu, rho) to results/runs.jsonl")
    ap.add_argument("--build-meta", default="{}", help="JSON with build_cost / llm_settings to store")
    args = ap.parse_args()
    meta = json.loads(args.build_meta)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for nu, rho in PAIRS:
        v = verify(nu, rho)
        ins = inspect(nu, rho)
        net = make_net(nu, rho)
        total, nonzero = count_params(net)
        fl = flops_per_point(net)
        steps_per_unit = round(1.0 / DT)
        wall = {f"{dev}_float32_batch{b}": timing(nu, rho, dev, torch.float32, b) for dev in devices for b in (1, 64)}
        wall["cpu_float64_batch1"] = timing(nu, rho, "cpu", torch.float64, 1)
        summary = {**v, "inspection": ins, "params_total": total, "params_nonzero": nonzero,
                   "flops_per_point_step": fl, "flops_per_time_unit": fl["dense"] * NX * steps_per_unit,
                   "peak_memory_mb_batch1_float32": memory_mb(net, 1, 4), "wallclock_s_per_time_unit": wall}
        print(json.dumps(summary))
        if args.record:
            from src.eval.records import append, hardware
            append({
                "approach": 3, "test_case": "fisher_kpp_1d", "params": {"nu": nu, "rho": rho},
                "grid": NX, "dt": DT, "coarsening": 1,
                "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
                "note": "nrmse_step / nrmse_rollout / stable_horizon vs the fine reference: left to the evaluation session",
                "nrmse_step_vs_coarse": v["float64"]["nrmse_step_mean"],
                "nrmse_step_vs_coarse_max": v["float64"]["nrmse_step_max"],
                "nrmse_rollout_vs_coarse": v["float64"]["nrmse_rollout"],
                "nrmse_step_vs_coarse_float32": v["float32"]["nrmse_step_mean"],
                "nrmse_step_vs_coarse_max_float32": v["float32"]["nrmse_step_max"],
                "nrmse_rollout_vs_coarse_float32": v["float32"]["nrmse_rollout"],
                "stable_horizon_vs_coarse": N_STEPS if v["criterion_met"] else None,
                "float_precision": "float64 (headline fields); float32 in *_float32 fields",
                "approximation": {"function": "u^2", "range": [LO, HI], "n_intervals": v["n_intervals"],
                                  "n_breakpoints": v["n_breakpoints"], "n_relu_hinges": v["n_intervals"],
                                  "spacing": v["h"],
                                  "rule": "K = ceil(1 / h_max), h_max = sqrt(4 * 0.5 * 1e-6 * 0.1 / (dt rho)); "
                                          "pointwise step error <= dt rho h^2 / 4",
                                  "bound_step_abs": v["bound_step_abs"], "rms_target_min": v["rms_target_min"]},
                "architecture": f"u + Conv1d({v['hidden']},1,1)(ReLU(Conv1d(1,{v['hidden']},3,circular)(u)))",
                "verification": {"states": f"initial_conditions(seed={IC_SEED}, n={N_IC})[:, ::4] + their 200-step "
                                           f"coarse rollouts + {N_UNIFORM} uniform states (seed {UNIFORM_SEED})",
                                 "n_states": v["n_states"], "criterion_met": v["criterion_met"],
                                 "rollout_range_float64": [v["float64"]["rollout_min"], v["float64"]["rollout_max"]],
                                 "rollout_range_float32": [v["float32"]["rollout_min"], v["float32"]["rollout_max"]]},
                "params_total": total, "params_nonzero": nonzero,
                "flops_per_time_unit": fl["dense"] * NX * steps_per_unit,
                "flops_per_time_unit_nonzero_only": fl["nonzero_only"] * NX * steps_per_unit,
                "flops_method": "analytic per grid point per step (MAC = 2, bias/ReLU/residual add = 1) x 256 points "
                                "x 200 steps; dense = as executed by PyTorch, nonzero_only = structural",
                "peak_memory_mb": memory_mb(net, 1, 4),
                "peak_memory_method": "analytic, inference, batch 1, float32: parameters + input + padded input + "
                                      "hidden pre/post ReLU + output",
                "wallclock_s_per_time_unit": wall,
                "wallclock_hardware": hardware() + f", torch {torch.__version__}; best of 5 after warm-up",
                "build_cost": meta.get("build_cost"), "training_cost": None,
                "llm_settings": meta.get("llm_settings"),
                "provenance": {"seed": {"ic": IC_SEED, "uniform": UNIFORM_SEED},
                               "config": "src/build/fisher_kpp_wsp.py (constants at top)",
                               "weights": "closed form, regenerate with make_net(nu, rho); no weight file stored"},
            })


if __name__ == "__main__":
    main()
