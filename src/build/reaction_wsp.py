"""Phase 5 D2: partly programmed reaction-diffusion networks (approach 3 builds for S0, S1, S2), no fitting.

One architecture for all setups (standard layers only, trainable as is):

    u_new = u + diffusion(u) + dt * sum_b bank_b(u)
    diffusion = Conv1d(1, 1, 3, circular, no bias), kernel [r, -2r, r], r = nu dt / dx^2   (exact)
    bank_b    = Conv1d(K, 1, 1)(ReLU(Conv1d(1, K, 1)(u)))   hinge layer + linear readout; banks "known", "learned"
    dt        = non-trainable buffer (counted as a parameter)

Hinge layer: weight 1, bias -x_k, K evenly spaced breakpoints x_0 .. x_{K-1} of the range [lo, hi] = [-m h, 1 + m h]
(K = K0 + 2m intervals, h = 1 / K0, m = ceil(0.05 K0): u = 0 and u = 1 are breakpoints, so R(0) and R(1) are
reproduced exactly; margin 0.05 of the state range [0, 1] on each side). Readout of a function f (closed form,
interpolates f exactly at every breakpoint, no fitting): bias f(x_0), weights c_0 = s_0, c_k = s_k - s_{k-1} with
s_k = (f(x_{k+1}) - f(x_k)) / h. Beyond hi the bank continues with the last slope, below lo it is constant f(lo).

Choice of K. Interpolation error |p - f| <= h^2 M2 / 8, M2 = max |f''|; per-step pointwise error of setup 1 is at most
dt h^2 (M2_known + M2_unknown) / 8. Require it <= TOL * RMS_FLOOR (TOL = 1e-6, RMS_FLOOR = 0.1 assumed and checked);
no extra safety factor, because the phase 5 A sweep measured 0.5 to 0.6 of this bound (error exactly ~ K^-2).
M2 per part is taken from closed-form second derivatives (S0: 0 and 2 rho; S1: 2 rho and 2 beta / alpha^2;
S2: (pi/2)^2 rho and pi rho, the maxima of |f''| on [0, 1]).

Setups (make_net(system, setup)):
  1  known bank = R_known, learned bank = R_unknown, both programmed (reference build, approach 3)
  2  known bank = R_known programmed; learned bank breakpoints programmed, readout zero (untrained = known-only model)
  3  learned bank only, breakpoints programmed, readout zero (untrained = pure diffusion)
  4  same shapes as setup 3 (diffusion + one bank), PyTorch default init everywhere
Trainable by default: setup 1 none; setups 2 and 3 the learned bank's readout (weights and bias); setup 4 all.
trainable= "readout" | "learned" (whole learned bank incl. breakpoints) | "all" | "none" overrides.

Verification (own inputs only, never data/): ICs initial_conditions(seed 31000, 64)[:, ::4], their 200-step coarse
rollouts (reaction_rollout with R_full) and 256 uniform states (seed 31001); scored in chunks (bounded memory).

Usage:  scripts/run_limited.sh uv run python -m src.build.reaction_wsp [--record --build-meta JSON]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.build.fisher_kpp_wsp import count_params
from src.eval.metrics import nrmse, nrmse_per_time
from src.reference.coarse_scheme import reaction_rollout, reaction_step
from src.reference.reactions import DT, DX, N_STEPS, NU, SYSTEMS, U_RANGE

NX = round(1 / DX)
TOL, RMS_FLOOR, MARGIN = 1e-6, 0.1, 0.05
IC_SEED, N_IC, UNIFORM_SEED, N_UNIFORM, CHUNK = 31000, 64, 31001, 256, 256
ROOT = Path(__file__).resolve().parents[2]
OUT_DETAIL = ROOT / "results" / "phase5" / "D2_build.jsonl"


# ---------------------------------------------------------------- architecture
class HingeBank(nn.Module):
    def __init__(self, n_hinges: int):
        super().__init__()
        self.hinge = nn.Conv1d(1, n_hinges, 1)
        self.readout = nn.Conv1d(n_hinges, 1, 1)

    def forward(self, u):
        return self.readout(torch.relu(self.hinge(u)))


class ReactionNet(nn.Module):
    """u_new = u + diffusion(u) + dt * sum of banks; input/output (batch, 1, nx). Loop it n times for n steps."""

    def __init__(self, n_hinges: int, banks=("known", "learned"), dt: float = DT):
        super().__init__()
        self.diffusion = nn.Conv1d(1, 1, 3, padding=1, padding_mode="circular", bias=False)
        self.banks = nn.ModuleDict({b: HingeBank(n_hinges) for b in banks})
        self.register_buffer("dt", torch.tensor(dt))

    def reaction(self, u):
        return sum(bank(u) for bank in self.banks.values())

    def forward(self, u):
        return u + self.diffusion(u) + self.dt * self.reaction(u)


# ---------------------------------------------------------------- closed-form writer
def curvature(system) -> tuple[float, float]:
    """max |f''| on [0, 1] of (R_known, R_unknown), closed form."""
    p = system.params
    if system.name == "S0":
        return 0.0, 2 * p["rho"]
    if system.name == "S1":
        return 2 * p["rho"], 2 * p["beta"] / p["alpha"] ** 2   # (u^2/(a^2+u^2))'' = 2a^2(a^2-3u^2)/(a^2+u^2)^3, max at 0
    if system.name == "S2":
        return (math.pi / 2) ** 2 * p["rho"], math.pi * p["rho"]  # sin'' ; (u sin)'' = pi cos - (pi/2)^2 u sin
    raise KeyError(system.name)


def grid(system) -> dict:
    m2 = sum(curvature(system))
    h_max = math.sqrt(8 * TOL * RMS_FLOOR / (DT * m2))
    k0 = math.ceil((U_RANGE[1] - U_RANGE[0]) / h_max)
    m = math.ceil(MARGIN * k0)
    h = (U_RANGE[1] - U_RANGE[0]) / k0
    x = U_RANGE[0] + h * np.arange(-m, k0 + m + 1)                       # K + 1 breakpoints, x_m = 0, x_{K-m} = 1
    return {"k0": k0, "margin_intervals": m, "n_intervals": k0 + 2 * m, "h": h, "x": x,
            "range": [float(x[0]), float(x[-1])], "m2_sum": m2,
            "bound_step_abs": DT * h**2 * m2 / 8}


@torch.no_grad()
def write_bank(bank: HingeBank, x: np.ndarray, f=None):
    """Hinges at x[:-1]; readout interpolates f at every x (f None: zero readout)."""
    dtype = bank.hinge.weight.dtype
    bank.hinge.weight.fill_(1.0)
    bank.hinge.bias.copy_(torch.as_tensor(-x[:-1], dtype=dtype))
    if f is None:
        bank.readout.weight.zero_()
        bank.readout.bias.zero_()
        return
    fx = f(x)
    s = np.diff(fx) / np.diff(x)
    bank.readout.weight.copy_(torch.as_tensor(np.concatenate([s[:1], np.diff(s)])[None, :, None], dtype=dtype))
    bank.readout.bias.fill_(float(fx[0]))


def make_net(system: str, setup: int, trainable: str | None = None, dtype=torch.float64,
             seed: int | None = None) -> ReactionNet:
    sysm = SYSTEMS[system]
    g = grid(sysm)
    k = g["n_intervals"]
    if seed is not None:
        torch.manual_seed(seed)
    banks = ("known", "learned") if setup in (1, 2) else ("learned",)
    net = ReactionNet(k, banks).to(dtype)
    if setup != 4:
        r = NU * DT / DX**2
        with torch.no_grad():
            net.diffusion.weight.copy_(torch.tensor([[[r, -2 * r, r]]], dtype=dtype))
        if setup in (1, 2):
            write_bank(net.banks["known"], g["x"], sysm.R_known)
        write_bank(net.banks["learned"], g["x"], sysm.R_unknown if setup == 1 else None)
    trainable = trainable or {1: "none", 2: "readout", 3: "readout", 4: "all"}[setup]
    for name, p in net.named_parameters():
        p.requires_grad_(trainable == "all" or (trainable == "learned" and name.startswith("banks.learned"))
                         or (trainable == "readout" and name.startswith("banks.learned.readout")))
    return net


@torch.no_grad()
def read_reaction(net: ReactionNet, which: str = "learned", u=None) -> tuple[np.ndarray, np.ndarray]:
    """R(u) of one bank ("known", "learned") or of all banks ("total"), from the weights alone, on a fine u-grid."""
    p = next(net.parameters())
    u = np.linspace(-0.1, 1.1, 2401) if u is None else np.asarray(u)
    ut = torch.as_tensor(u, dtype=p.dtype, device=p.device)[None, None, :]
    out = net.reaction(ut) if which == "total" else net.banks[which](ut)
    return u, out[0, 0].double().cpu().numpy()


# ---------------------------------------------------------------- counting
def flops_per_point(net: ReactionNet) -> int:
    """Per grid point per step: MAC = 2, bias/ReLU/add/mul = 1 (dense, as executed)."""
    k = net.banks["learned"].hinge.out_channels
    nb = len(net.banks)
    return 6 + nb * (2 * k + k + k + 2 * k + 1) + (nb - 1) + 1 + 2


def setup_counts(system: str) -> dict:
    out = {}
    for s in (1, 2, 3, 4):
        net = make_net(system, s, seed=0)
        total, nonzero = count_params(net)
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
        f = flops_per_point(net)
        out[s] = {"params_total": total, "params_nonzero": nonzero, "params_trainable_default": n_train,
                  "flops_per_point_step": f, "flops_per_time_unit": f * NX * round(1 / DT)}
    return out


# ---------------------------------------------------------------- verification
def verification_states(system):
    from src.reference.generate_fisher_kpp import initial_conditions  # own seeds only
    u0 = np.asarray(initial_conditions(IC_SEED, N_IC), dtype=np.float64)[:, ::4]
    ref = reaction_rollout(u0, NU, system.R_full, DX, DT, N_STEPS)
    uni = np.random.default_rng(UNIFORM_SEED).uniform(0.0, 1.0, (N_UNIFORM, NX))
    return u0, ref, np.concatenate([ref.reshape(-1, NX), uni], axis=0)


@torch.no_grad()
def step_errors(net, states, target, dtype) -> dict:
    xs = torch.as_tensor(states, dtype=dtype)[:, None, :]
    pred = torch.cat([net(c) for c in xs.split(CHUNK)])[:, 0].double().numpy()
    per = nrmse_per_time(pred[:, None, :], target[:, None, :])[:, 0]
    return {"nrmse_step_mean": float(per.mean()), "nrmse_step_max": float(per.max()),
            "abs_step_err_max": float(np.abs(pred - target).max())}


@torch.no_grad()
def rollout(net, u0, dtype):
    u = torch.as_tensor(u0, dtype=dtype)[:, None, :]
    out = [u]
    for _ in range(N_STEPS):
        u = net(u)
        out.append(u)
    return torch.stack(out, 1)[:, :, 0].double().numpy()


def verify(system_name: str) -> dict:
    sysm = SYSTEMS[system_name]
    g = grid(sysm)
    u0, ref, states = verification_states(sysm)
    target = reaction_step(states, NU, sysm.R_full, DX, DT)
    rms_min = float(np.sqrt(np.mean(target**2, -1)).min())
    out = {"system": system_name, **{k: v for k, v in g.items() if k != "x"},
           "n_breakpoints": g["n_intervals"] + 1, "hidden_per_bank": g["n_intervals"],
           "rms_target_min": rms_min, "rms_floor_ok": rms_min >= RMS_FLOOR,
           "bound_step_nrmse": g["bound_step_abs"] / rms_min, "n_states": int(states.shape[0])}
    for name, dtype in [("float64", torch.float64), ("float32", torch.float32)]:
        net = make_net(system_name, 1, dtype=dtype)
        roll = rollout(net, u0, dtype)
        out[name] = {**step_errors(net, states, target, dtype),
                     "nrmse_rollout": nrmse(roll[:, 1:], ref[:, 1:]),
                     "nrmse_rollout_final_step": float(nrmse_per_time(roll[:, 1:], ref[:, 1:])[:, -1].mean()),
                     "rollout_min": float(roll.min()), "rollout_max": float(roll.max()),
                     "finite": bool(np.isfinite(roll).all())}
    f64 = out["float64"]
    out["criterion_met"] = bool(out["rms_floor_ok"] and f64["nrmse_step_max"] < TOL and f64["finite"]
                                and f64["rollout_min"] >= -1e-12 and f64["rollout_max"] <= 1 + 1e-12)
    # untrained setups 2 and 3 equal the known-only and diffusion-only coarse schemes
    uni = states[-N_UNIFORM:]
    out["setup2_untrained_vs_known_only_step"] = step_errors(
        make_net(system_name, 2), uni, reaction_step(uni, NU, sysm.R_known, DX, DT), torch.float64)
    out["setup3_untrained_vs_diffusion_only_step"] = step_errors(
        make_net(system_name, 3), uni, reaction_step(uni, NU, lambda u: 0.0 * u, DX, DT), torch.float64)
    # read-out from the weights against the true terms on [0, 1]
    net1 = make_net(system_name, 1)
    uu = np.linspace(0.0, 1.0, 10001)
    out["read_reaction_max_abs_err_on_[0,1]"] = {
        w: float(np.abs(read_reaction(net1, w, uu)[1] - f(uu)).max())
        for w, f in [("known", sysm.R_known), ("learned", sysm.R_unknown), ("total", sysm.R_full)]}
    out["read_reaction_bound"] = g["h"] ** 2 * g["m2_sum"] / 8
    return out


def inspect(system_name: str) -> dict:
    net = make_net(system_name, 1)
    g = grid(SYSTEMS[system_name])
    r = NU * DT / DX**2
    res = {"r": r, "diffusion_kernel": net.diffusion.weight.flatten().tolist(),
           "stencil_matches": bool(np.allclose(net.diffusion.weight.flatten().numpy(), [r, -2 * r, r], rtol=0, atol=1e-15))}
    for b, bank in net.banks.items():
        w2 = bank.readout.weight.flatten().numpy()
        res[b] = {"hinge_weights_all_1": bool(torch.all(bank.hinge.weight == 1)),
                  "biases_eq_minus_breakpoints": bool(np.allclose(bank.hinge.bias.numpy(), -g["x"][:-1], atol=1e-15)),
                  "readout_first4": w2[:4].tolist(), "readout_at_u0_u1": [float(w2[g["margin_intervals"]]),
                                                                         float(w2[g["n_intervals"] - g["margin_intervals"] - 1])],
                  "readout_bias": float(bank.readout.bias), "readout_nonzero": int((w2 != 0).sum())}
    return res


@torch.no_grad()
def timing(net, batch=64, reps=3) -> float:
    net = net.float()
    u0 = torch.rand(batch, 1, NX)
    best = float("inf")
    for rep in range(reps + 1):
        t = time.perf_counter()
        u = u0
        for _ in range(N_STEPS):
            u = net(u)
        if rep:
            best = min(best, time.perf_counter() - t)
    return best / (N_STEPS * DT)


def memory_mb(net: ReactionNet, batch: int = 1, bytes_per: int = 4) -> float:
    total, _ = count_params(net)
    k = net.banks["learned"].hinge.out_channels
    acts = batch * NX * (1 + 1 + 1 + len(net.banks) * (2 * k + 1) + 1)
    return (total + acts) * bytes_per / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--build-meta", default="{}")
    ap.add_argument("--records-only", action="store_true", help="write records from the saved detail file")
    args = ap.parse_args()
    meta = json.loads(args.build_meta)
    torch.set_num_threads(2)
    rows = [json.loads(s) for s in OUT_DETAIL.read_text().splitlines() if s] if args.records_only else []
    for name in ([] if args.records_only else SYSTEMS):
        v = verify(name)
        v["inspection"] = inspect(name)
        v["setups"] = setup_counts(name)
        net = make_net(name, 1)
        v["peak_memory_mb"] = memory_mb(net)
        v["wallclock_s_per_time_unit_cpu_float32_batch64"] = timing(make_net(name, 1))
        rows.append(v)
        print(json.dumps(v), flush=True)
    if not args.records_only:
        OUT_DETAIL.parent.mkdir(parents=True, exist_ok=True)
        OUT_DETAIL.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if not args.record:
        return
    from src.eval.records import append, hardware
    for v in rows:
        sysm, s1, f64, f32 = SYSTEMS[v["system"]], v["setups"]["1"] if "1" in v["setups"] else v["setups"][1], v["float64"], v["float32"]
        append({
            "approach": 3, "variant": "pp-setup1", "phase": 5, "test_case": f"partial_physics_{v['system']}",
            "params": {**sysm.params, "system": sysm.label, "R_known": sysm.known_formula,
                       "R_unknown": sysm.unknown_formula},
            "grid": NX, "dt": DT, "coarsening": 1,
            "nrmse_step": None, "nrmse_rollout": None, "stable_horizon": None,
            "note": "test fields (vs fine reference) left to the phase 5 evaluation session",
            "nrmse_step_vs_coarse": f64["nrmse_step_mean"], "nrmse_step_vs_coarse_max": f64["nrmse_step_max"],
            "nrmse_rollout_vs_coarse": f64["nrmse_rollout"],
            "nrmse_step_vs_coarse_float32": f32["nrmse_step_mean"],
            "nrmse_step_vs_coarse_max_float32": f32["nrmse_step_max"],
            "nrmse_rollout_vs_coarse_float32": f32["nrmse_rollout"],
            "stable_horizon_vs_coarse": N_STEPS if v["criterion_met"] else None,
            "criterion_met": v["criterion_met"],
            "float_precision": "float64 (headline fields); float32 in *_float32 fields",
            "approximation": {"functions": {"known": sysm.known_formula, "learned": sysm.unknown_formula},
                              "range": v["range"], "n_intervals": v["n_intervals"],
                              "n_breakpoints": v["n_breakpoints"], "spacing": v["h"],
                              "rule": "K0 = ceil(1 / h_max), h_max = sqrt(8 * 1e-6 * 0.1 / (dt (M2_known + M2_unknown))); "
                                      "K = K0 + 2 ceil(0.05 K0) (margin, 0 and 1 are breakpoints)",
                              "bound_step_abs": v["bound_step_abs"], "rms_target_min": v["rms_target_min"]},
            "architecture": f"u + Conv1d(1,1,3,circular,no bias)(u) + dt * sum of 2 banks "
                            f"Conv1d({v['n_intervals']},1,1)(ReLU(Conv1d(1,{v['n_intervals']},1)(u)))",
            "setups_counts": v["setups"],
            "params_total": s1["params_total"], "params_nonzero": s1["params_nonzero"],
            "flops_per_time_unit": s1["flops_per_time_unit"],
            "flops_method": "analytic per grid point per step (MAC = 2, bias/ReLU/add/mul = 1) x 256 x 200, dense",
            "peak_memory_mb": v["peak_memory_mb"],
            "peak_memory_method": "analytic, inference, batch 1, float32: parameters + input/padded/diffusion/"
                                  "hidden pre and post ReLU/output",
            "wallclock_s_per_time_unit": {"cpu_float32_batch64": v["wallclock_s_per_time_unit_cpu_float32_batch64"]},
            "wallclock_hardware": hardware() + f", torch {torch.__version__}, 2 threads; best of 3 after warm-up",
            "build_cost": meta.get("build_cost"), "training_cost": None, "llm_settings": meta.get("llm_settings"),
            "provenance": {"seed": {"ic": IC_SEED, "uniform": UNIFORM_SEED}, "config": "src/build/reaction_wsp.py",
                           "weights": f"closed form, make_net('{v['system']}', setup); no weight file stored"},
        })


if __name__ == "__main__":
    main()
