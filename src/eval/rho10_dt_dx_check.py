"""Diagnosis (brief: briefs/phase5_rho10_dt_dx_check.md): is the coarse scheme's error at rho = 10 time or grid error?

Rollout nRMSE (t = 0 to 1, src.eval.metrics, mean over samples and the 200 stored levels) on the 100 validation
trajectories of (nu, rho) = (1e-3, 10) and the control (1e-3, 1), always compared on the stored 256-point grid at the
stored levels (finer runs subsampled in space and time):
  - explicit Euler (src.reference.coarse_scheme.fisher_kpp_step) on dx in {1/256, 1/512, 1/1024} x dt = 0.005 / 2^j,
    plus the largest stable dt = 0.005 / m (m integer) on each finer grid; nu dt / dx^2 > 0.5 is marked unstable, not run;
  - at dx = 1/256, dt = 0.005: Euler diffusion + exact logistic flow map (Lie and Strang splitting), and RK4 for the
    full semi-discrete system.
Initial conditions: the 1,024-point validation ICs regenerated with src.reference.generate_fisher_kpp (seed 1), checked
against the stored t = 0 field. Validation split only; the test split is never opened.

Usage: scripts/run_limited.sh uv run python -m src.eval.rho10_dt_dx_check
Writes results/phase5/rho10_dt_dx_check.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from src.eval import metrics
from src.eval.eval_fisher_kpp import load_split
from src.reference.coarse_scheme import fisher_kpp_step, lap1d
from src.reference.generate_fisher_kpp import SPLITS, initial_conditions

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase5" / "rho10_dt_dx_check.json"
NU = 1e-3
RHOS = (10.0, 1.0)
DT0, N_LEVELS, NX0 = 0.005, 200, 256
GRIDS = (256, 512, 1024)
HALVINGS = range(0, 7)  # dt = 0.005 / 1 ... 0.005 / 64


def logistic_flow(u, rho, h):
    """Exact flow map of du/dt = rho u (1 - u) over time h (closed form)."""
    e = math.exp(rho * h)
    return u * e / (1.0 + u * (e - 1.0))


def euler(u, rho, dx, h):
    return fisher_kpp_step(u, NU, rho, dx, h)


def lie(u, rho, dx, h):  # Euler diffusion, then exact reaction
    return logistic_flow(u + h * NU * lap1d(u, dx), rho, h)


def strang(u, rho, dx, h):  # half reaction, Euler diffusion, half reaction
    v = logistic_flow(u, rho, h / 2)
    return logistic_flow(v + h * NU * lap1d(v, dx), rho, h / 2)


def rk4(u, rho, dx, h):
    f = lambda v: NU * lap1d(v, dx) + rho * v * (1.0 - v)
    k1 = f(u)
    k2 = f(u + h / 2 * k1)
    k3 = f(u + h / 2 * k2)
    k4 = f(u + h * k3)
    return u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rollout(step, u0, rho, nx, m):
    """u0 on nx points, m sub-steps per stored level. Returns (n, 200, 256): levels 1..200 on the 256 grid."""
    dx, h, s = 1.0 / nx, DT0 / m, nx // NX0
    u, out = u0.copy(), []
    for _ in range(N_LEVELS):
        for _ in range(m):
            u = step(u, rho, dx, h)
        out.append(u[:, ::s])
    return np.stack(out, 1)


def run(name, step, u0_fine, ref, rho, nx, m):
    dx, dt = 1.0 / nx, DT0 / m
    dn = NU * dt / dx**2
    row = {"rho": rho, "method": name, "nx": nx, "dx": dx, "dt": dt, "substeps": m,
           "diffusion_number": dn, "reaction_number": rho * dt}
    if name != "rk4" and dn > 0.5:
        row.update(stable=False, nrmse_rollout=None, note="nu dt / dx^2 > 0.5: unstable, not run")
        return row
    t0 = time.perf_counter()
    roll = rollout(step, u0_fine[:, ::1024 // nx], rho, nx, m)
    per = metrics.nrmse_per_time(roll, ref[:, 1:])
    mt = per.mean(0)
    row.update(stable=True, nrmse_rollout=float(per.mean()), nrmse_t0_5=float(mt[99]), nrmse_t1=float(mt[-1]),
               finite=bool(np.isfinite(roll).all()), range=[float(roll.min()), float(roll.max())],
               s=round(time.perf_counter() - t0, 1))
    return row


def main():
    seed, n = SPLITS["val"]
    u0 = initial_conditions(seed, n)  # (100, 1024) float64
    rows, ic = [], {}
    for rho in RHOS:
        ref, meta = load_split("val", NU, rho)  # (100, 201, 256), stored float32 -> float64
        assert meta["seed"] == seed and meta["split"] == "val"
        d = np.abs(u0[:, ::4].astype(np.float32).astype(np.float64) - ref[:, 0]).max()
        ic[str(rho)] = {"max_abs_diff_regenerated_vs_stored_t0": float(d), "match_float32": bool(d == 0.0)}
        assert d < 1e-7, d
        for nx in GRIDS:
            ms = [2**j for j in HALVINGS]
            if nx > NX0:
                ms.append(math.ceil(DT0 * NU * nx**2 / 0.5))  # largest stable dt = 0.005 / m
            for m in sorted(set(ms)):
                rows.append(run("euler", euler, u0, ref, rho, nx, m))
                print(json.dumps(rows[-1]), flush=True)
        for name, step in (("lie_exact_reaction", lie), ("strang_exact_reaction", strang), ("rk4", rk4)):
            rows.append(run(name, step, u0, ref, rho, NX0, 1))
            print(json.dumps(rows[-1]), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "brief": "briefs/phase5_rho10_dt_dx_check.md", "split": "val (seed 1, 100 trajectories); test never opened",
        "nu": NU, "metric": "rollout nRMSE (src.eval.metrics.nrmse_per_time), mean over 100 samples and the 200 stored "
                            "levels t = 0.005..1, on the stored 256-point grid (finer runs subsampled)",
        "ic": "1,024-point val ICs regenerated with src.reference.generate_fisher_kpp.initial_conditions(1, 100); "
              "subsampled to each grid", "ic_check": ic, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
