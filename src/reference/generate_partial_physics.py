"""Phase 5 D1: reference data for the partly-known-physics systems S1, S2 (S0 reuses Fisher-KPP data).

Usage (CPU-heavy steps through scripts/run_limited.sh):
  uv run python -m src.reference.generate_partial_physics check     # S0 vs Exponax FisherKPP, coarse check, convergence
  uv run python -m src.reference.generate_partial_physics generate  # data/partial_physics/{train,val,test}/{S1,S2}.npz
  uv run python -m src.reference.generate_partial_physics report    # coarse-scheme floor on val, range checks, figures
Writes results/phase5/D1_data.jsonl (detail). The test split is written, never read.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from src.reference.exponax_reaction import solve  # enables x64

import exponax as ex  # noqa: E402
import numpy as np  # noqa: E402

from src.reference import coarse_scheme as cs  # noqa: E402
from src.reference.exponax_fisher_kpp import solve as solve_fkpp  # noqa: E402
from src.reference.generate_fisher_kpp import IC, THETA, initial_conditions  # noqa: E402
from src.reference.reactions import DT, DX, N_STEPS, NU, SYSTEMS, T_END  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DETAIL = ROOT / "results" / "phase5" / "D1_data.jsonl"
FIG = ROOT / "docs" / "findings" / "figures"
SPLITS = {"train": (0, 100), "val": (1, 100), "test": (2, 100)}  # split: (seed, n)
N_FINE, STRIDE, SUBSTEPS = 1024, 4, 10  # as Fisher-KPP: 1,024 points, internal dt 5e-4, stored every 4th point


def ics(seed: int, n: int, num_points: int = N_FINE) -> np.ndarray:
    """Seeded-patches ICs (as generate_fisher_kpp.initial_conditions) at any resolution."""
    if num_points == N_FINE:
        return initial_conditions(seed, n)
    gen = ex.ic.ClampingICGenerator(ex.ic.RandomTruncatedFourierSeries(1, cutoff=5), limits=(0.0, 1.0))
    s = np.asarray(ex.build_ic_set(gen, num_points=num_points, num_samples=n, key=jax.random.PRNGKey(seed)))[:, 0]
    return np.maximum(s - THETA, 0.0) / (1.0 - THETA)


def fine(name: str, u0: np.ndarray, substeps: int = SUBSTEPS) -> np.ndarray:
    s = SYSTEMS[name]
    return solve(u0, NU, lambda u: s.R_full(u, jnp), s.linear_coeff, T_END, N_STEPS, substeps)


def nrmse_t(p, t):  # (n, nt, nx) -> (n, nt)
    return np.sqrt(np.mean((p - t) ** 2, -1)) / np.sqrt(np.mean(t ** 2, -1))


def log(rec: dict) -> None:
    DETAIL.parent.mkdir(parents=True, exist_ok=True)
    with DETAIL.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


def check():
    seed, n = SPLITS["val"]
    u0 = ics(seed, n)
    t0 = time.perf_counter()
    a = fine("S0", u0)
    b = solve_fkpp(u0, NU, 1.0, T_END, N_STEPS, SUBSTEPS)
    log({"check": "generic ETDRK4 (S0 reaction) vs Exponax FisherKPP, 1024 pts, val ICs, all 201 levels",
         "max_abs_diff": float(np.abs(a - b).max()), "pass_1e-10": bool(np.abs(a - b).max() < 1e-10),
         "s": round(time.perf_counter() - t0, 1)})
    c0 = u0[:, ::STRIDE]
    g = cs.reaction_rollout(c0, NU, SYSTEMS["S0"].R_full, DX, DT, N_STEPS)
    f = cs.fisher_kpp_rollout(c0, NU, 1.0, DX, DT, N_STEPS)
    log({"check": "coarse reaction_rollout (S0) vs fisher_kpp_rollout, 256 pts, val ICs",
         "max_abs_diff": float(np.abs(g - f).max())})
    u2 = ics(seed, n, 2 * N_FINE)
    ic_diff = float(np.abs(u2[:, ::2 * STRIDE] - c0).max())
    for name in ("S1", "S2"):
        t0 = time.perf_counter()
        lo = fine(name, u2[:, ::2])[:, :, ::STRIDE]  # same IC on both grids (the 2048-point clamp differs by ic_diff)
        hi = solve(u2, NU, lambda u, s=SYSTEMS[name]: s.R_full(u, jnp), SYSTEMS[name].linear_coeff, T_END, N_STEPS,
                   2 * SUBSTEPS)[:, :, ::2 * STRIDE]
        log({"check": f"convergence {name}: 1024 pts dt 5e-4 vs 2048 pts dt 2.5e-4, on the 256 grid, val ICs",
             "ic_note": f"2048-point IC subsampled for the 1024 run; the native 1024 IC differs by {ic_diff:.1e}", "max_abs_diff": float(np.abs(lo - hi).max()),
             "nrmse_rollout": float(nrmse_t(lo[:, 1:], hi[:, 1:]).mean()), "s": round(time.perf_counter() - t0, 1)})


def generate():
    x = np.arange(N_FINE)[::STRIDE] / N_FINE
    t = np.linspace(0.0, T_END, N_STEPS + 1)
    for name in ("S1", "S2"):
        s = SYSTEMS[name]
        for split, (seed, n) in SPLITS.items():
            t0 = time.perf_counter()
            u = fine(name, ics(seed, n))[:, :, ::STRIDE].astype(np.float32)
            meta = {"system": name, "label": s.label, "params": s.params, "R_known": s.known_formula,
                    "R_unknown": s.unknown_formula, "split": split, "seed": seed, "n": n, "ic": IC,
                    "solver": f"Exponax ETDRK4 (src.reference.exponax_reaction), float64, {N_FINE} points, "
                              f"dt={T_END / N_STEPS / SUBSTEPS}, 2/3 dealiasing, linear part nu*lap + R'(0)",
                    "stored": f"every {STRIDE}th point ({N_FINE // STRIDE}), dt={T_END / N_STEPS}, float32",
                    "x": "x_i = i / 256 on [0, 1) periodic", "reactions": "src/reference/reactions.py"}
            path = DATA / s.data_file.format(split=split)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, u=u, x=x, t=t, meta=json.dumps(meta))
            rec = {"generated": str(path.relative_to(ROOT)), "shape": list(u.shape), "finite": bool(np.isfinite(u).all()),
                   "s": round(time.perf_counter() - t0, 1)}
            if split != "test":  # the test split is written, not inspected
                rec["range"] = [float(u.min()), float(u.max())]
            log(rec)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    uu = np.linspace(0, 1, 401)
    for a, (name, s) in zip(ax, SYSTEMS.items()):
        a.plot(uu, s.R_known(uu), label=f"known: {s.known_formula}")
        a.plot(uu, s.R_unknown(uu), label=f"unknown: {s.unknown_formula}")
        a.plot(uu, s.R_full(uu), "k", lw=2, label="full R")
        a.axhline(0, c="gray", lw=.5)
        a.set(title=f"{name} {s.label}", xlabel="u")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "2026-12-06_phase5_reactions.png", dpi=120)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for a, (name, s) in zip(ax, SYSTEMS.items()):
        ref = np.load(DATA / s.data_file.format(split="val"))["u"].astype(np.float64)
        n = ref.shape[0]
        full = cs.reaction_rollout(ref[:, 0], NU, s.R_full, DX, DT, N_STEPS)
        known = cs.reaction_rollout(ref[:, 0], NU, s.R_known, DX, DT, N_STEPS)
        one = cs.reaction_step(ref[:, :-1], NU, s.R_full, DX, DT)  # teacher-forced single steps
        per_t = nrmse_t(full[:, 1:], ref[:, 1:])
        ranges = {}
        for split in ("train", "val"):
            u0 = ref[:, 0] if split == "val" else np.load(DATA / s.data_file.format(split="train"))["u"][:100, 0].astype(np.float64)
            r = full if split == "val" else cs.reaction_rollout(u0, NU, s.R_full, DX, DT, N_STEPS)
            ranges[split] = [float(r.min()), float(r.max())]
        log({"report": name, "split": "val", "n": n, "params": s.params,
             "coarse_nrmse_rollout": float(per_t.mean()), "coarse_nrmse_rollout_t1": float(per_t[:, -1].mean()),
             "coarse_nrmse_step": float(nrmse_t(one, ref[:, 1:]).mean()),
             "known_only_nrmse_rollout_vs_ref": float(nrmse_t(known[:, 1:], ref[:, 1:]).mean()),
             "known_only_range": [float(known.min()), float(known.max())],
             "ref_range_val": [float(ref.min()), float(ref.max())], "coarse_range": ranges,
             "frac_u_gt_0.2_t0_t1": [float((ref[:, 0] > .2).mean()), float((ref[:, -1] > .2).mean())]})
        im = a.imshow(ref[0].T, origin="lower", aspect="auto", extent=[0, T_END, 0, 1], vmin=0, vmax=1, cmap="viridis")
        a.set(title=f"{name} {s.label}, val trajectory 0", xlabel="t", ylabel="x")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.savefig(FIG / "2026-12-06_phase5_val_spacetime.png", dpi=120)


if __name__ == "__main__":
    {"check": check, "generate": generate, "report": report}[sys.argv[1]]()
