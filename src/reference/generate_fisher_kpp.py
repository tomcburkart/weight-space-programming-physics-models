"""Generate the Fisher-KPP dataset (spec: docs/PLAN.md, Test cases, Fisher-KPP).

Usage: uv run python -m src.reference.generate_fisher_kpp [--pairs all]
Writes data/fisher_kpp/{train,val}/nu{nu}_rho{rho}.npz and data/fisher_kpp/test/... (held out).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax

from src.reference.exponax_fisher_kpp import solve  # enables x64

import exponax as ex  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "fisher_kpp"

PAIRS = [(2.5e-4, 1.0), (2.5e-4, 10.0), (1e-3, 1.0), (1e-3, 10.0)]
SPLITS = {"train": (0, 1000), "val": (1, 100), "test": (2, 100)}  # split: (seed, n)
N_FINE, STRIDE = 1024, 4
T_END, N_OUT, SUBSTEPS = 1.0, 200, 10
THETA = 0.5
IC = ("seeded patches: s = RandomTruncatedFourierSeries(cutoff=5) rescaled to [0, 1] by ClampingICGenerator; "
      f"u0 = max(s - {THETA}, 0) / (1 - {THETA})")


def initial_conditions(seed: int, n: int) -> np.ndarray:
    gen = ex.ic.ClampingICGenerator(ex.ic.RandomTruncatedFourierSeries(1, cutoff=5), limits=(0.0, 1.0))
    u0 = ex.build_ic_set(gen, num_points=N_FINE, num_samples=n, key=jax.random.PRNGKey(seed))
    s = np.asarray(u0)[:, 0, :]  # ClampingICGenerator rescales each sample to span [0, 1]
    return np.maximum(s - THETA, 0.0) / (1.0 - THETA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="all", help="'all' or e.g. '0.5,1.0'")
    args = ap.parse_args()
    pairs = PAIRS if args.pairs == "all" else [tuple(float(v) for v in args.pairs.split(","))]
    x = np.arange(N_FINE)[::STRIDE] / N_FINE
    t = np.linspace(0.0, T_END, N_OUT + 1)
    for nu, rho in pairs:
        for split, (seed, n) in SPLITS.items():
            t0 = time.perf_counter()
            u0 = initial_conditions(seed, n)
            u = solve(u0, nu, rho, T_END, N_OUT, SUBSTEPS)[:, :, ::STRIDE].astype(np.float32)
            meta = {"nu": nu, "rho": rho, "split": split, "seed": seed, "n": n, "ic": IC,
                    "solver": f"Exponax FisherKPP ETDRK4 float64, {N_FINE} points, dt={T_END / N_OUT / SUBSTEPS}",
                    "stored": f"every {STRIDE}th point ({N_FINE // STRIDE}), dt={T_END / N_OUT}, float32",
                    "x": "x_i = i / 256 on [0, 1) periodic"}
            path = OUT / split / f"nu{nu}_rho{rho}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, u=u, x=x, t=t, meta=json.dumps(meta))
            print(f"{path.relative_to(ROOT)} {u.shape} range [{u.min():.3f}, {u.max():.3f}] "
                  f"empty(u<.05) t=0/.5/1 {(u[:, 0] < .05).mean():.2f}/{(u[:, 100] < .05).mean():.2f}/{(u[:, -1] < .05).mean():.2f} "
                  f"{time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
