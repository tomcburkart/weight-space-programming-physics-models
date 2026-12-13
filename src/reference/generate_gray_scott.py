"""Generate the Gray-Scott development dataset (spec: docs/PLAN.md, Test cases, Gray-Scott).

Reference: Exponax GrayScott, ETDRK4, float64, 256 x 256 on [-1, 1]^2 periodic, internal dt = 1,
dealiasing 1/2 (alias-free for the cubic term). Stored every 10 time units for t in [0, 1000]
(101 snapshots), subsampled to 128 x 128 (every 2nd point), float32, array u: (n, 101, 2, 128, 128),
channels (A, B). The 64 x 64 development grid is u[..., ::2, ::2].
ICs: The Well's two generators (random Gaussians, Fourier perturbation), half of each.

Usage: uv run python -m src.reference.generate_gray_scott [--regimes all|gliders,maze]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.reference.exponax_gray_scott import REGIMES, ic_fourier, ic_gaussians, solve

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "gray_scott"
N_FINE, STRIDE = 256, 2
T_END, N_OUT, SUBSTEPS = 1000.0, 100, 10
SPLITS = {"train": (0, 50), "val": (1, 10), "test": (2, 10)}  # split: (seed offset, n)


def make_ics(regime: str, split: str) -> np.ndarray:
    f, k = REGIMES[regime]
    seed_off, n = SPLITS[split]
    rng = np.random.default_rng(1000 * (list(REGIMES).index(regime) + 1) + seed_off)
    ics = [ic_gaussians(rng, N_FINE) if i % 2 == 0 else ic_fourier(rng, N_FINE, f, k) for i in range(n)]
    return np.stack(ics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="all")
    args = ap.parse_args()
    regimes = list(REGIMES) if args.regimes == "all" else args.regimes.split(",")
    for regime in regimes:
        f, k = REGIMES[regime]
        for split in SPLITS:
            path = OUT / split / f"{regime}.npz"
            if path.exists():
                print("exists", path); continue
            t0 = time.perf_counter()
            ab0 = make_ics(regime, split)
            u = solve(ab0, f, k, T_END, N_OUT, SUBSTEPS, batch=5)[..., ::STRIDE, ::STRIDE].astype(np.float32)
            meta = {"regime": regime, "f": f, "k": k, "d_A": 2e-5, "d_B": 1e-5, "split": split,
                    "seed": 1000 * (list(REGIMES).index(regime) + 1) + SPLITS[split][0], "n": int(u.shape[0]),
                    "ic": "even index: The Well random Gaussians; odd index: The Well Fourier perturbation",
                    "solver": f"Exponax GrayScott ETDRK4 float64, {N_FINE}^2, dt={T_END / N_OUT / SUBSTEPS}, dealias 1/2",
                    "stored": f"every {STRIDE}nd point ({N_FINE // STRIDE}^2), every {T_END / N_OUT} time units, float32",
                    "domain": "[-1, 1)^2 periodic, x_i = -1 + 2 i / 128"}
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, u=u, t=np.linspace(0, T_END, N_OUT + 1), meta=json.dumps(meta))
            print(f"{path.relative_to(ROOT)} {u.shape} A[{u[:, :, 0].min():.2f},{u[:, :, 0].max():.2f}] "
                  f"B[{u[:, :, 1].min():.2f},{u[:, :, 1].max():.2f}] std(B,t=1000) {u[:, -1, 1].std((-2, -1)).mean():.3f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
