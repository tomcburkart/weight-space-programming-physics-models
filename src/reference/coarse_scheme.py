"""NumPy reference of the coarse finite-difference schemes that approach 3 encodes.

Explicit (forward) Euler in time, second-order central differences in space, periodic boundaries.
The reaction term is evaluated exactly (no piecewise-linear approximation): this is the target the
hand-built network must match to 1e-6 per step (CLAUDE.md ground rule 5).

Fisher-KPP 1D:   u <- u + dt * (nu * (u[i+1] - 2u[i] + u[i-1]) / dx^2 + rho * u * (1 - u))
Generic 1D:      u <- u + dt * (nu * (u[i+1] - 2u[i] + u[i-1]) / dx^2 + R(u)), R any pointwise reaction
                 (phase 5 D systems: src/reference/reactions.py)
Gray-Scott 2D:   A <- A + dt * (dA * lap5(A) - A B^2 + f (1 - A))
                 B <- B + dt * (dB * lap5(B) + A B^2 - (f + k) B)
with lap5 the 5-point Laplacian on a square grid of spacing dx.
"""

from __future__ import annotations

import numpy as np


def lap1d(u: np.ndarray, dx: float) -> np.ndarray:
    """Periodic 3-point Laplacian along the last axis."""
    return (np.roll(u, -1, axis=-1) - 2.0 * u + np.roll(u, 1, axis=-1)) / dx**2


def lap2d(u: np.ndarray, dx: float) -> np.ndarray:
    """Periodic 5-point Laplacian over the last two axes."""
    return (np.roll(u, -1, -1) + np.roll(u, 1, -1) + np.roll(u, -1, -2) + np.roll(u, 1, -2) - 4.0 * u) / dx**2


def fisher_kpp_step(u: np.ndarray, nu: float, rho: float, dx: float, dt: float) -> np.ndarray:
    return u + dt * (nu * lap1d(u, dx) + rho * u * (1.0 - u))


def reaction_step(u: np.ndarray, nu: float, reaction, dx: float, dt: float) -> np.ndarray:
    """Explicit Euler step for du/dt = nu u_xx + R(u); `reaction` maps a NumPy array to R(u) pointwise."""
    return u + dt * (nu * lap1d(u, dx) + reaction(u))


def reaction_rollout(u0: np.ndarray, nu: float, reaction, dx: float, dt: float, n_steps: int,
                     substeps: int = 1) -> np.ndarray:
    """u0: (..., nx). Returns (..., n_steps + 1, nx), float64. Each stored step uses `substeps` Euler steps."""
    u = np.asarray(u0, dtype=np.float64)
    out = [u]
    h = dt / substeps
    for _ in range(n_steps):
        for _ in range(substeps):
            u = reaction_step(u, nu, reaction, dx, h)
        out.append(u)
    return np.stack(out, axis=-2)


def gray_scott_step(a: np.ndarray, b: np.ndarray, d_a: float, d_b: float, f: float, k: float,
                    dx: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    ab2 = a * b * b
    a_new = a + dt * (d_a * lap2d(a, dx) - ab2 + f * (1.0 - a))
    b_new = b + dt * (d_b * lap2d(b, dx) + ab2 - (f + k) * b)
    return a_new, b_new


def fisher_kpp_rollout(u0: np.ndarray, nu: float, rho: float, dx: float, dt: float, n_steps: int,
                       substeps: int = 1) -> np.ndarray:
    """u0: (..., nx). Returns (..., n_steps + 1, nx), float64. Each stored step uses `substeps` Euler steps."""
    u = np.asarray(u0, dtype=np.float64)
    out = [u]
    h = dt / substeps
    for _ in range(n_steps):
        for _ in range(substeps):
            u = fisher_kpp_step(u, nu, rho, dx, h)
        out.append(u)
    return np.stack(out, axis=-2)


def gray_scott_rollout(a0: np.ndarray, b0: np.ndarray, d_a: float, d_b: float, f: float, k: float,
                       dx: float, dt: float, n_steps: int, substeps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """a0, b0: (..., ny, nx). Returns two arrays (..., n_steps + 1, ny, nx), float64."""
    a, b = np.asarray(a0, dtype=np.float64), np.asarray(b0, dtype=np.float64)
    out_a, out_b = [a], [b]
    h = dt / substeps
    for _ in range(n_steps):
        for _ in range(substeps):
            a, b = gray_scott_step(a, b, d_a, d_b, f, k, dx, h)
        out_a.append(a)
        out_b.append(b)
    return np.stack(out_a, axis=-3), np.stack(out_b, axis=-3)


def fisher_kpp_stability(nu: float, rho: float, dx: float, dt: float) -> dict:
    """Linear stability numbers of the explicit scheme: diffusion needs nu dt / dx^2 <= 1/2."""
    return {"diffusion_number": nu * dt / dx**2, "reaction_number": rho * dt,
            "stable": nu * dt / dx**2 <= 0.5 and rho * dt < 2.0}
