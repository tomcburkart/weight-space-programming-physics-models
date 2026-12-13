"""Fine-grid Fisher-KPP reference with Exponax (pseudo-spectral ETDRK, float64).

    du/dt = nu * d2u/dx2 + rho * u * (1 - u),   x in [0, L) periodic.

Used for approach 1 (fine reference) and as the reference data for all
approaches. Runs on CPU with JAX x64 enabled.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import exponax as ex  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def make_stepper(nu: float, rho: float, num_points: int, dt: float, domain_extent: float = 1.0, order: int = 4):
    return ex.stepper.reaction.FisherKPP(
        1, domain_extent, num_points, dt, diffusivity=nu, reactivity=rho, order=order
    )


def solve(u0: np.ndarray, nu: float, rho: float, t_end: float, n_out: int, substeps: int,
          domain_extent: float = 1.0, order: int = 4, batch: int = 250) -> np.ndarray:
    """u0: (n, nx). Returns (n, n_out + 1, nx) float64 at t = k * t_end / n_out.

    Internal step dt = t_end / (n_out * substeps).
    """
    n, nx = u0.shape
    dt = t_end / (n_out * substeps)
    stepper = make_stepper(nu, rho, nx, dt, domain_extent, order)
    sub = ex.repeat(stepper, substeps)
    roll = jax.jit(jax.vmap(ex.rollout(sub, n_out, include_init=True)))
    out = []
    for i in range(0, n, batch):
        x = jnp.asarray(u0[i:i + batch, None, :], dtype=jnp.float64)  # (b, 1 channel, nx)
        out.append(np.asarray(roll(x))[:, :, 0, :])
    return np.concatenate(out, axis=0)
