"""Fine-grid reference for 1D reaction-diffusion with an arbitrary pointwise reaction (Exponax ETDRK4).

    du/dt = nu * d2u/dx2 + R(u),   x in [0, L) periodic.

Exponax has no stepper for an arbitrary pointwise R, so this subclasses its BaseStepper and
BaseNonlinearFun and uses Exponax's own ETDRK4 integrator. The split mirrors Exponax's FisherKPP:
linear operator nu * laplace + c with c = R'(0), nonlinear part R(u) - c u evaluated pseudo-spectrally
on the 2/3-dealiased state. With R = rho u (1 - u) and c = rho this is Exponax FisherKPP
(checked in generate_partial_physics.py --check). Float64 (x64 enabled on import).
"""

from __future__ import annotations

from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import exponax as ex  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from exponax._base_stepper import BaseStepper  # noqa: E402
from exponax._spectral import build_laplace_operator  # noqa: E402
from exponax.nonlin_fun._base import BaseNonlinearFun  # noqa: E402


class PointwiseNonlinearFun(BaseNonlinearFun):
    reaction: Callable
    linear_coeff: float

    def __init__(self, num_spatial_dims, num_points, *, reaction, linear_coeff, dealiasing_fraction):
        super().__init__(num_spatial_dims, num_points, dealiasing_fraction=dealiasing_fraction)
        self.reaction = reaction
        self.linear_coeff = linear_coeff

    def __call__(self, u_hat):
        u = self.ifft(self.dealias(u_hat))
        return self.fft(self.reaction(u) - self.linear_coeff * u)


class PointwiseReactionDiffusion(BaseStepper):
    diffusivity: float
    linear_coeff: float
    reaction: Callable
    dealiasing_fraction: float

    def __init__(self, domain_extent, num_points, dt, *, diffusivity, reaction, linear_coeff, order=4,
                 dealiasing_fraction=2 / 3):
        """reaction: jax-traceable pointwise function u -> R(u); linear_coeff: R'(0)."""
        self.diffusivity = diffusivity
        self.linear_coeff = linear_coeff
        self.reaction = reaction
        self.dealiasing_fraction = dealiasing_fraction
        super().__init__(num_spatial_dims=1, domain_extent=domain_extent, num_points=num_points, dt=dt,
                         num_channels=1, order=order)

    def _build_linear_operator(self, derivative_operator):
        return self.diffusivity * build_laplace_operator(derivative_operator, order=2) + self.linear_coeff

    def _build_nonlinear_fun(self, derivative_operator):
        return PointwiseNonlinearFun(1, self.num_points, reaction=self.reaction, linear_coeff=self.linear_coeff,
                                     dealiasing_fraction=self.dealiasing_fraction)


def solve(u0: np.ndarray, nu: float, reaction: Callable, linear_coeff: float, t_end: float, n_out: int,
          substeps: int, domain_extent: float = 1.0, order: int = 4, batch: int = 250) -> np.ndarray:
    """u0: (n, nx). Returns (n, n_out + 1, nx) float64 at t = k * t_end / n_out (internal dt = t_end / (n_out * substeps))."""
    n, nx = u0.shape
    dt = t_end / (n_out * substeps)
    stepper = PointwiseReactionDiffusion(domain_extent, nx, dt, diffusivity=nu, reaction=reaction,
                                         linear_coeff=linear_coeff, order=order)
    roll = jax.jit(jax.vmap(ex.rollout(ex.repeat(stepper, substeps), n_out, include_init=True)))
    out = []
    for i in range(0, n, batch):
        out.append(np.asarray(roll(jnp.asarray(u0[i:i + batch, None, :], dtype=jnp.float64)))[:, :, 0, :])
    return np.concatenate(out, axis=0)
