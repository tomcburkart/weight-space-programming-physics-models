"""Gray-Scott 2D reference with Exponax (pseudo-spectral ETDRK, float64), The Well conventions.

    dA/dt = d_A lap(A) - A B^2 + f (1 - A)
    dB/dt = d_B lap(B) + A B^2 - (f + k) B
on a periodic square of side 2 (The Well: [-1, 1]^2). Initial conditions follow The Well's generator
(github.com/danfortunato/spectral-gray-scott, gen_gs.m / init_fourier.m / random_gaussians.m).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import exponax as ex  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

L = 2.0
D_A, D_B = 2e-5, 1e-5
REGIMES = {"gliders": (0.014, 0.054), "bubbles": (0.098, 0.057), "maze": (0.029, 0.057),
           "worms": (0.058, 0.065), "spirals": (0.018, 0.051), "spots": (0.030, 0.062)}


def _grid(n):
    x = -1.0 + L * np.arange(n) / n
    return np.meshgrid(x, x, indexing="ij")


def _normalize(u):
    u = u - u.min()
    return u / u.max()


def ic_gaussians(rng: np.random.Generator, n: int) -> np.ndarray:
    """A = normalize(1 - G1), B = normalize(G2); G = sum of 10-100 periodic Gaussians a exp(-s r^2),
    a in [1, 3], s in [150, 300] (gen_gs.m, random_gaussians.m)."""
    X, Y = _grid(n)

    def gauss():
        m = rng.integers(10, 101)
        a = rng.uniform(1, 3, m)
        s = rng.uniform(150, 300, m)
        cx = rng.uniform(-1, 1, m)
        cy = rng.uniform(-1, 1, m)
        u = np.zeros_like(X)
        for ox in (-L, 0, L):          # periodic tiling, as in random_gaussians.m
            for oy in (-L, 0, L):
                r2 = (X[..., None] - cx - ox) ** 2 + (Y[..., None] - cy - oy) ** 2
                u += (a * np.exp(-s * r2)).sum(-1)
        return u

    return np.stack([_normalize(1.0 - gauss()), _normalize(gauss())])


def _trig_interp(c: np.ndarray, n: int) -> np.ndarray:
    """Trigonometric interpolant of an m x m periodic sample set, evaluated on an n x n grid (n >= m)."""
    m = c.shape[0]
    ch = np.fft.fftshift(np.fft.fft2(c))
    pad = (n - m) // 2
    big = np.zeros((n, n), dtype=complex)
    big[pad:pad + m, pad:pad + m] = ch
    return np.real(np.fft.ifft2(np.fft.ifftshift(big))) * (n * n) / (m * m)


def ic_fourier(rng: np.random.Generator, n: int, f: float, k: float, nfourier: int = 32) -> np.ndarray:
    """Perturbation of a homogeneous state by a trig interpolant of 32 x 32 uniform noise (init_fourier.m)."""
    mu, mv, du, dv = 1.0, 0.0, 1.0, 1.0
    if k < (np.sqrt(f) - 2 * f) / 2:
        A = np.sqrt(f) / (f + k)
        mu = np.real((A - np.sqrt(complex(A**2 - 4))) / (2 * A))
        mv = np.real(np.sqrt(f) * (A + np.sqrt(complex(A**2 - 4))) / 2)
        du = 0.9 * min(mu, 1 - mu)
        dv = 0.9 * min(mv, 1 - mv)
    a = mu + 0.5 * du * _trig_interp(rng.random((nfourier, nfourier)) - 0.5, n)
    b = mv + 0.5 * dv * _trig_interp(rng.random((nfourier, nfourier)) - 0.5, n)
    return np.stack([a, b])


def solve(ab0: np.ndarray, f: float, k: float, t_end: float, n_out: int, substeps: int,
          order: int = 4, batch: int = 8) -> np.ndarray:
    """ab0: (n_samples, 2, N, N). Returns (n_samples, n_out + 1, 2, N, N) float64 at t = j * t_end / n_out."""
    ns, _, n, _ = ab0.shape
    dt = t_end / (n_out * substeps)
    st = ex.stepper.reaction.GrayScott(2, L, n, dt, diffusivity_1=D_A, diffusivity_2=D_B,
                                       feed_rate=f, kill_rate=k, order=order)
    roll = jax.jit(jax.vmap(ex.rollout(ex.repeat(st, substeps), n_out, include_init=True)))
    out = [np.asarray(roll(jnp.asarray(ab0[i:i + batch]))) for i in range(0, ns, batch)]
    return np.concatenate(out, 0)
