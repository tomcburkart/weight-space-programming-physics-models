"""Reactions of the phase 5 D systems (partly known physics): single source of truth.

All systems are 1D reaction-diffusion equations on x in [0, 1) with periodic boundaries,

    du/dt = NU * d2u/dx2 + R(u),        R(u) = R_known(u) + R_unknown(u),

with the same "seeded patches" initial conditions as Fisher-KPP (src/reference/generate_fisher_kpp.py)
and the same explicit-Euler coarse scheme (src/reference/coarse_scheme.py, reaction_step) at
dx = DX = 1/256, dt = DT = 0.005, T_END = 1 (N_STEPS = 200 steps). States stay in U_RANGE = [0, 1]
(checked on the fine reference and the coarse scheme for train/val), which is also the approximation
range for every reaction part (one hinge bank of u per part in the build).

Systems (rho = 1 everywhere, so rho * dt = 0.005):

- S0 Fisher-KPP:      R = rho u - rho u^2.
      known   rho u                       (growth)
      unknown -rho u^2                    (crowding)
- S1 spruce budworm:  R = rho u (1 - u) - beta u^2 / (alpha^2 + u^2),   alpha = 0.1, beta = 0.2.
      known   rho u (1 - u)               (logistic growth)
      unknown -beta u^2 / (alpha^2 + u^2) (Holling type III predation)
  Fixed points 0 (unstable), 0.0683 (stable, refuge), 0.2 (unstable, threshold), 0.7317 (stable, outbreak):
  bistable, so a patch below 0.2 decays to the refuge level and one above grows to the outbreak level.
  In the dimensionless budworm form r v (1 - v / q) - v^2 / (1 + v^2) (u = alpha v) this is
  q = 1 / alpha = 10, r = rho alpha / beta = 0.5, inside the classic bistable range.
- S2 sine variant:    R = rho sin(pi u / 2) (1 - u).
      known   rho sin(pi u / 2)
      unknown -rho u sin(pi u / 2)
  Fixed points 0 (unstable) and 1 (stable). The known part alone is positive on (0, 1] and drives
  u above 1; only the unknown part keeps the state in [0, 1].

Rollout nRMSE (coarse scheme, train ICs seed 0, t in (0, 1]) between the full system and the system
with the unknown summand dropped: S0 0.44, S1 0.19, S2 0.40 (criterion: at least 0.1).

The functions take an array module `xp` (numpy by default; pass jax.numpy or torch) because S2 needs
xp.sin; S0 and S1 use arithmetic only. R_full is defined as R_known + R_unknown, so the split is exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NU = 1e-3
DX = 1.0 / 256
DT = 0.005
T_END = 1.0
N_STEPS = 200
U_RANGE = (0.0, 1.0)  # state range and approximation range of every reaction part


@dataclass(frozen=True)
class System:
    name: str
    label: str
    params: dict
    known_formula: str
    unknown_formula: str
    fixed_points: dict = field(default_factory=dict)

    def R_known(self, u, xp=np):
        raise NotImplementedError

    def R_unknown(self, u, xp=np):
        raise NotImplementedError

    def R_full(self, u, xp=np):
        return self.R_known(u, xp) + self.R_unknown(u, xp)

    @property
    def linear_coeff(self) -> float:
        """R'(0): linear part handed to the exponential integrator of the fine reference."""
        raise NotImplementedError

    @property
    def data_file(self) -> str:
        """Path of the reference data relative to data/, with {split} in train, val, test."""
        return f"partial_physics/{{split}}/{self.name}.npz"


class FisherKPP(System):
    def R_known(self, u, xp=np):
        return self.params["rho"] * u

    def R_unknown(self, u, xp=np):
        return -self.params["rho"] * u * u

    @property
    def linear_coeff(self):
        return self.params["rho"]

    @property
    def data_file(self):
        return "fisher_kpp/{split}/nu0.001_rho1.0.npz"  # existing Fisher-KPP data (train has 1,000)


class Budworm(System):
    def R_known(self, u, xp=np):
        return self.params["rho"] * u * (1.0 - u)

    def R_unknown(self, u, xp=np):
        a, b = self.params["alpha"], self.params["beta"]
        return -b * u * u / (a * a + u * u)

    @property
    def linear_coeff(self):
        return self.params["rho"]


class SineVariant(System):
    def R_known(self, u, xp=np):
        return self.params["rho"] * xp.sin(0.5 * math.pi * u)

    def R_unknown(self, u, xp=np):
        return -self.params["rho"] * u * xp.sin(0.5 * math.pi * u)

    @property
    def linear_coeff(self):
        return self.params["rho"] * 0.5 * math.pi


SYSTEMS: dict[str, System] = {
    "S0": FisherKPP("S0", "Fisher-KPP", {"nu": NU, "rho": 1.0}, "rho u", "-rho u^2",
                    {"stable": [1.0], "unstable": [0.0]}),
    "S1": Budworm("S1", "spruce budworm", {"nu": NU, "rho": 1.0, "alpha": 0.1, "beta": 0.2},
                  "rho u (1 - u)", "-beta u^2 / (alpha^2 + u^2)",
                  {"stable": [0.0683, 0.7317], "unstable": [0.0, 0.2]}),
    "S2": SineVariant("S2", "sine variant", {"nu": NU, "rho": 1.0}, "rho sin(pi u / 2)", "-rho u sin(pi u / 2)",
                      {"stable": [1.0], "unstable": [0.0]}),
}
