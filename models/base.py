"""
models.base — shared contract between the physics core and training.

A QTNModel defines a task on top of the layered-site-chain network:
  - topology()   : site-chain sizes for core.hamiltonian / core.lindblad
  - gamma_in / gamma_out / gamma_dep : fixed (non-trained) dissipation rates
  - encode(x)    : classical input -> psi_in (amplitudes on the k encoder sites)
  - cost(rho, target) -> (value, dC/drho)

cost() must be invariant to the overall trace-scale of rho, i.e. expressed only
through ratios of populations (e.g. pop_i / sum(pop)) rather than raw magnitudes.
training/adjoint.py differentiates through the raw (unnormalised) steady-state
solve rather than the trace-1 rho_s, and this scale-invariance is exactly what
makes C(rho_tilde(H)) identical to C(rho_s(H)) as a function of H — so no
trace/quotient-rule bookkeeping is needed in the generic adjoint code.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Topology:
    encoder_neurons: int
    latent:          int
    decoder_neurons: int
    inter_k:         int = 0
    inter_q:         int = 0

    @property
    def n(self) -> int:
        """Total non-vacuum sites: k + ik + m + iq + q."""
        return self.encoder_neurons + self.inter_k + self.latent + self.inter_q + self.decoder_neurons

    @property
    def l(self) -> int:
        """Total sites including vacuum: n + 1."""
        return self.n + 1


class QTNModel(ABC):
    gamma_in:  np.ndarray
    gamma_out: np.ndarray
    gamma_dep: float

    @abstractmethod
    def topology(self) -> Topology:
        """Site-chain sizes for this model."""

    @abstractmethod
    def encode(self, x) -> np.ndarray:
        """Classical input x -> psi_in (amplitudes on the k encoder sites)."""

    @abstractmethod
    def cost(self, rho: np.ndarray, target) -> tuple[float, np.ndarray]:
        """(value, dC/drho); must be scale-invariant in rho (see module docstring)."""


def decoder_slice(topo: Topology) -> slice:
    """Index range of the q decoder sites within the l x l site-chain."""
    return slice(topo.n - topo.decoder_neurons + 1, topo.n + 1)


def population_squared_distance_cost(
    pop: np.ndarray, total: float, target: np.ndarray, rho_like: np.ndarray, d_sl: slice,
) -> tuple[float, np.ndarray]:
    """
    Squared Euclidean distance between normalized populations (pop/total) and target,
    plus the analytic dC/drho on the decoder diagonal. Shared by classification (target =
    external one-hot label) and clustering (target = a pseudo-label derived from pop/total
    itself) -- both reduce to the same functional form once `target` is known.

    Caller has already computed pop, total = core.observables.site_population(rho, d_sl).
    """
    if abs(total) < 1e-12:
        return 1.0, np.zeros_like(rho_like)

    p = pop / total
    r = p - np.asarray(target, dtype=float)
    value   = float(np.sum(r ** 2))
    scalar2 = float(np.dot(r, p))

    dC_drho = np.zeros_like(rho_like)
    for j in range(len(target)):
        dC_drho[d_sl.start + j, d_sl.start + j] = (2.0 / total) * (r[j] - scalar2)
    return value, dC_drho
