"""
models.classification — port of Classification_matlab_files onto the shared
QTNModel contract (models/base.py).

Reuses core/ as-is: the MATLAB reference computes the steady state via
null(L_full) (full eigendecomposition) and optimizes with PSO; here the same
physics (core/hamiltonian.py:H_from_vec, core/lindblad.py:build_L_plain) is
solved via the rank-1 method (core/dynamics.py:compute_steady_state) and
trained via the generic adjoint gradient + Adam (training/), both already
validated against the null-space/finite-difference references.

Readout = decoder-site population ratios (core/observables.py:site_population)
— steady-state population and output current are the same observable here, so
no separate current-extraction path is needed. Cost = squared Euclidean
distance to a one-hot label, matching Classification_matlab_files/parallelCF.m's
sum(vecnorm(J_vec - J_TS, 2, 1).^2).
"""

import numpy as np

from core.observables import site_population
from models.base import QTNModel, Topology


class ClassificationModel(QTNModel):
    def __init__(self, topo: Topology, gamma_in: np.ndarray, gamma_out: np.ndarray, gamma_dep: float):
        self._topo     = topo
        self.gamma_in  = gamma_in
        self.gamma_out = gamma_out
        self.gamma_dep = gamma_dep

    def topology(self) -> Topology:
        return self._topo

    def encode(self, x: np.ndarray) -> np.ndarray:
        """L2-normalize the raw feature vector onto the k encoder sites."""
        x = np.asarray(x, dtype=float)
        return x / np.linalg.norm(x)

    def cost(self, rho: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Squared Euclidean distance between normalized decoder-site populations
        and a one-hot target label.
        """
        topo = self._topo
        d_sl = slice(topo.n - topo.decoder_neurons + 1, topo.n + 1)

        pop, total = site_population(rho, d_sl)
        if abs(total) < 1e-12:
            return 1.0, np.zeros_like(rho)

        p = pop / total
        r = p - np.asarray(target, dtype=float)
        value   = float(np.sum(r ** 2))
        scalar2 = float(np.dot(r, p))

        dC_drho = np.zeros_like(rho)
        for j in range(topo.decoder_neurons):
            dC_drho[d_sl.start + j, d_sl.start + j] = (2.0 / total) * (r[j] - scalar2)
        return value, dC_drho
