import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import QTNModel, Topology
from training.adjoint import batch_cost_and_gradient


class _DummyRatioModel(QTNModel):
    """
    Minimal QTNModel for testing the generic adjoint machinery.

    cost = mean((pop_dec/sum(pop_dec) - target)^2), the same
    scale-invariant-ratio pattern classification/clustering will use.
    encode(x) = x (already a normalised amplitude vector on the k encoder sites).
    """

    def __init__(self, topo: Topology, gamma_in, gamma_out, gamma_dep):
        self._topo     = topo
        self.gamma_in  = gamma_in
        self.gamma_out = gamma_out
        self.gamma_dep = gamma_dep

    def topology(self) -> Topology:
        return self._topo

    def encode(self, x: np.ndarray) -> np.ndarray:
        return x

    def cost(self, rho: np.ndarray, target: np.ndarray):
        topo      = self._topo
        d_start   = topo.encoder_neurons + topo.inter_k + topo.latent + topo.inter_q + 1
        d_end     = d_start + topo.decoder_neurons
        u         = np.real(np.diag(rho)[d_start:d_end])
        U         = float(np.sum(u))
        q         = topo.decoder_neurons
        if abs(U) < 1e-12:
            return 1.0, np.zeros_like(rho)
        p       = u / U
        r       = p - target
        value   = float(np.mean(r ** 2))
        scalar2 = float(np.dot(r, p))
        dC_drho = np.zeros_like(rho)
        for j in range(q):
            dC_drho[d_start + j, d_start + j] = (2.0 / q) / U * (r[j] - scalar2)
        return value, dC_drho


class TestAdjointGradient(unittest.TestCase):
    def setUp(self):
        self.topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        self.gamma_in  = np.ones(self.topo.encoder_neurons)
        self.gamma_out = np.ones(self.topo.decoder_neurons)
        self.gamma_dep = 0.03
        self.model = _DummyRatioModel(self.topo, self.gamma_in, self.gamma_out, self.gamma_dep)

        rng = np.random.default_rng(0)
        psi1 = np.array([1.0, 0.0])
        psi2 = np.array([0.0, 1.0])
        self.inputs  = [psi1, psi2]
        self.targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]

        self.H_vec = random_H_vec(
            self.topo.encoder_neurons, self.topo.latent, self.topo.decoder_neurons,
            scale=0.5, seed=3,
        )

    def test_gradient_matches_finite_difference(self):
        cost0, grad = batch_cost_and_gradient(self.model, self.H_vec, self.inputs, self.targets)

        eps = 1e-6
        rng = np.random.default_rng(1)
        # Check a handful of random parameter indices rather than all n^2 (cheap + representative)
        idxs = rng.choice(len(self.H_vec), size=8, replace=False)
        for i in idxs:
            H_plus  = self.H_vec.copy(); H_plus[i]  += eps
            H_minus = self.H_vec.copy(); H_minus[i] -= eps
            c_plus,  _ = batch_cost_and_gradient(self.model, H_plus,  self.inputs, self.targets)
            c_minus, _ = batch_cost_and_gradient(self.model, H_minus, self.inputs, self.targets)
            fd = (c_plus - c_minus) / (2 * eps)
            self.assertAlmostEqual(grad[i], fd, places=5,
                                    msg=f"index {i}: analytic={grad[i]!r} fd={fd!r}")

    def test_cost_is_finite_and_nonnegative(self):
        cost, _ = batch_cost_and_gradient(self.model, self.H_vec, self.inputs, self.targets)
        self.assertTrue(np.isfinite(cost))
        self.assertGreaterEqual(cost, 0.0)


if __name__ == '__main__':
    unittest.main()
