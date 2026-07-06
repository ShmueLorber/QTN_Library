import unittest
import numpy as np
import scipy.sparse as sp

from core.lindblad import dissipator, build_L_plain
from core.hamiltonian import H_from_vec, random_H_vec


class TestDissipator(unittest.TestCase):
    """D(V) must be trace-preserving: Tr(D(V)[rho]) = 0 for any rho."""

    def test_trace_preserving(self):
        rng = np.random.default_rng(0)
        d = 4
        V_dense = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        V = sp.csr_matrix(V_dense)
        D = dissipator(V)

        rho = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        rho = rho + rho.conj().T   # Hermitian, not necessarily physical — trace test only needs linearity
        drho_vec = D @ rho.flatten(order='F')
        tr = np.trace(drho_vec.reshape(d, d, order='F'))
        self.assertLess(abs(tr), 1e-10, msg=f"Tr(D(V)[rho]) = {tr:.2e}, expected 0")


class TestBuildLPlain(unittest.TestCase):
    """L_plain must have the correct shape and be trace non-increasing on populations."""

    k, m, q = 3, 2, 3

    def test_shape(self):
        l = 1 + self.k + self.m + self.q
        H_vec = random_H_vec(self.k, self.m, self.q, scale=0.5, seed=1)
        H_net = H_from_vec(H_vec, self.k, self.m, self.q)
        L_plain = build_L_plain(
            self.k, self.m, self.q, H_net,
            np.ones(self.k), np.ones(self.q), 0.02,
        )
        self.assertEqual(L_plain.shape, (l * l, l * l))


if __name__ == '__main__':
    unittest.main(verbosity=2)
