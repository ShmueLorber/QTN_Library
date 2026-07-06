import unittest
import numpy as np

from core.observables import uhlmann_fidelity, coherence_l1, site_population


class TestUhlmannFidelity(unittest.TestCase):
    k = 3

    def setUp(self):
        rng = np.random.default_rng(99)
        raw = rng.standard_normal(self.k) + 1j * rng.standard_normal(self.k)
        self.psi = raw / np.linalg.norm(raw)
        self.rho_in = np.outer(self.psi, self.psi.conj())

        raw2 = rng.standard_normal(self.k) + 1j * rng.standard_normal(self.k)
        raw2 -= np.dot(raw2, self.psi.conj()) * self.psi   # Gram-Schmidt orthogonalize
        self.psi_orth = raw2 / np.linalg.norm(raw2)

    def test_uhlmann_pure_pure_overlap(self):
        """F(|psi><psi|, |psi><psi|) = 1."""
        F = uhlmann_fidelity(self.rho_in, self.rho_in)
        self.assertAlmostEqual(F, 1.0, places=6)

    def test_uhlmann_pure_pure_orthogonal(self):
        """F(|psi><psi|, |perp><perp|) = 0."""
        rho_orth = np.outer(self.psi_orth, self.psi_orth.conj())
        F = uhlmann_fidelity(self.rho_in, rho_orth)
        self.assertAlmostEqual(F, 0.0, places=6)

    def test_uhlmann_reduces_to_overlap_for_pure(self):
        """For pure sigma, F(rho, |psi><psi|) == <psi|rho|psi>."""
        rho_orth = np.outer(self.psi_orth, self.psi_orth.conj())
        alpha = 0.7
        rho_mix = alpha * self.rho_in + (1 - alpha) * rho_orth
        F_general = uhlmann_fidelity(rho_mix, self.rho_in)
        F_overlap  = float(np.real(self.psi.conj() @ rho_mix @ self.psi))
        self.assertAlmostEqual(F_general, F_overlap, places=6)

    def test_uhlmann_symmetry(self):
        """F(rho, sigma) == F(sigma, rho)."""
        rho_orth = np.outer(self.psi_orth, self.psi_orth.conj())
        rho_mix = 0.6 * self.rho_in + 0.4 * rho_orth
        F12 = uhlmann_fidelity(rho_mix, self.rho_in)
        F21 = uhlmann_fidelity(self.rho_in, rho_mix)
        self.assertAlmostEqual(F12, F21, places=6)


class TestCoherenceL1(unittest.TestCase):
    def test_diagonal_matrix_has_zero_coherence(self):
        rho = np.diag([0.3, 0.7]).astype(complex)
        self.assertAlmostEqual(coherence_l1(rho), 0.0, places=12)

    def test_offdiagonal_contributes(self):
        rho = np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex)
        self.assertAlmostEqual(coherence_l1(rho), 0.4, places=12)


class TestSitePopulation(unittest.TestCase):
    def test_normalize(self):
        rho = np.diag([0.1, 0.2, 0.3, 0.4]).astype(complex)
        pop, total = site_population(rho, slice(2, 4), normalize=True)
        self.assertAlmostEqual(total, 0.7, places=12)
        np.testing.assert_allclose(pop, [3/7, 4/7])

    def test_zero_population_not_normalized(self):
        rho = np.zeros((2, 2), dtype=complex)
        pop, total = site_population(rho, slice(0, 2), normalize=True)
        self.assertEqual(total, 0.0)
        np.testing.assert_array_equal(pop, [0.0, 0.0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
