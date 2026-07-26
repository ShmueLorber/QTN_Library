import unittest
import numpy as np

from core.hamiltonian import H_from_vec, random_H_vec

# ---------------------------------------------------------------------------
# Single-particle network Hamiltonian
# ---------------------------------------------------------------------------

_k, _m, _q = 3, 2, 3
_n = _k + _m + _q
_l = _n + 1

_H_vec = random_H_vec(_k, _m, _q, scale=0.5, seed=42)
_H_net = H_from_vec(_H_vec, _k, _m, _q)


class TestHFromVec(unittest.TestCase):
    """Structural constraints and Hermiticity of the network Hamiltonian."""

    def test_shape(self):
        """H_net must be (l x l) with l = 1 + k + m + q."""
        self.assertEqual(_H_net.shape, (_l, _l))

    def test_vacuum_decoupled(self):
        """Row 0 and col 0 (vacuum) must be all zeros."""
        self.assertAlmostEqual(np.max(np.abs(_H_net[0, :])), 0.0, places=12)
        self.assertAlmostEqual(np.max(np.abs(_H_net[:, 0])), 0.0, places=12)

    def test_hermitian(self):
        """H_net must equal its conjugate transpose."""
        err = np.max(np.abs(_H_net - _H_net.conj().T))
        self.assertLess(err, 1e-12, msg=f"Hermiticity error: {err:.2e}")

    def test_input_input_off_diagonal_zero(self):
        """No hops between input sites (off-diagonal of the input x input block = 0)."""
        block = _H_net[1:_k+1, 1:_k+1].copy()
        np.fill_diagonal(block, 0.0)
        err = np.max(np.abs(block))
        self.assertAlmostEqual(err, 0.0, places=12,
            msg=f"input<->input off-diag max: {err:.2e}")

    def test_input_output_zero(self):
        """No direct input<->output connections."""
        in_rows = slice(1, _k + 1)
        out_cols = slice(_k + _m + 1, _l)
        err = np.max(np.abs(_H_net[in_rows, out_cols]))
        self.assertAlmostEqual(err, 0.0, places=12,
            msg=f"input<->output max: {err:.2e}")

    def test_output_output_off_diagonal_zero(self):
        """No hops between output sites (off-diagonal of the output x output block = 0)."""
        block = _H_net[_k+_m+1:, _k+_m+1:].copy()
        np.fill_diagonal(block, 0.0)
        err = np.max(np.abs(block))
        self.assertAlmostEqual(err, 0.0, places=12,
            msg=f"output<->output off-diag max: {err:.2e}")


class TestHFromVecLayered(unittest.TestCase):
    """Structural constraints hold with intermediate input/output layers."""

    k, ik, m, iq, q = 2, 2, 3, 2, 2

    def setUp(self):
        n = self.k + self.ik + self.m + self.iq + self.q
        H_vec = random_H_vec(self.k, self.m, self.q, scale=0.5, seed=7,
                              inter_input=self.ik, inter_output=self.iq)
        self.H_net = H_from_vec(H_vec, self.k, self.m, self.q,
                                 inter_input=self.ik, inter_output=self.iq)
        self.n = n
        self.l = n + 1

    def test_shape(self):
        self.assertEqual(self.H_net.shape, (self.l, self.l))

    def test_hermitian(self):
        err = np.max(np.abs(self.H_net - self.H_net.conj().T))
        self.assertLess(err, 1e-12, msg=f"Hermiticity error: {err:.2e}")

    def test_skip_connections_blocked(self):
        """e<->m, ik<->iq, ik<->d, m<->d, e<->iq must all be zero when intermediates exist."""
        k, ik, m, iq, q = self.k, self.ik, self.m, self.iq, self.q
        in_sl  = slice(1,              1 + k)
        mid_in_sl = slice(1 + k,          1 + k + ik)
        m_sl  = slice(1 + k + ik,     1 + k + ik + m)
        mid_out_sl = slice(1 + k + ik + m, 1 + k + ik + m + iq)
        out_sl  = slice(1 + k + ik + m + iq, self.l)

        blocks = [
            self.H_net[in_sl, m_sl], self.H_net[mid_in_sl, mid_out_sl],
            self.H_net[mid_in_sl, out_sl], self.H_net[m_sl, out_sl],
            self.H_net[in_sl, mid_out_sl],
        ]
        for block in blocks:
            self.assertAlmostEqual(np.max(np.abs(block)), 0.0, places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
