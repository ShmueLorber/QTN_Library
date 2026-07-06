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

    def test_encoder_encoder_off_diagonal_zero(self):
        """No hops between encoder sites (off-diagonal of e x e block = 0)."""
        block = _H_net[1:_k+1, 1:_k+1].copy()
        np.fill_diagonal(block, 0.0)
        err = np.max(np.abs(block))
        self.assertAlmostEqual(err, 0.0, places=12,
            msg=f"encoder<->encoder off-diag max: {err:.2e}")

    def test_encoder_decoder_zero(self):
        """No direct encoder<->decoder connections."""
        enc_rows = slice(1, _k + 1)
        dec_cols = slice(_k + _m + 1, _l)
        err = np.max(np.abs(_H_net[enc_rows, dec_cols]))
        self.assertAlmostEqual(err, 0.0, places=12,
            msg=f"encoder<->decoder max: {err:.2e}")

    def test_decoder_decoder_off_diagonal_zero(self):
        """No hops between decoder sites (off-diagonal of d x d block = 0)."""
        block = _H_net[_k+_m+1:, _k+_m+1:].copy()
        np.fill_diagonal(block, 0.0)
        err = np.max(np.abs(block))
        self.assertAlmostEqual(err, 0.0, places=12,
            msg=f"decoder<->decoder off-diag max: {err:.2e}")


class TestHFromVecLayered(unittest.TestCase):
    """Structural constraints hold with intermediate encoder/decoder layers."""

    k, ik, m, iq, q = 2, 2, 3, 2, 2

    def setUp(self):
        n = self.k + self.ik + self.m + self.iq + self.q
        H_vec = random_H_vec(self.k, self.m, self.q, scale=0.5, seed=7,
                              inter_k=self.ik, inter_q=self.iq)
        self.H_net = H_from_vec(H_vec, self.k, self.m, self.q,
                                 inter_k=self.ik, inter_q=self.iq)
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
        e_sl  = slice(1,              1 + k)
        ik_sl = slice(1 + k,          1 + k + ik)
        m_sl  = slice(1 + k + ik,     1 + k + ik + m)
        iq_sl = slice(1 + k + ik + m, 1 + k + ik + m + iq)
        d_sl  = slice(1 + k + ik + m + iq, self.l)

        blocks = [
            self.H_net[e_sl, m_sl], self.H_net[ik_sl, iq_sl],
            self.H_net[ik_sl, d_sl], self.H_net[m_sl, d_sl],
            self.H_net[e_sl, iq_sl],
        ]
        for block in blocks:
            self.assertAlmostEqual(np.max(np.abs(block)), 0.0, places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
