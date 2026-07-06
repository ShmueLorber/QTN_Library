import unittest
import numpy as np
import scipy.sparse as sp

from core.hamiltonian import H_from_vec, random_H_vec
from core.lindblad import (
    build_L_plain,
    build_input_dissipators, build_output_dissipators, build_network_dephasing,
)
from core.dynamics import (
    compute_steady_state, build_psihelp_vec,
    propagate_expm, propagate_lindblad, final_rho,
)

# ---------------------------------------------------------------------------
# Steady-state comparison
# ---------------------------------------------------------------------------
# Two independent methods for the same steady-state rho_s:
#
#   Rank-1 method (ours):  spsolve(L_plain, psihelp_vec)
#   Null method (reference): null(L_full), then normalise by trace
#
# L_full  = Lham + Lin1 + Lin2 + Ldep + L_sink   (full Lindbladian)
# L_plain = Lham +        Lin2 + Ldep + L_sink   (without rank-1 source)
# Lin1[:,0] = psihelp_vec  (rank-1 source, first column only)
# ---------------------------------------------------------------------------

_k, _m, _q = 3, 2, 3
_n = _k + _m + _q
_l = _n + 1

_H_vec = random_H_vec(_k, _m, _q, scale=0.5, seed=42)
_H_net = H_from_vec(_H_vec, _k, _m, _q)

_gamma_in  = np.ones(_k)
_gamma_out = np.ones(_q)
_gamma_dep = 0.02

np.random.seed(7)
_psi_raw = np.random.randn(_k) + 1j * np.random.randn(_k)
_psi_in  = _psi_raw / np.linalg.norm(_psi_raw)

_L_plain   = build_L_plain(_k, _m, _q, _H_net, _gamma_in, _gamma_out, _gamma_dep)
_rho_rank1 = compute_steady_state(_psi_in, _L_plain, _k, _m, _q)


def _build_L_full(psi_in, H_net, gamma_in, gamma_out, gamma_dep, k, m, qn):
    """
    Full Lindbladian  L_full = Lham + Lin1 + Lin2 + Ldep + L_sink.
    Lin1(:,1) = psihelp  (rank-1 source; col 0 in Python).
    """
    l = 1 + k + m + qn

    H    = sp.csr_matrix(H_net)
    Id   = sp.eye(l, format='csr', dtype=complex)
    Lham = -1j * (sp.kron(Id, H) - sp.kron(H.T, Id))

    psihelp          = np.zeros(l, dtype=complex)
    psihelp[1:k + 1] = psi_in
    psihelp_vec      = np.kron(psihelp.conj(), psihelp)

    Lin1       = np.zeros((l ** 2, l ** 2), dtype=complex)
    Lin1[:, 0] = psihelp_vec

    Lin2   = build_input_dissipators(l, k, gamma_in)
    Ldep   = build_network_dephasing(l, gamma_dep)
    L_sink = build_output_dissipators(l, k, 0, m, 0, qn, gamma_out)
    return (Lham + sp.csr_matrix(Lin1) + Lin2 + Ldep + L_sink).tocsr()


def _rho_null_method(psi_in, H_net, gamma_in, gamma_out, gamma_dep, k, m, qn):
    """
    Reference steady state via full eigendecomposition of L_full.

    eig() returns many near-zero candidates; we walk them in order of
    |eigenvalue| and return the first *physical* one:
      - non-zero trace after reshaping
      - all diagonal elements real and >= -1e-4  (positive semidefinite)
      - Tr ~ 1 after normalisation
    """
    from scipy.linalg import eig

    l      = 1 + k + m + qn
    L_full = _build_L_full(psi_in, H_net, gamma_in, gamma_out,
                           gamma_dep, k, m, qn)

    vals, vecs = eig(L_full.toarray())
    for idx in np.argsort(np.abs(vals)):
        rho_vec  = vecs[:, idx]
        rho      = rho_vec.reshape(l, l, order='F')
        tr       = np.trace(rho)
        if abs(tr) < 1e-12:
            continue
        rho_norm = rho / tr
        diag     = np.real(np.diag(rho_norm))
        if np.all(diag >= -1e-4) and abs(np.real(np.trace(rho_norm)) - 1.0) < 1e-3:
            return rho_norm
    raise RuntimeError("No physical steady state found among eigenvectors")


_rho_null = _rho_null_method(
    _psi_in, _H_net, _gamma_in, _gamma_out, _gamma_dep, _k, _m, _q
)


class TestSteadyState(unittest.TestCase):
    """Rank-1 steady state matches null-space reference."""

    def test_diagonal_match(self):
        diag_r = np.real(np.diag(_rho_rank1))
        diag_n = np.real(np.diag(_rho_null))
        np.testing.assert_allclose(
            diag_r, diag_n, atol=1e-6,
            err_msg="Diagonal mismatch between rank-1 and null methods"
        )

    def test_full_matrix_match(self):
        # Align global phase via vacuum element (index 0,0 is real and positive)
        phase = np.angle(_rho_null[0, 0]) - np.angle(_rho_rank1[0, 0])
        rho_null_aligned = _rho_null * np.exp(-1j * phase)
        err = np.max(np.abs(_rho_rank1 - rho_null_aligned))
        self.assertLess(err, 1e-6, msg=f"Max element error: {err:.2e}")

    def test_trace_one(self):
        self.assertAlmostEqual(np.real(np.trace(_rho_rank1)), 1.0, places=6)

    def test_hermitian(self):
        err = np.max(np.abs(_rho_rank1 - _rho_rank1.conj().T))
        self.assertLess(err, 1e-8, msg=f"Hermiticity error: {err:.2e}")


class TestSteadyStateRobust(unittest.TestCase):
    """
    Rank-1 method must match the null-space reference for many (H, psi) pairs.

    5 independent random Hamiltonians (same k/m/q topology).
    For each H, 5 independent normalised encoder input states psi.
    """

    k, m, q = 3, 2, 3
    n_H   = 5
    n_psi = 5

    gamma_in  = np.ones(k)
    gamma_out = np.ones(q)
    gamma_dep = 0.02

    def _cases(self):
        k, m, qn = self.k, self.m, self.q
        for hi in range(self.n_H):
            h_seed = 100 + hi
            H_vec  = random_H_vec(k, m, qn, scale=0.5, seed=h_seed)
            H_net  = H_from_vec(H_vec, k, m, qn)
            L_plain = build_L_plain(k, m, qn, H_net,
                                     self.gamma_in, self.gamma_out, self.gamma_dep)
            for pi in range(self.n_psi):
                p_seed = 200 + hi * self.n_psi + pi
                rng    = np.random.default_rng(p_seed)
                raw    = rng.standard_normal(k) + 1j * rng.standard_normal(k)
                psi_in = raw / np.linalg.norm(raw)
                yield H_net, L_plain, psi_in, h_seed, p_seed

    def test_diagonal_match_robust(self):
        for H_net, L_plain, psi_in, hs, ps in self._cases():
            rho_r = compute_steady_state(psi_in, L_plain, self.k, self.m, self.q)
            rho_n = _rho_null_method(psi_in, H_net,
                                     self.gamma_in, self.gamma_out, self.gamma_dep,
                                     self.k, self.m, self.q)
            np.testing.assert_allclose(
                np.real(np.diag(rho_r)), np.real(np.diag(rho_n)),
                atol=1e-6,
                err_msg=f"Diagonal mismatch  H_seed={hs}  psi_seed={ps}"
            )

    def test_full_matrix_match_robust(self):
        for H_net, L_plain, psi_in, hs, ps in self._cases():
            rho_r = compute_steady_state(psi_in, L_plain, self.k, self.m, self.q)
            rho_n = _rho_null_method(psi_in, H_net,
                                     self.gamma_in, self.gamma_out, self.gamma_dep,
                                     self.k, self.m, self.q)
            phase    = np.angle(rho_n[0, 0]) - np.angle(rho_r[0, 0])
            rho_n_al = rho_n * np.exp(-1j * phase)
            err = np.max(np.abs(rho_r - rho_n_al))
            self.assertLess(err, 1e-6,
                msg=f"Max element error {err:.2e}  H_seed={hs}  psi_seed={ps}")


# ---------------------------------------------------------------------------
# Real-space time propagation
# ---------------------------------------------------------------------------
# L_plain is NOT a valid homogeneous generator on its own: its input term
# (Lin2) is the anti-commutator half of the input dissipator only (see
# build_input_dissipators), kept that way so spsolve(L_plain, psihelp_vec)
# is well posed for the rank-1 steady-state method. It does not preserve
# trace under d/dt rho = L_plain rho.
#
# L_full = Lham + Lin1 + Lin2 + Ldep + L_sink (built above by _build_L_full)
# is the genuine trace-preserving Lindbladian for the same physical network
# (Lin1 supplies the missing "gain" term), so it is the right generator to
# hand to propagate_expm / propagate_lindblad / final_rho.
# ---------------------------------------------------------------------------

_L_full = _build_L_full(_psi_in, _H_net, _gamma_in, _gamma_out, _gamma_dep, _k, _m, _q)
_rho0   = build_psihelp_vec(_psi_in, _l, _k).reshape(_l, _l, order='F')


class TestRealSpacePropagation(unittest.TestCase):
    """propagate_expm / propagate_lindblad / final_rho on the network's L_full."""

    # L_full's spectral gap here is ~0.027, so convergence to steady state is
    # slow (~exp(-0.027*T)); T_long=500 gives a comfortable margin (err ~1e-5
    # at T=400 already).
    T_long = 500.0

    def test_trace_preserved_along_trajectory(self):
        times, rho_t = propagate_expm(_rho0, _L_full, self.T_long, n_times=25)
        for i, t in enumerate(times):
            tr = np.real(np.trace(rho_t[i]))
            self.assertAlmostEqual(tr, 1.0, places=6,
                msg=f"Trace = {tr:.8f} at t = {t:.3f}")

    def test_hermitian_along_trajectory(self):
        times, rho_t = propagate_expm(_rho0, _L_full, self.T_long, n_times=25)
        for i, t in enumerate(times):
            err = np.max(np.abs(rho_t[i] - rho_t[i].conj().T))
            self.assertLess(err, 1e-8,
                msg=f"Hermiticity error {err:.2e} at t = {t:.3f}")

    def test_positive_semidefinite_along_trajectory(self):
        times, rho_t = propagate_expm(_rho0, _L_full, self.T_long, n_times=25)
        for i, t in enumerate(times):
            min_eig = np.min(np.linalg.eigvalsh(rho_t[i]))
            self.assertGreater(min_eig, -1e-8,
                msg=f"Negative eigenvalue {min_eig:.2e} at t = {t:.3f}")

    def test_converges_to_rank1_steady_state(self):
        """rho(T_long) under L_full must approach the validated rank-1 steady state."""
        rho_T = final_rho(_rho0, _L_full, self.T_long)
        phase = np.angle(_rho_rank1[0, 0]) - np.angle(rho_T[0, 0])
        rho_T_aligned = rho_T * np.exp(-1j * phase)
        err = np.max(np.abs(rho_T_aligned - _rho_rank1))
        self.assertLess(err, 1e-3,
            msg=f"Propagated state did not converge to steady state: err={err:.2e}")

    def test_propagate_expm_matches_propagate_lindblad(self):
        """expm_multiply-based and RK45-based propagators must agree."""
        tspan = np.linspace(0.0, 10.0, 15)
        _, rho_t_expm = propagate_expm(_rho0, _L_full, tspan[-1], n_times=len(tspan))
        t_rk, rho_t_rk = propagate_lindblad(_rho0, _L_full, tspan)
        np.testing.assert_allclose(t_rk, tspan, atol=1e-10)
        err = np.max(np.abs(rho_t_expm - rho_t_rk))
        self.assertLess(err, 1e-6,
            msg=f"Max element error between propagators: {err:.2e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
