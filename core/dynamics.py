"""
core.dynamics — steady-state solving and time propagation.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, expm_multiply
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Steady-state calculation (rank-1 method, single-particle network)
# ---------------------------------------------------------------------------

def build_psihelp_vec(psi_in: np.ndarray, l: int, k: int) -> np.ndarray:
    """
    Vectorise |psihelp><psihelp| in column-major order.

    psihelp places psi_in at encoder sites 1..k; all other sites are zero.
    """
    psihelp        = np.zeros(l, dtype=complex)
    psihelp[1:k+1] = psi_in
    return np.kron(psihelp.conj(), psihelp)


def compute_steady_state(
    psi_in:          np.ndarray,
    L_plain:         sp.csr_matrix,
    encoder_neurons: int,
    latent:          int,
    decoder_neurons: int,
    inter_k:         int   = 0,
    inter_q:         int   = 0,
    tol:             float = 1e-6,
) -> np.ndarray:
    """
    Rank-1 method: solve L_plain . vec(rho_s) = psihelp_vec.

    Returns rho_s normalised to Tr(rho_s) = 1.
    Raises ValueError if the result is not physical within tol.
    """
    k, ik, m, iq, q = encoder_neurons, inter_k, latent, inter_q, decoder_neurons
    l               = 1 + k + ik + m + iq + q
    rhs             = build_psihelp_vec(psi_in, l, k)
    rho_s           = spsolve(L_plain, rhs).reshape(l, l, order='F')

    tr = np.real(np.trace(rho_s))
    if abs(tr) < 1e-14:
        raise ValueError(f"Steady-state trace is near zero ({tr:.3e}); L_plain may be singular.")
    rho_s /= tr

    diag     = np.diag(rho_s)
    max_imag = np.max(np.abs(diag.imag))
    min_real = np.min(diag.real)
    if max_imag > tol:
        raise ValueError(f"Non-physical rho_s: max |Im(diag)| = {max_imag:.3e} > tol={tol}")
    if min_real < -tol:
        raise ValueError(f"Non-physical rho_s: min Re(diag) = {min_real:.3e} < -tol={tol}")

    return rho_s


# ---------------------------------------------------------------------------
# Time propagation
# ---------------------------------------------------------------------------

def propagate_expm(
    rho0: np.ndarray, L: sp.csr_matrix, T: float, n_times: int = 200
) -> tuple:
    """
    rho(t) at n_times evenly-spaced points in [0, T] via expm_multiply.

    Returns (times, rho_t) with rho_t.shape = (n_times, dim, dim).
    """
    dim      = rho0.shape[0]
    rho_vecs = expm_multiply(L, rho0.flatten(order='F'),
                             start=0.0, stop=T, num=n_times, endpoint=True)
    times = np.linspace(0.0, T, n_times)
    rho_t = rho_vecs.T.reshape(dim, dim, n_times, order='F').transpose(2, 0, 1)
    return times, rho_t


def final_rho(rho0: np.ndarray, L: sp.csr_matrix, T: float) -> np.ndarray:
    """rho(T) via a single expm_multiply call (no intermediate time points)."""
    dim      = rho0.shape[0]
    rhoT_vec = expm_multiply(L * T, rho0.flatten(order='F'))
    return rhoT_vec.reshape(dim, dim, order='F')


def propagate_lindblad(
    rho0: np.ndarray, L: sp.csr_matrix, tspan: np.ndarray
) -> tuple:
    """Solve d/dt rho = L rho via RK45. Returns (t, rho_t)."""
    dim = rho0.shape[0]
    sol = solve_ivp(
        lambda t, rv: L @ rv,
        t_span=(tspan[0], tspan[-1]),
        y0=rho0.flatten(order='F'),
        method='RK45',
        t_eval=tspan,
        rtol=1e-10,
        atol=1e-12,
    )
    rho_t = sol.y.reshape(dim, dim, -1, order='F').transpose(2, 0, 1)
    return sol.t, rho_t
