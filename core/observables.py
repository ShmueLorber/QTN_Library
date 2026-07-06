"""
core.observables — measurements on density matrices.
"""

import numpy as np


def coherence_l1(rho: np.ndarray) -> float:
    """l1-norm coherence: sum of |off-diagonal| elements of rho."""
    return float(np.sum(np.abs(rho - np.diag(np.diag(rho)))))


def _sqrtm_psd(A: np.ndarray) -> np.ndarray:
    """Matrix square root of a Hermitian PSD matrix via eigendecomposition."""
    vals, vecs = np.linalg.eigh(A)
    return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.conj().T


def uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """
    Uhlmann mixed-state fidelity  F(rho,sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2.
    """
    sqrt_rho = _sqrtm_psd(rho)
    M        = sqrt_rho @ sigma @ sqrt_rho
    eigvals  = np.maximum(np.real(np.linalg.eigvalsh(M)), 0.0)
    return float(np.sum(np.sqrt(eigvals))) ** 2


def site_population(rho: np.ndarray, site_slice: slice, normalize: bool = False):
    """
    Read out the diagonal population of rho restricted to site_slice.

    Returns (pop, total) where pop is the per-site population array and
    total = sum(pop). If normalize=True, pop is divided by total (returned
    as-is, unnormalised, if total < 1e-15).
    """
    pop   = np.real(np.diag(rho[site_slice, site_slice]))
    total = float(np.sum(pop))
    if normalize and total > 1e-15:
        pop = pop / total
    return pop, total
