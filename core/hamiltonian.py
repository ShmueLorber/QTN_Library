"""
core.hamiltonian — single-particle layered-site-chain network Hamiltonian.

H_from_vec / random_H_vec build the network Hamiltonian
(l = 1 + k + ik + m + iq + q) from a flat parameter vector, for
gradient-based optimization.
"""

import numpy as np
import scipy.sparse as sp


def kron_all(ops: list) -> sp.csr_matrix:
    """Kronecker product of a list of sparse operators (left to right)."""
    A = ops[0]
    for i in range(1, len(ops)):
        A = sp.kron(A, ops[i], format='csr')
    return A


# ---------------------------------------------------------------------------
# Single-particle network Hamiltonian (trainable)
# ---------------------------------------------------------------------------

def random_H_vec(
    input_sites:  int,
    latent:       int,
    output_sites: int,
    scale:        float      = 0.1,
    seed:         int | None = None,
    inter_input:  int        = 0,
    inter_output: int        = 0,
) -> np.ndarray:
    """Random n^2 parameter vector, n = k + ik + m + iq + q."""
    if seed is not None:
        np.random.seed(seed)
    n = input_sites + inter_input + latent + inter_output + output_sites
    return np.random.randn(n * n) * scale


def H_from_vec(
    H_vec:        np.ndarray,
    input_sites:  int,
    latent:       int,
    output_sites: int,
    inter_input:  int               = 0,
    inter_output: int               = 0,
    layer_mask:   np.ndarray | None = None,
) -> np.ndarray:
    """
    Build the l x l network Hamiltonian from a flat parameter vector.

    Layer structure: input -- inter_input -- latent -- inter_output -- output
    Only adjacent-layer connections are allowed; skip connections are blocked.

    When inter_input=0 and inter_output=0, the mask reduces to the original
    (in-in off-diag, in-out, out-out off-diag blocked; in-latent and latent-out allowed).
    """
    k, ik, m, iq, q = input_sites, inter_input, latent, inter_output, output_sites
    n = k + ik + m + iq + q
    l = n + 1
    assert len(H_vec) == n * n, f"H_vec must have length {n*n}, got {len(H_vec)}"

    H_mat = H_vec.reshape(n, n).astype(float).copy()
    Di    = np.diag(H_mat).copy()

    # Block indices
    in_sl      = slice(0,              k)
    mid_in_sl  = slice(k,              k + ik)
    m_sl       = slice(k + ik,         k + ik + m)
    mid_out_sl = slice(k + ik + m,     k + ik + m + iq)
    out_sl     = slice(k + ik + m + iq, n)

    # Always blocked (regardless of intermediate nodes)
    H_mat[in_sl, in_sl]   = 0  # no in<->in hops
    H_mat[out_sl, out_sl] = 0  # no out<->out hops
    H_mat[in_sl, out_sl]  = 0  # no in<->out shortcut

    # Blocked only when intermediate nodes exist (skip connections)
    if ik > 0:
        H_mat[in_sl, m_sl]            = 0  # no in<->latent shortcut
        H_mat[mid_in_sl, mid_out_sl]  = 0  # no intermediate-in<->intermediate-out shortcut
        H_mat[mid_in_sl, out_sl]      = 0  # no intermediate-in<->out shortcut
    if iq > 0:
        H_mat[m_sl, out_sl]           = 0  # no latent<->out shortcut
    if ik > 0 and iq > 0:
        H_mat[in_sl, mid_out_sl]      = 0  # no in<->intermediate-out shortcut

    if layer_mask is not None:
        H_mat[~np.asarray(layer_mask, dtype=bool)] = 0

    H_mat  = H_mat * (1.0 - np.eye(n)) + np.diag(Di)  # restore diagonal
    H_mat  = np.triu(H_mat) + np.triu(H_mat, 1).T      # symmetrise

    H_net        = np.zeros((l, l), dtype=complex)
    H_net[1:, 1:] = H_mat
    return H_net
