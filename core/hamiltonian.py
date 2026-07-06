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
    encoder_neurons: int,
    latent:          int,
    decoder_neurons: int,
    scale:           float    = 0.1,
    seed:            int | None = None,
    inter_k:         int      = 0,
    inter_q:         int      = 0,
) -> np.ndarray:
    """Random n^2 parameter vector, n = k + ik + m + iq + q."""
    if seed is not None:
        np.random.seed(seed)
    n = encoder_neurons + inter_k + latent + inter_q + decoder_neurons
    return np.random.randn(n * n) * scale


def H_from_vec(
    H_vec:           np.ndarray,
    encoder_neurons: int,
    latent:          int,
    decoder_neurons: int,
    inter_k:         int             = 0,
    inter_q:         int             = 0,
    layer_mask:      np.ndarray | None = None,
) -> np.ndarray:
    """
    Build the l x l network Hamiltonian from a flat parameter vector.

    Layer structure: encoder -- inter_k -- latent -- inter_q -- decoder
    Only adjacent-layer connections are allowed; skip connections are blocked.

    When inter_k=0 and inter_q=0, the mask reduces to the original
    (e-e off-diag, e-d, d-d off-diag blocked; e-latent and latent-d allowed).
    """
    k, ik, m, iq, q = encoder_neurons, inter_k, latent, inter_q, decoder_neurons
    n = k + ik + m + iq + q
    l = n + 1
    assert len(H_vec) == n * n, f"H_vec must have length {n*n}, got {len(H_vec)}"

    H_mat = H_vec.reshape(n, n).astype(float).copy()
    Di    = np.diag(H_mat).copy()

    # Block indices
    e_sl  = slice(0,          k)
    ik_sl = slice(k,          k + ik)
    m_sl  = slice(k + ik,     k + ik + m)
    iq_sl = slice(k + ik + m, k + ik + m + iq)
    d_sl  = slice(k + ik + m + iq, n)

    # Always blocked (regardless of intermediate nodes)
    H_mat[e_sl, e_sl] = 0        # no e<->e hops
    H_mat[d_sl, d_sl] = 0        # no d<->d hops
    H_mat[e_sl, d_sl] = 0        # no e<->d shortcut

    # Blocked only when intermediate nodes exist (skip connections)
    if ik > 0:
        H_mat[e_sl,  m_sl]  = 0  # no e<->m shortcut
        H_mat[ik_sl, iq_sl] = 0  # no ik<->iq shortcut
        H_mat[ik_sl, d_sl]  = 0  # no ik<->d shortcut
    if iq > 0:
        H_mat[m_sl, d_sl]   = 0  # no m<->d shortcut
    if ik > 0 and iq > 0:
        H_mat[e_sl, iq_sl]  = 0  # no e<->iq shortcut

    if layer_mask is not None:
        H_mat[~np.asarray(layer_mask, dtype=bool)] = 0

    H_mat  = H_mat * (1.0 - np.eye(n)) + np.diag(Di)  # restore diagonal
    H_mat  = np.triu(H_mat) + np.triu(H_mat, 1).T      # symmetrise

    H_net        = np.zeros((l, l), dtype=complex)
    H_net[1:, 1:] = H_mat
    return H_net
