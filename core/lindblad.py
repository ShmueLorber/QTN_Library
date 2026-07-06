"""
core.lindblad — Lindblad superoperator construction for the single-particle
layered-site-chain network.

dissipator() is the shared vectorised-Lindblad kernel used by build_L_plain
and friends.
"""

import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Shared Lindblad superoperator kernel
# ---------------------------------------------------------------------------

def dissipator(V: sp.csr_matrix) -> sp.csr_matrix:
    """
    Vectorised Lindblad dissipator D(V)[rho] = V rho V dagger - 1/2{V dagger V, rho}.

    Column-major vec convention: vec(A rho B) = kron(B^T, A) vec(rho).
    """
    d   = V.shape[0]
    Id  = sp.eye(d, format='csr', dtype=complex)
    VdV = V.conj().T @ V
    return (  sp.kron(V.conj(), V,    format='csr')
            - 0.5 * sp.kron(Id,   VdV, format='csr')
            - 0.5 * sp.kron(VdV.T, Id, format='csr'))


# ---------------------------------------------------------------------------
# Single-particle network Lindblad operators
# ---------------------------------------------------------------------------

def _site_proj(i: int, j: int, l: int) -> sp.csr_matrix:
    """Sparse l x l rank-1 matrix |i><j|."""
    return sp.csr_matrix(([1.0 + 0j], ([i], [j])), shape=(l, l), dtype=complex)


def build_input_dissipators(l: int, k: int, gamma_in: np.ndarray) -> sp.csr_matrix:
    """
    Lin2: anti-commutator part only of the input dissipators.

    Acts on encoder sites 1..k only.  Keeps L_plain non-singular.
    """
    Id       = sp.eye(l, format='csr', dtype=complex)
    P00      = _site_proj(0, 0, l)
    anticomm = -0.5 * (sp.kron(Id, P00,  format='csr')
                     + sp.kron(P00.T, Id, format='csr'))
    return (float(np.mean(gamma_in)) * anticomm).tocsr()


def build_output_dissipators(
    l: int, k: int, ik: int, latent: int, iq: int, q: int,
    gamma_out: np.ndarray,
) -> sp.csr_matrix:
    """L_sink: full D(|0><site|) for each of the q decoder sites."""
    L_sink = sp.csr_matrix((l ** 2, l ** 2), dtype=complex)
    for j in range(q):
        site   = 1 + k + ik + latent + iq + j
        V      = np.sqrt(gamma_out[j]) * _site_proj(0, site, l)
        L_sink += dissipator(V)
    return L_sink.tocsr()


def build_network_dephasing(l: int, gamma_dep: float) -> sp.csr_matrix:
    """Ldep: full D(|j><j|) for j = 1..l-1 (vacuum excluded)."""
    Ldep = sp.csr_matrix((l ** 2, l ** 2), dtype=complex)
    for j in range(1, l):
        V    = np.sqrt(gamma_dep) * _site_proj(j, j, l)
        Ldep += dissipator(V)
    return Ldep.tocsr()


def build_L_plain(
    encoder_neurons: int,
    latent:          int,
    decoder_neurons: int,
    H_net:           np.ndarray,
    gamma_in:        np.ndarray,
    gamma_out:       np.ndarray,
    gamma_dep:       float,
    inter_k:         int = 0,
    inter_q:         int = 0,
) -> sp.csr_matrix:
    """
    Assemble L_plain = Lham + Lin2 + Ldep + L_sink.

    inter_k / inter_q : number of intermediate encoder / decoder sites.
    Defaults to 0 (original k-m-q layout).
    """
    k, ik, m, iq, q = encoder_neurons, inter_k, latent, inter_q, decoder_neurons
    l  = 1 + k + ik + m + iq + q
    H  = sp.csr_matrix(H_net, dtype=complex)
    Id = sp.eye(l, format='csr', dtype=complex)
    Lham   = -1j * (sp.kron(Id, H, format='csr') - sp.kron(H.T, Id, format='csr'))
    Lin2   = build_input_dissipators(l, k, gamma_in)
    Ldep   = build_network_dephasing(l, gamma_dep)
    L_sink = build_output_dissipators(l, k, ik, m, iq, q, gamma_out)
    return (Lham + Lin2 + Ldep + L_sink).tocsr()
