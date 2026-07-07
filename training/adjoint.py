"""
training.adjoint — generic adjoint gradient for any QTNModel.

Gradient via adjoint (implicit differentiation) of the rank-1 steady-state
solve L(H) . vec(rho_tilde) = b:

    d vec(rho_tilde) / d H_i = -L^-1 (dL/dH_i) vec(rho_tilde)

Full gradient via one adjoint solve per sample (not one per parameter):
  1. forward solve   : L         . vec(rho_tilde) = b
  2. adjoint solve    : L^dagger . vec(mu)         = -vec(dC/drho_tilde)
  3. Hamiltonian grad : dC/dH = -i [rho_tilde, mu^dagger]
  4. pull dC/dH (l x l) back to dC/dH_vec (flat n^2) through H_from_vec's
     fixed symmetrisation + block mask (mirrors core.hamiltonian.H_from_vec;
     see models.base for why rho_tilde can stand in for rho_s here).

This module knows nothing about what C measures (autoencoding, classification,
clustering, ...) — that all lives in model.encode()/model.cost().
"""

import numpy as np
from scipy.sparse.linalg import spsolve

from core.hamiltonian import H_from_vec
from core.lindblad import build_L_plain
from core.dynamics import build_psihelp_vec
from models.base import QTNModel, Topology


def _pullback_H_grad(G_H: np.ndarray, topo: Topology) -> np.ndarray:
    """
    Pull the l x l gradient matrix back to a flat n^2-vector in H_vec space.

    Adjoint of H_from_vec: mirrors its symmetrisation and block mask.
    Diagonal entries are always free; blocked off-diagonal entries are zeroed.
    """
    k, ik, m, iq = topo.encoder_neurons, topo.inter_k, topo.latent, topo.inter_q
    n    = topo.n
    G_nn = G_H[1:, 1:].real   # n x n; H_vec is real so the gradient is real

    # Adjoint of symmetrisation: upper off-diagonal gets G[i,j] + G[j,i]
    G_off = np.triu(G_nn + G_nn.T, 1)

    # Block indices (mirrors core.hamiltonian.H_from_vec)
    e_sl  = slice(0,          k)
    ik_sl = slice(k,          k + ik)
    m_sl  = slice(k + ik,     k + ik + m)
    iq_sl = slice(k + ik + m, k + ik + m + iq)
    d_sl  = slice(k + ik + m + iq, n)

    # Always blocked
    G_off[e_sl, e_sl] = 0
    G_off[d_sl, d_sl] = 0
    G_off[e_sl, d_sl] = 0

    # Blocked only when intermediate nodes exist
    if ik > 0:
        G_off[e_sl,  m_sl]  = 0
        G_off[ik_sl, iq_sl] = 0
        G_off[ik_sl, d_sl]  = 0
    if iq > 0:
        G_off[m_sl, d_sl]   = 0
    if ik > 0 and iq > 0:
        G_off[e_sl, iq_sl]  = 0

    G_pullback = G_off.copy()
    np.fill_diagonal(G_pullback, np.diag(G_nn))   # diagonal always free
    return G_pullback.flatten()


def batch_cost_and_gradient(
    model:   QTNModel,
    H_vec:   np.ndarray,
    inputs:  list,
    targets: list,
) -> tuple[float, np.ndarray]:
    """
    Mean cost and gradient over a batch, for any QTNModel.

    Builds L once per call, then does one forward + one adjoint spsolve per sample.
    """
    topo             = model.topology()
    k, ik, m, iq, q  = (topo.encoder_neurons, topo.inter_k, topo.latent,
                        topo.inter_q, topo.decoder_neurons)
    l = topo.l

    H_net = H_from_vec(H_vec, topo.encoder_neurons, topo.latent, topo.decoder_neurons, ik, iq)
    L     = build_L_plain(topo.encoder_neurons, topo.latent, topo.decoder_neurons, H_net,
                           model.gamma_in, model.gamma_out, model.gamma_dep, ik, iq)
    L_adj = L.conj().T.tocsr()

    costs, grads = [], []
    for x, target in zip(inputs, targets):
        psi_in    = model.encode(x)
        rhs       = build_psihelp_vec(psi_in, l, k)
        rho_tilde = spsolve(L, rhs).reshape(l, l, order='F')

        value, dC_drho = model.cost(rho_tilde, target)
        costs.append(value)

        r_vec = (-dC_drho).flatten(order='F')
        mu    = spsolve(L_adj, r_vec).reshape(l, l, order='F')
        Mu    = mu.conj().T
        G_H   = -1j * (rho_tilde @ Mu - Mu @ rho_tilde)
        grads.append(_pullback_H_grad(G_H, topo))

    return float(np.mean(costs)), np.mean(grads, axis=0)
