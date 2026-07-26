"""
training.qlustering_search — experimental port of
Qlustering_matlab_files/QlusteringFunction.m's search-based optimizer.

This is NOT the shared adjoint/Adam training path (training/adjoint.py,
training/optimizers.py) -- it exists specifically to test whether the
general (hard-argmax) clustering cost's collapse-to-one-cluster failure mode
(see models/clustering.py) is avoided when trained the way the MATLAB
reference actually trains it: a stochastic single-coordinate hill-climbing
search over H_vec that REJECTS any candidate leaving an output-site cluster empty
(min(GroupSize) < min_group), rather than unconstrained gradient descent.

Zeroth-order (no adjoint gradient needed): each iteration proposes
num_particles random single-coordinate perturbations of the current best
H_vec, keeps the best one that both improves cost and satisfies the
min-group-size constraint, matching QlusteringFunction.m's GlobalBest/particle
update loop (minus the RI-based early stop, which needs external labels not
available to a genuinely unsupervised run).
"""

import numpy as np

from core.dynamics import compute_steady_state
from core.hamiltonian import H_from_vec
from core.lindblad import build_L_plain
from core.observables import site_population
from models.base import Topology, output_slice


def _free_position_mask(topo: Topology) -> np.ndarray:
    """
    Boolean (n, n) mask of H_vec positions that survive H_from_vec's block
    masking and are not mirrored duplicates (upper triangle only, matching
    H_from_vec's triu(H_mat) + triu(H_mat, 1).T symmetrisation). Mutating
    only these positions mirrors QlusteringFunction.m's restriction to the
    Hamiltonian's actually-meaningful (nonzero-capable) entries.
    """
    k, ik, m, iq = topo.input_sites, topo.inter_input, topo.latent, topo.inter_output
    n = topo.n
    mask = np.ones((n, n), dtype=bool)

    in_sl  = slice(0, k)
    mid_in_sl = slice(k, k + ik)
    m_sl  = slice(k + ik, k + ik + m)
    mid_out_sl = slice(k + ik + m, k + ik + m + iq)
    out_sl  = slice(k + ik + m + iq, n)

    mask[in_sl, in_sl] = False
    mask[out_sl, out_sl] = False
    mask[in_sl, out_sl] = False
    mask[out_sl, in_sl] = False
    if ik > 0:
        mask[in_sl, m_sl] = False;   mask[m_sl, in_sl] = False
        mask[mid_in_sl, mid_out_sl] = False; mask[mid_out_sl, mid_in_sl] = False
        mask[mid_in_sl, out_sl] = False;  mask[out_sl, mid_in_sl] = False
    if iq > 0:
        mask[m_sl, out_sl] = False;   mask[out_sl, m_sl] = False
    if ik > 0 and iq > 0:
        mask[in_sl, mid_out_sl] = False; mask[mid_out_sl, in_sl] = False

    return mask & np.triu(np.ones((n, n), dtype=bool))


def _cost_and_predictions(model, H_vec: np.ndarray, inputs: list) -> tuple:
    """
    Forward-only (no adjoint) mean cost and per-sample predicted cluster,
    building H_net/L once and reusing across the batch -- much cheaper than
    training.adjoint.batch_cost_and_gradient for a zeroth-order search that
    never needs a gradient.
    """
    topo = model.topology()
    H_net = H_from_vec(H_vec, topo.input_sites, topo.latent, topo.output_sites,
                        topo.inter_input, topo.inter_output)
    L = build_L_plain(topo.input_sites, topo.latent, topo.output_sites, H_net,
                       model.gamma_in, model.gamma_out, model.gamma_dep, topo.inter_input, topo.inter_output)
    out_sl = output_slice(topo)

    costs, preds = [], []
    for x in inputs:
        rho_s = compute_steady_state(model.encode(x), L, topo.input_sites, topo.latent,
                                      topo.output_sites, topo.inter_input, topo.inter_output)
        value, _ = model.cost(rho_s, None)
        costs.append(value)
        pop, _ = site_population(rho_s, out_sl, normalize=True)
        preds.append(int(np.argmax(pop)))

    return float(np.mean(costs)), np.array(preds)


def qlustering_search_train(
    model, H_vec_init: np.ndarray, inputs: list,
    n_iterations: int = 60, num_particles: int = 20,
    H_min: float = -5.0, H_max: float = 5.0,
    min_group: int = None, seed: int = None,
) -> tuple:
    """
    Port of QlusteringFunction.m. Returns (H_vec_best, cost_history, occupancy_history).

    min_group: reject any candidate H_vec whose smallest output-site cluster
    occupancy count falls below this. Defaults to max(1, initial occupancy
    minimum) -- i.e. never let training make cluster imbalance worse than
    the untrained starting point, and never let a cluster go fully empty.
    """
    rng = np.random.default_rng(seed)
    topo = model.topology()
    free_idx = np.flatnonzero(_free_position_mask(topo).reshape(-1))

    # QlusteringFunction.m regenerates a random initial H until every output-site
    # cluster has at least one member, rather than searching from whatever
    # occupancy the caller's H_vec_init happens to produce.
    best_H = H_vec_init.copy()
    best_cost, best_preds = _cost_and_predictions(model, best_H, inputs)
    best_occ = np.bincount(best_preds, minlength=topo.output_sites)
    while best_occ.min() == 0:
        best_H = rng.uniform(H_min, H_max, size=H_vec_init.shape)
        best_cost, best_preds = _cost_and_predictions(model, best_H, inputs)
        best_occ = np.bincount(best_preds, minlength=topo.output_sites)

    if min_group is None:
        min_group = max(1, int(best_occ.min()))

    cost_history = [best_cost]
    occupancy_history = [best_occ.copy()]

    for _ in range(n_iterations):
        idx = free_idx[rng.integers(len(free_idx))]
        candidates = []
        for _ in range(num_particles):
            H_try = best_H.copy()
            H_try[idx] = rng.uniform(H_min, H_max)
            cost, preds = _cost_and_predictions(model, H_try, inputs)
            occ = np.bincount(preds, minlength=topo.output_sites)
            candidates.append((cost, occ, H_try))

        valid = [c for c in candidates if c[1].min() >= min_group]
        if valid:
            cand_cost, cand_occ, cand_H = min(valid, key=lambda c: c[0])
            if cand_cost < best_cost:
                best_H, best_cost, best_occ = cand_H, cand_cost, cand_occ

        cost_history.append(best_cost)
        occupancy_history.append(best_occ.copy())

    return best_H, cost_history, occupancy_history
