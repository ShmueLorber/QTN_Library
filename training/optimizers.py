"""
training.optimizers — generic optimizers over H_vec, parameterised by a QTNModel.

No task-specific code: everything about what's being optimised lives in the
QTNModel instance (encode/cost); this module only walks/searches H_vec.
score_fn (optional) is likewise supplied by the caller -- e.g.
models.classification.classification_score_fn -- so this module never imports
anything task-specific.

Two optimizers live here:
  - adam_train: first-order, gradient-based (training/adjoint.py).
  - pso_train:  zeroth-order, population-based (pyswarms' GlobalBestPSO) --
    the same kind of search Classification_matlab_files' PSO reference used
    (see models/classification.py's module docstring), for parity/comparison
    against adam_train. (training/qlustering_search.py has a third, clustering-
    specific zeroth-order search -- a from-scratch hill-climb with a
    cluster-occupancy constraint that doesn't generalise to pso_train's
    population search.)
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from pyswarms.single import GlobalBestPSO

from core.dynamics import compute_steady_state
from core.hamiltonian import H_from_vec
from core.lindblad import build_L_plain
from models.base import QTNModel
from training.adjoint import batch_cost_and_gradient


@dataclass
class TrainingCheckpoint:
    step:         int
    train_cost:   float
    val_cost:     Optional[float]
    train_scores: Optional[dict]
    val_scores:   Optional[dict]


def _make_checkpoint(
    step, model, H_vec, cost, inputs, targets, inputs_val, targets_val, score_fn, has_val,
) -> TrainingCheckpoint:
    val_cost     = None
    train_scores = score_fn(model, H_vec, inputs, targets) if score_fn else None
    val_scores   = None

    msg = f"  step {step:4d}  train = {cost:.6f}"
    if has_val:
        val_cost, _ = batch_cost_and_gradient(model, H_vec, inputs_val, targets_val)
        msg += f"  val = {val_cost:.6f}"
        if score_fn:
            val_scores = score_fn(model, H_vec, inputs_val, targets_val)
    if train_scores is not None:
        msg += "  " + " ".join(f"train_{k}={v:.3f}" for k, v in train_scores.items())
    if val_scores is not None:
        msg += "  " + " ".join(f"val_{k}={v:.3f}" for k, v in val_scores.items())
    print(msg)

    return TrainingCheckpoint(
        step=step, train_cost=cost, val_cost=val_cost,
        train_scores=train_scores, val_scores=val_scores,
    )


def adam_train(
    model:       QTNModel,
    H_vec_init:  np.ndarray,
    inputs:      list,
    targets:     list,
    n_steps:     int   = 500,
    lr:          float = 1e-2,
    beta1:       float = 0.9,
    beta2:       float = 0.999,
    eps:         float = 1e-8,
    print_every: int   = 50,
    inputs_val:  list  = None,
    targets_val: list  = None,
    score_fn:    Optional[Callable[[QTNModel, np.ndarray, list, list], dict]] = None,
) -> tuple[np.ndarray, list, list]:
    """
    Adam optimizer over H_vec for any QTNModel.

    Returns (H_vec_optimised, train_history, checkpoints).
    train_history is the per-step cost (full resolution).
    checkpoints is a list of TrainingCheckpoint, captured at step 0 (before any
    update, so plots show the untrained starting point) and then every
    print_every steps: train/val cost, plus train/val score_fn(...) output when
    score_fn is given (None otherwise).
    """
    H_vec         = H_vec_init.copy()
    m1            = np.zeros_like(H_vec)
    m2            = np.zeros_like(H_vec)
    train_history = []
    checkpoints   = []
    has_val       = inputs_val is not None

    if print_every:
        cost0, _ = batch_cost_and_gradient(model, H_vec, inputs, targets)
        checkpoints.append(_make_checkpoint(
            0, model, H_vec, cost0, inputs, targets, inputs_val, targets_val, score_fn, has_val,
        ))

    for t in range(1, n_steps + 1):
        cost, grad = batch_cost_and_gradient(model, H_vec, inputs, targets)
        train_history.append(cost)

        m1 = beta1 * m1 + (1 - beta1) * grad
        m2 = beta2 * m2 + (1 - beta2) * grad ** 2
        m1_hat = m1 / (1 - beta1 ** t)
        m2_hat = m2 / (1 - beta2 ** t)
        H_vec -= lr * m1_hat / (np.sqrt(m2_hat) + eps)

        if print_every and t % print_every == 0:
            checkpoints.append(_make_checkpoint(
                t, model, H_vec, cost, inputs, targets, inputs_val, targets_val, score_fn, has_val,
            ))

    return H_vec, train_history, checkpoints


def _batch_cost_forward_only(model: QTNModel, H_vec: np.ndarray, inputs: list, targets: list) -> float:
    """
    Mean cost only (no gradient) for a single H_vec -- the zeroth-order
    counterpart of training.adjoint.batch_cost_and_gradient. Builds H_net/L
    once and reuses it across the batch, same as
    training.qlustering_search._cost_and_predictions; a gradient would be
    wasted work for pso_train's per-particle objective.
    """
    topo  = model.topology()
    H_net = H_from_vec(H_vec, topo.input_sites, topo.latent, topo.output_sites,
                        topo.inter_input, topo.inter_output)
    L     = build_L_plain(topo.input_sites, topo.latent, topo.output_sites, H_net,
                           model.gamma_in, model.gamma_out, model.gamma_dep,
                           topo.inter_input, topo.inter_output)
    costs = []
    for x, target in zip(inputs, targets):
        rho_s = compute_steady_state(model.encode(x), L, topo.input_sites, topo.latent,
                                      topo.output_sites, topo.inter_input, topo.inter_output)
        value, _ = model.cost(rho_s, target)
        costs.append(value)
    return float(np.mean(costs))


def pso_train(
    model:       QTNModel,
    H_vec_init:  np.ndarray,
    inputs:      list,
    targets:     list,
    n_particles: int   = 30,
    n_iters:     int   = 200,
    H_min:       float = -5.0,
    H_max:       float = 5.0,
    options:     Optional[dict] = None,
    seed:        Optional[int]  = None,
    print_every: int   = 50,
    inputs_val:  list  = None,
    targets_val: list  = None,
    score_fn:    Optional[Callable[[QTNModel, np.ndarray, list, list], dict]] = None,
) -> tuple[np.ndarray, list, list]:
    """
    Particle-swarm optimizer over H_vec for any QTNModel, via pyswarms'
    GlobalBestPSO -- a drop-in alternative to adam_train with the same
    (H_vec_optimised, train_history, checkpoints) contract, so
    viz.training_curves.plot_training_curves works on either's output.

    Zeroth-order: each of n_particles is a full candidate H_vec, scored by
    _batch_cost_forward_only (forward steady-state solve + model.cost(),
    no adjoint gradient) -- the same per-candidate physics evaluation
    training.qlustering_search.py's hill-climbing search uses, just driven
    by pyswarms' particle-swarm update rule (options: c1/c2/w, default
    {'c1': 0.5, 'c2': 0.3, 'w': 0.9}) instead of a from-scratch one. This is
    the same kind of search Classification_matlab_files' PSO reference used
    for classification training (see models/classification.py's module
    docstring) -- adam_train replaced it there; pso_train exists for
    parity/comparison, not as the recommended default.

    The swarm is initialised uniformly in [H_min, H_max]^len(H_vec_init),
    except particle 0 which is seeded at H_vec_init.

    train_history is pyswarms' own per-iteration global-best cost (dense,
    one point per iteration, from optimizer.cost_history). checkpoints only
    has two entries -- step 0 (at H_vec_init) and step n_iters (at the best
    position found) -- since pyswarms doesn't expose an intermediate
    best-position history without an extra, redundant objective evaluation
    per checkpoint; set print_every=0 to skip both and just get the swarm's
    own progress bar (verbose pyswarms logging) instead.

    NOTE: if model is a ClusteringModel with diversity_penalty > 0, its
    cost() mutates a running occupancy EMA as a side effect (see
    models/clustering.py's module docstring). PSO evaluates many particles'
    H_vecs per iteration in swarm order, which makes that state trajectory
    meaningless (the same reason finite-difference gradient checks require
    diversity_penalty=0.0). Use diversity_penalty=0.0, or a
    ClassificationModel (which has no such state), with pso_train.

    seed seeds numpy's legacy global RNG (both the swarm's initial positions
    and pyswarms' own internal velocity-update randomness use it -- pyswarms
    predates the np.random.default_rng Generator API used elsewhere in this
    library).
    """
    if options is None:
        options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    if seed is not None:
        np.random.seed(seed)

    dim = len(H_vec_init)
    lb  = np.full(dim, H_min)
    ub  = np.full(dim, H_max)

    init_pos    = np.random.uniform(H_min, H_max, size=(n_particles, dim))
    init_pos[0] = H_vec_init

    def objective(X: np.ndarray) -> np.ndarray:
        return np.array([_batch_cost_forward_only(model, H_vec, inputs, targets) for H_vec in X])

    has_val     = inputs_val is not None
    checkpoints = []
    if print_every:
        cost0, _ = batch_cost_and_gradient(model, H_vec_init, inputs, targets)
        checkpoints.append(_make_checkpoint(
            0, model, H_vec_init, cost0, inputs, targets, inputs_val, targets_val, score_fn, has_val,
        ))

    optimizer = GlobalBestPSO(
        n_particles=n_particles, dimensions=dim, options=options,
        bounds=(lb, ub), init_pos=init_pos,
    )
    best_cost, best_pos = optimizer.optimize(objective, iters=n_iters, verbose=False)

    if print_every:
        checkpoints.append(_make_checkpoint(
            n_iters, model, best_pos, float(best_cost),
            inputs, targets, inputs_val, targets_val, score_fn, has_val,
        ))

    return best_pos, list(optimizer.cost_history), checkpoints
