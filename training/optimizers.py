"""
training.optimizers — generic Adam optimizer, parameterised by a QTNModel.

No task-specific code: everything about what's being optimised lives in the
QTNModel instance (encode/cost); this module only walks H_vec downhill.
score_fn (optional) is likewise supplied by the caller -- e.g.
models.classification.classification_score_fn -- so this module never imports
anything task-specific.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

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
