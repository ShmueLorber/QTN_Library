"""
training.optimizers — generic Adam optimizer, parameterised by a QTNModel.

No task-specific code: everything about what's being optimised lives in the
QTNModel instance (encode/cost); this module only walks H_vec downhill.
"""

import numpy as np

from models.base import QTNModel
from training.adjoint import batch_cost_and_gradient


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
) -> tuple[np.ndarray, list, list]:
    """
    Adam optimizer over H_vec for any QTNModel.

    Returns (H_vec_optimised, train_history, val_history).
    val_history is populated every print_every steps if a validation set is given.
    """
    H_vec         = H_vec_init.copy()
    m1            = np.zeros_like(H_vec)
    m2            = np.zeros_like(H_vec)
    train_history = []
    val_history   = []
    has_val       = inputs_val is not None

    for t in range(1, n_steps + 1):
        cost, grad = batch_cost_and_gradient(model, H_vec, inputs, targets)
        train_history.append(cost)

        m1 = beta1 * m1 + (1 - beta1) * grad
        m2 = beta2 * m2 + (1 - beta2) * grad ** 2
        m1_hat = m1 / (1 - beta1 ** t)
        m2_hat = m2 / (1 - beta2 ** t)
        H_vec -= lr * m1_hat / (np.sqrt(m2_hat) + eps)

        if print_every and t % print_every == 0:
            if has_val:
                val_cost, _ = batch_cost_and_gradient(model, H_vec, inputs_val, targets_val)
                val_history.append(val_cost)
                print(f"  step {t:4d}  train = {cost:.6f}  val = {val_cost:.6f}")
            else:
                print(f"  step {t:4d}  cost = {cost:.6f}")

    return H_vec, train_history, val_history
