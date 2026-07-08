"""
training.splits — train/val split utility, task-agnostic.
"""

import numpy as np


def train_val_split(inputs: list, targets: list, labels: np.ndarray, val_fraction: float = 0.2, seed: int = None):
    """
    Shuffle and split (inputs, targets, labels) into train/val subsets.

    Returns (inputs_train, targets_train, labels_train, inputs_val, targets_val, labels_val).
    """
    n = len(inputs)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    labels = np.asarray(labels)
    return (
        [inputs[i]  for i in train_idx], [targets[i] for i in train_idx], labels[train_idx],
        [inputs[i]  for i in val_idx],   [targets[i] for i in val_idx],   labels[val_idx],
    )
