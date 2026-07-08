"""
viz.training_curves — cost and score curves for any training.optimizers.adam_train run.

Generic on TrainingCheckpoint.train_scores/val_scores' dict keys, so this works
for any QTNModel's score_fn (classification accuracy/precision/recall today,
whatever a future task's score_fn returns tomorrow) -- no task-specific code.

Returns the Figure rather than calling plt.show(), so callers/tests control
display vs. saving.
"""

from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from training.optimizers import TrainingCheckpoint

_TRAIN_COLOR = '#2a78d6'   # categorical slot 1 (blue)
_VAL_COLOR   = '#1baf7a'   # categorical slot 2 (aqua)


def plot_training_curves(
    train_cost:  list,
    checkpoints: list,
    title:       Optional[str] = None,
) -> Figure:
    """
    Panel 1: train_cost (full resolution) + val cost at checkpoint steps.
    One additional panel per score key present in any checkpoint's
    train_scores/val_scores (e.g. accuracy/precision/recall), train vs val,
    y-axis fixed to [0, 1]. No score panels if no checkpoint carries scores.
    """
    score_keys = []
    for cp in checkpoints:
        for scores in (cp.train_scores, cp.val_scores):
            if scores:
                for k in scores:
                    if k not in score_keys:
                        score_keys.append(k)

    n_panels = 1 + len(score_keys)
    fig, axes = plt.subplots(n_panels, 1, figsize=(8, 3.2 * n_panels), squeeze=False)
    axes = axes[:, 0]

    steps = [cp.step for cp in checkpoints]

    ax = axes[0]
    ax.plot(range(1, len(train_cost) + 1), train_cost, color=_TRAIN_COLOR, linewidth=2, label='train')
    val_steps = [cp.step for cp in checkpoints if cp.val_cost is not None]
    val_costs = [cp.val_cost for cp in checkpoints if cp.val_cost is not None]
    if val_costs:
        ax.plot(val_steps, val_costs, color=_VAL_COLOR, linewidth=2, marker='o', label='val')
    ax.set_xlabel('step')
    ax.set_ylabel('cost')
    ax.set_title('Cost')
    ax.legend()
    ax.grid(True, alpha=0.3)

    for i, key in enumerate(score_keys, start=1):
        ax = axes[i]
        train_vals = [cp.train_scores[key] for cp in checkpoints if cp.train_scores]
        train_steps = [cp.step for cp in checkpoints if cp.train_scores]
        if train_vals:
            ax.plot(train_steps, train_vals, color=_TRAIN_COLOR, linewidth=2, marker='o', label='train')
        val_vals = [cp.val_scores[key] for cp in checkpoints if cp.val_scores]
        val_steps_k = [cp.step for cp in checkpoints if cp.val_scores]
        if val_vals:
            ax.plot(val_steps_k, val_vals, color=_VAL_COLOR, linewidth=2, marker='o', label='val')
        ax.set_xlabel('step')
        ax.set_ylabel(key)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(key.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
