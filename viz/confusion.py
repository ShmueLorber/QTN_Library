"""
viz.confusion — confusion-matrix heatmaps.

Sequential single-hue colormap (never a rainbow) via training.metrics.confusion_matrix;
this module holds no counting logic of its own.
"""

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from training.metrics import confusion_matrix

_SEQUENTIAL_CMAP = 'Blues'


def _draw_confusion(ax, y_true, y_pred, n_classes, class_names, title):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    names = class_names or [str(i) for i in range(n_classes)]

    im = ax.imshow(cm, cmap=_SEQUENTIAL_CMAP)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)

    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                     color='white' if cm[i, j] > thresh else 'black')
    return im


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int,
    class_names: Optional[list] = None, ax=None, title: Optional[str] = None,
) -> Figure:
    """Single confusion-matrix heatmap. Creates its own Figure if ax is not given."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.5, 4))
    else:
        fig = ax.figure
    im = _draw_confusion(ax, y_true, y_pred, n_classes, class_names, title or 'Confusion matrix')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_confusion_matrices(
    named_sets: dict, n_classes: int, class_names: Optional[list] = None,
) -> Figure:
    """One confusion-matrix subplot per named set, e.g. {'train': (y_true, y_pred), 'val': (...)}."""
    n = len(named_sets)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4), squeeze=False)
    axes = axes[0]

    last_im = None
    for ax, (name, (y_true, y_pred)) in zip(axes, named_sets.items()):
        last_im = _draw_confusion(ax, y_true, y_pred, n_classes, class_names, name)
    fig.colorbar(last_im, ax=axes, fraction=0.046 / n, pad=0.04)
    return fig
