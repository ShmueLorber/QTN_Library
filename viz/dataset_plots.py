"""
viz.dataset_plots — sanity-check plots for raw datasets, before spending a
training run on them.
"""

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from data.datasets import ipr

# Fixed categorical hue order -- never cycled/reassigned by filter or class count.
_CATEGORICAL = ['#2a78d6', '#1baf7a', '#eda100', '#008300',
                '#4a3aa7', '#e34948', '#e87ba4', '#eb6834']


def _labels_for(labels: np.ndarray, class_names: Optional[list]) -> list:
    n_classes = int(np.max(labels)) + 1
    return class_names or [str(i) for i in range(n_classes)]


def plot_overlap3d_dataset(
    inputs: list, labels: np.ndarray, class_names: Optional[list] = None,
    title: str = 'Overlap3D dataset',
) -> Figure:
    """3D scatter of unit-sphere samples, one categorical color per class."""
    labels = np.asarray(labels)
    names  = _labels_for(labels, class_names)
    pts    = np.array(inputs)

    fig = plt.figure(figsize=(6, 6))
    ax  = fig.add_subplot(projection='3d')
    for c, name in enumerate(names):
        mask = labels == c
        ax.scatter(pts[mask, 0], pts[mask, 1], pts[mask, 2],
                    color=_CATEGORICAL[c % len(_CATEGORICAL)], label=name, s=30)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_ipr_distribution(
    inputs: list, labels: np.ndarray, class_names: Optional[list] = None,
    title: str = 'IPR distribution by class',
) -> Figure:
    """Histogram of IPR values per class -- shows the separation gap."""
    labels = np.asarray(labels)
    names  = _labels_for(labels, class_names)
    iprs   = np.array([ipr(np.asarray(x)) for x in inputs])

    fig, ax = plt.subplots(figsize=(7, 4))
    for c, name in enumerate(names):
        mask = labels == c
        ax.hist(iprs[mask], bins=15, alpha=0.7, color=_CATEGORICAL[c % len(_CATEGORICAL)], label=name)
    ax.set_xlabel('IPR')
    ax.set_ylabel('count')
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig
