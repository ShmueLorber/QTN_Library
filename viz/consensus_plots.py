"""
viz.consensus_plots — dendrogram and co-association heatmap visualizations
for training.consensus.

Port of Qlustering_matlab_files/ConsensusClustering.m's dendrogram plot, plus
a co-association matrix heatmap (standard consensus-clustering diagnostic --
not in the MATLAB reference, added here since a clean block-diagonal pattern
is the most direct visual check that the consensus is meaningful rather than
noise).
"""

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram

_SEQUENTIAL_CMAP = 'Blues'


def plot_dendrogram(Z, title: Optional[str] = None) -> Figure:
    """Z: a scipy linkage matrix, e.g. training.consensus.consensus_linkage(...)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    dendrogram(Z, ax=ax)
    ax.set_xlabel('Data point index')
    ax.set_ylabel('Distance (1 - co-association)')
    ax.set_title(title or 'Consensus clustering dendrogram (UPGMA)')
    fig.tight_layout()
    return fig


def plot_co_association_heatmap(
    co_assoc: np.ndarray, order: Optional[np.ndarray] = None, title: Optional[str] = None,
) -> Figure:
    """
    Heatmap of the (n_samples, n_samples) co-association matrix -- entry
    (i, j) is the fraction of runs in which samples i and j landed in the
    same cluster, e.g. training.consensus.co_association_matrix(...). A
    confident, well-separated consensus shows up as clean near-1.0 blocks
    along the diagonal and near-0.0 elsewhere; a hazy or striped matrix means
    the individual runs disagree a lot and the consensus is on shaky ground.

    order: optional (n_samples,) index array to reorder both rows and
    columns before plotting -- pass e.g. np.argsort(consensus_labels) to
    group same-cluster samples together so the block structure lines up
    visually with the diagonal (without it, matching samples can be
    scattered across the matrix even when the consensus is confident).
    """
    if order is not None:
        co_assoc = co_assoc[np.ix_(order, order)]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(co_assoc, cmap=_SEQUENTIAL_CMAP, vmin=0.0, vmax=1.0)
    axis_label = 'Sample index' + (' (reordered by cluster)' if order is not None else '')
    ax.set_xlabel(axis_label)
    ax.set_ylabel(axis_label)
    ax.set_title(title or 'Co-association matrix')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='fraction of runs co-clustered')
    fig.tight_layout()
    return fig
