"""
viz.consensus_plots — dendrogram visualization for training.consensus.

Port of Qlustering_matlab_files/ConsensusClustering.m's dendrogram plot.
"""

from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram


def plot_dendrogram(Z, title: Optional[str] = None) -> Figure:
    """Z: a scipy linkage matrix, e.g. training.consensus.consensus_linkage(...)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    dendrogram(Z, ax=ax)
    ax.set_xlabel('Data point index')
    ax.set_ylabel('Distance (1 - co-association)')
    ax.set_title(title or 'Consensus clustering dendrogram (UPGMA)')
    fig.tight_layout()
    return fig
