"""
viz.dynamics_plots — coherence and population plots for Lindblad trajectories.

Returns the Figure rather than calling plt.show(), same convention as the
rest of viz/ -- callers/tests control display vs. saving.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from core.observables import coherence_l1


def plot_coherence(times: np.ndarray, rho_t: np.ndarray) -> Figure:
    """Plot C(t)/C(0) on a log-linear scale."""
    coherence      = np.array([coherence_l1(rho_t[k]) for k in range(len(times))])
    coherence_norm = coherence / coherence[0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(times, coherence_norm, color='steelblue')
    ax.axhline(0.01, color='gray', linestyle=':', linewidth=1, label='1% threshold')
    ax.set_xlabel('Time (H units)')
    ax.set_ylabel('C(t) / C(0)  [log scale]')
    ax.set_title('Coherence decay — l1-norm of off-diagonal elements')
    ax.legend()
    fig.tight_layout()
    return fig


def plot_populations(t: np.ndarray, rho_t: np.ndarray, nQ: int) -> Figure:
    """Plot diagonal populations over time for all basis states."""
    dim    = rho_t.shape[1]
    pops   = np.real(np.diagonal(rho_t, axis1=1, axis2=2))
    labels = [f'|{i:0{nQ}b}>' for i in range(dim)]
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, label in enumerate(labels):
        ax.plot(t, pops[:, i], label=label)
    ax.plot(t, pops.sum(axis=1), 'k--', linewidth=1.5, label='Tr(rho)')
    ax.set_xlabel('Time (H units)')
    ax.set_ylabel('Population')
    ax.set_title('Lindblad evolution — diagonal populations')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
