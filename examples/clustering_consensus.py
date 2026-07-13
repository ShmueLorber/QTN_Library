"""
Consensus clustering on the Overlap3D dataset -- port of the consensus loop
in Qlustering_matlab_files/Qlustering_example (1).m: run clustering
`iterations` times with independent random initializations, track each run's
Rand-Index/adjusted Rand-Index against the true labels, then combine all
runs via training.consensus.consensus_clustering (average-linkage/UPGMA
hierarchical clustering of the co-association matrix, port of
ConsensusClustering.m).

Uses ClusteringModel's general cost with its default diversity-penalty
anti-collapse mechanism (adam_train) as the per-run trainer -- swap
`train_fn` for training.qlustering_search.qlustering_search_train to instead
match the MATLAB reference's literal search-based optimizer.
"""

import numpy as np

from core.hamiltonian import random_H_vec
from data.datasets import generate_overlap3d_dataset
from models.base import Topology
from models.clustering import ClusteringModel
from training.consensus import run_repeated_clustering, consensus_linkage
from training.metrics import best_cluster_label_mapping
from training.optimizers import adam_train
from viz.confusion import plot_confusion_matrices
from viz.consensus_plots import plot_dendrogram
from viz.dataset_plots import plot_overlap3d_dataset

SEED = 0
ITERATIONS = 10   # "Qluster 10 times for evaluation and consensus clustering"

# --- dataset -------------------------------------------------------------------
centers = np.array([
    [0, 10, 0],
    [10, 0, 0],
    [0, 0, 10],
    [-15, 15, 15],
    [0, 10, -15],
])
q = centers.shape[0]
inputs, _, labels = generate_overlap3d_dataset(centers, num_states=60, width=0.1, seed=SEED)

# --- topology + per-run trainer --------------------------------------------------
topo = Topology(encoder_neurons=3, latent=2, decoder_neurons=q)


def model_factory():
    # a FRESH model per run: ClusteringModel carries a stateful occupancy EMA
    # (diversity-penalty anti-collapse mechanism) that must not leak across runs.
    return ClusteringModel(topo, gamma_in=np.ones(3), gamma_out=np.ones(q), gamma_dep=0.03)


_seed_counter = iter(range(SEED, SEED + 10_000))


def H_vec_init_factory():
    return random_H_vec(topo.encoder_neurons, topo.latent, topo.decoder_neurons,
                         scale=0.5, seed=next(_seed_counter))


def train_fn(model, H_vec_init):
    return adam_train(model, H_vec_init, inputs, labels, n_steps=200, lr=0.05, print_every=0)


# --- run the ensemble + consensus clustering ------------------------------------
print(f"Running {ITERATIONS} independent clustering trainings...")
result = run_repeated_clustering(
    model_factory=model_factory, H_vec_init_factory=H_vec_init_factory, train_fn=train_fn,
    inputs=inputs, labels=labels, iterations=ITERATIONS,
)

# --- align consensus assignment to true labels for display ---------------------
mapping = best_cluster_label_mapping(labels, result['consensus_labels'], q)
consensus_aligned = mapping[result['consensus_labels']]

# --- visualize -------------------------------------------------------------------
fig_true_labels = plot_overlap3d_dataset(inputs, labels, title='Overlap3D -- true labels')
fig_consensus = plot_overlap3d_dataset(
    inputs, consensus_aligned, title=f"Overlap3D -- consensus of {ITERATIONS} runs (Hungarian-aligned)",
)
fig_dendrogram = plot_dendrogram(
    consensus_linkage(result['classification_mat']),
    title=f"Consensus dendrogram ({ITERATIONS} runs)",
)
fig_confusion = plot_confusion_matrices(
    {'consensus': (labels, consensus_aligned)}, n_classes=q,
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
