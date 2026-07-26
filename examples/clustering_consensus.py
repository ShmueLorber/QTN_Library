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
from training.consensus import run_repeated_clustering, consensus_linkage, co_association_matrix
from training.metrics import best_cluster_label_mapping
from training.optimizers import adam_train
from viz.confusion import plot_confusion_matrices
from viz.consensus_plots import plot_dendrogram, plot_co_association_heatmap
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
# latent=4 (not 2): each run still only partially collapses onto 3-4 of the 5
# output sites even with the diversity-penalty anti-collapse mechanism, but
# *which* sites get merged varies run to run -- that's what consensus needs to
# average out. latent=2 starves the network enough that runs collapse onto the
# same sites too consistently, and consensus barely beats the mean run (verified:
# latent=2 -> mean RI 0.84 / consensus RI 0.84; latent=4 -> mean RI 0.87 / consensus RI 0.99).
topo = Topology(input_sites=3, latent=4, output_sites=q)


def model_factory():
    # a FRESH model per run: ClusteringModel carries a stateful occupancy EMA
    # (diversity-penalty anti-collapse mechanism) that must not leak across runs.
    return ClusteringModel(topo, gamma_in=np.ones(3), gamma_out=np.ones(q), gamma_dep=0.0)


_seed_counter = iter(range(SEED, SEED + 10_000))


def H_vec_init_factory():
    return random_H_vec(topo.input_sites, topo.latent, topo.output_sites,
                         scale=0.5, seed=next(_seed_counter))


def train_fn(model, H_vec_init):
    return adam_train(model, H_vec_init, inputs, labels, n_steps=300, lr=0.05, print_every=0)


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
    consensus_linkage(result['cluster_assignments']),
    title=f"Consensus dendrogram ({ITERATIONS} runs)",
)
fig_confusion = plot_confusion_matrices(
    {'consensus': (labels, consensus_aligned)}, n_classes=q,
)

# reordered by consensus cluster so agreement shows up as diagonal blocks
co_assoc = co_association_matrix(result['cluster_assignments'])
order = np.argsort(consensus_aligned)
fig_heatmap = plot_co_association_heatmap(
    co_assoc, order=order, title=f"Co-association matrix ({ITERATIONS} runs, reordered by consensus cluster)",
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
