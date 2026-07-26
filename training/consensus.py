"""
training.consensus — consensus clustering: run clustering repeatedly with
independent random initializations, then combine the runs via hierarchical
clustering of their co-association ("consensus") matrix.

Port of Qlustering_matlab_files/ConsensusClustering.m (co-association matrix
-> average-linkage/UPGMA hierarchical clustering -> cut into q clusters) and
the repeated-run driver loop in Qlustering_example (1).m.
"""

from typing import Callable, Optional

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from models.clustering import ClusteringModel
from training.metrics import rand_index, adjusted_rand_index


def co_association_matrix(cluster_assignments: np.ndarray) -> np.ndarray:
    """
    cluster_assignments: (n_samples, n_runs) int cluster labels, one column
    per independent run. Returns the (n_samples, n_samples) co-association
    matrix: entry (i, j) = fraction of runs in which samples i and j share
    the same predicted cluster label. Matches
    Qlustering_matlab_files/ConsensusClustering.m's step 1 (also
    consensus_matrix.m's normalized co-occurrence sum).
    """
    cluster_assignments = np.asarray(cluster_assignments)
    n_runs = cluster_assignments.shape[1]
    co_assoc = np.zeros((cluster_assignments.shape[0],) * 2)
    for run in range(n_runs):
        labels = cluster_assignments[:, run]
        co_assoc += (labels[:, None] == labels[None, :])
    return co_assoc / n_runs


def consensus_linkage(cluster_assignments: np.ndarray, method: str = 'average') -> np.ndarray:
    """
    scipy linkage matrix Z from 1 - co_association_matrix(cluster_assignments),
    for hierarchical clustering (default 'average' = UPGMA, matching
    ConsensusClustering.m) or for plotting a dendrogram (viz.consensus_plots).
    """
    dist_mat = 1.0 - co_association_matrix(cluster_assignments)
    np.fill_diagonal(dist_mat, 0.0)   # numerical safety: exact 0 on the diagonal
    dist_vec = squareform(dist_mat, checks=False)
    return linkage(dist_vec, method=method)


def consensus_clustering(
    cluster_assignments: np.ndarray, n_clusters: int, method: str = 'average',
) -> np.ndarray:
    """
    Port of ConsensusClustering.m: average-linkage (UPGMA) hierarchical
    clustering of the co-association matrix, cut into n_clusters clusters.

    Returns a 0-indexed (n_samples,) array of final consensus cluster
    assignments (MATLAB's cluster() is 1-indexed; re-based here to match this
    library's 0-indexed label convention everywhere else).
    """
    Z = consensus_linkage(cluster_assignments, method=method)
    clusters = fcluster(Z, t=n_clusters, criterion='maxclust')
    return clusters - 1


def run_repeated_clustering(
    model_factory: Callable[[], ClusteringModel],
    H_vec_init_factory: Callable[[], np.ndarray],
    train_fn: Callable[[ClusteringModel, np.ndarray], tuple],
    inputs: list,
    labels: np.ndarray,
    iterations: int = 10,
    method: str = 'average',
    verbose: bool = True,
) -> dict:
    """
    Runs `iterations` independent clustering trainings -- a fresh model
    (model_factory()) and fresh random H_vec_init (H_vec_init_factory()) each
    time, trained via train_fn(model, H_vec_init) -> (H_vec_trained, ...) --
    then combines the runs with consensus_clustering. Port of the
    consensus-clustering loop in Qlustering_example (1).m.

    model_factory must return a FRESH ClusteringModel instance per call:
    ClusteringModel carries a stateful occupancy EMA (see
    models/clustering.py) that must not leak between independent runs.

    train_fn is a thin closure the caller writes to pin down inputs/targets/
    hyperparameters for whichever underlying trainer they want, e.g.:
        lambda model, H0: adam_train(model, H0, inputs, labels, n_steps=200, print_every=0)
        lambda model, H0: qlustering_search_train(model, H0, inputs, n_iterations=60)

    `labels` are ground-truth integer labels, used only for RI/ARI reporting
    (never inside any cost function) -- exactly as in Qlustering's `tags`.

    Returns a dict:
        cluster_assignments           (n_samples, iterations) per-run predictions
        run_rand_index                (iterations,) per-run RI vs `labels`
        run_adjusted_rand_index       (iterations,) per-run ARI vs `labels`
        mean_rand_index               float
        mean_adjusted_rand_index      float
        consensus_labels              (n_samples,) final consensus assignment
        consensus_rand_index          float
        consensus_adjusted_rand_index float
    """
    labels = np.asarray(labels)
    n_samples = len(inputs)
    n_clusters = model_factory().topology().output_sites

    cluster_assignments = np.zeros((n_samples, iterations), dtype=int)
    run_ri, run_ari = [], []

    for run in range(iterations):
        model = model_factory()
        H_vec_init = H_vec_init_factory()
        H_trained = train_fn(model, H_vec_init)[0]

        preds = np.array([model.predict_label(H_trained, x) for x in inputs])
        cluster_assignments[:, run] = preds
        ri, ari = rand_index(labels, preds), adjusted_rand_index(labels, preds)
        run_ri.append(ri)
        run_ari.append(ari)
        if verbose:
            print(f"  run {run + 1:3d}/{iterations}  rand_index={ri:.3f}  adjusted_rand_index={ari:.3f}")

    consensus_labels = consensus_clustering(cluster_assignments, n_clusters, method=method)
    consensus_ri  = rand_index(labels, consensus_labels)
    consensus_ari = adjusted_rand_index(labels, consensus_labels)
    if verbose:
        print(f"  mean rand_index={np.mean(run_ri):.3f}  mean adjusted_rand_index={np.mean(run_ari):.3f}")
        print(f"  consensus rand_index={consensus_ri:.3f}  consensus adjusted_rand_index={consensus_ari:.3f}")

    return {
        'cluster_assignments':           cluster_assignments,
        'run_rand_index':                np.array(run_ri),
        'run_adjusted_rand_index':       np.array(run_ari),
        'mean_rand_index':               float(np.mean(run_ri)),
        'mean_adjusted_rand_index':      float(np.mean(run_ari)),
        'consensus_labels':              consensus_labels,
        'consensus_rand_index':          consensus_ri,
        'consensus_adjusted_rand_index': consensus_ari,
    }
