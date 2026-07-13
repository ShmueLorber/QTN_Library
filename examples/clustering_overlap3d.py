"""
Clustering on the Overlap3D dataset (port of Overlap3DWaveFunctionGenerator.m),
using the general (hard-argmax) clustering cost (port of QlusteringCost.m).

Unsupervised: ClusteringModel's cost derives its own pseudo-target from the
model's current output populations, never touching the true group labels.
Labels are only threaded through adam_train/clustering_score_fn for reporting
(Rand-Index/adjusted Rand-Index/purity) and used afterward for the dataset/
confusion-matrix plots. Wiring only -- reuses ClusteringModel, adam_train,
clustering_score_fn, and the existing dataset/training-curve/confusion-matrix
plots as-is.
"""

import numpy as np

from core.hamiltonian import random_H_vec
from data.datasets import generate_overlap3d_dataset
from models.base import Topology
from models.clustering import ClusteringModel, clustering_score_fn
from training.metrics import best_cluster_label_mapping
from training.optimizers import adam_train
from training.splits import train_val_split
from viz.confusion import plot_confusion_matrices
from viz.dataset_plots import plot_overlap3d_dataset
from viz.training_curves import plot_training_curves

SEED = 0

# --- dataset ---------------------------------------------------------------
centers = np.array([
    [0, 10, 0],
    [10, 0, 0],
    [0, 0, 10],
    [-15, 15, 15],
    [0, 10, -15],
])
q = centers.shape[0]
inputs, _, labels = generate_overlap3d_dataset(centers, num_states=60, width=0.3, seed=SEED)
inputs_train, labels_train, _, inputs_val, labels_val, _ = train_val_split(
    inputs, labels, labels, val_fraction=0.25, seed=SEED,
)

# --- topology (encoder fixed at 3 by the generator; latent kept small: 2-8) --
topo  = Topology(encoder_neurons=3, latent=4, decoder_neurons=q)
model = ClusteringModel(topo, gamma_in=np.ones(3), gamma_out=np.ones(q), gamma_dep=0.03)
H_vec_init = random_H_vec(topo.encoder_neurons, topo.latent, topo.decoder_neurons, scale=0.5, seed=SEED)

# --- train -------------------------------------------------------------------
H_trained, train_hist, checkpoints = adam_train(
    model, H_vec_init, inputs_train, labels_train,
    n_steps=300, lr=0.05, print_every=20,
    inputs_val=inputs_val, targets_val=labels_val,
    score_fn=clustering_score_fn,
)

# --- evaluate + align cluster indices to true labels for display -------------
preds_train = np.array([model.predict_label(H_trained, x) for x in inputs_train])
preds_val   = np.array([model.predict_label(H_trained, x) for x in inputs_val])
mapping = best_cluster_label_mapping(labels_train, preds_train, q)
preds_train_aligned = mapping[preds_train]
preds_val_aligned   = mapping[preds_val]

train_scores = clustering_score_fn(model, H_trained, inputs_train, labels_train)
val_scores   = clustering_score_fn(model, H_trained, inputs_val, labels_val)
print(f"\nFinal train Rand-Index: {train_scores['rand_index']:.3f}"
      f"   val Rand-Index: {val_scores['rand_index']:.3f}")

# --- visualize ---------------------------------------------------------------
fig_true_labels = plot_overlap3d_dataset(inputs, labels, title='Overlap3D -- true labels')
fig_pred_clusters = plot_overlap3d_dataset(
    inputs_train + inputs_val, np.concatenate([preds_train_aligned, preds_val_aligned]),
    title='Overlap3D -- predicted clusters (Hungarian-aligned)',
)
fig_curves = plot_training_curves(train_hist, checkpoints, title='Overlap3D clustering')
fig_confusions = plot_confusion_matrices(
    {'train': (labels_train, preds_train_aligned), 'val': (labels_val, preds_val_aligned)}, n_classes=q,
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
