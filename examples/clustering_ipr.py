"""
Clustering on the IPR (localization) dataset (port of IPRgenerator.m), using
the IPR-specific clustering cost (port of IPR_QlusteringCost.m).

Two distinct "boundaries" appear here and must not be confused:
  - dataset_boundaries=(b_hi, b_lo): IPRgenerator.m's thresholds on the INPUT
    wavefunction's IPR value, used only to build the labeled dataset (ground
    truth, used here purely for reporting).
  - cost_boundaries=(lo, hi): IPR_QlusteringCost.m's thresholds on the
    network's OWN OUTPUT populations p[0]/p[1] (both in [0, 1]), used inside
    ClusteringModel.cost() itself to derive the soft pseudo-target. Since
    p[0]+p[1] always equals 1, this window MUST be asymmetric (lo+hi != 1) --
    a symmetric window like (0.3, 0.7) makes p[0] and p[1] always land in (or
    out of) range together, so every sample silently gets the same constant
    [0.5, 0.5] target and no real clustering signal ever reaches the cost.

Wiring only -- reuses ClusteringModel, adam_train, clustering_score_fn, and
the existing dataset/training-curve/confusion-matrix plots as-is.
"""

import numpy as np

from core.hamiltonian import random_H_vec
from data.datasets import generate_ipr_dataset
from models.base import Topology
from models.clustering import ClusteringModel, clustering_score_fn
from training.metrics import best_cluster_label_mapping
from training.optimizers import adam_train
from training.splits import train_val_split
from viz.confusion import plot_confusion_matrices
from viz.dataset_plots import plot_ipr_distribution
from viz.training_curves import plot_training_curves

SEED = 0

# --- dataset -----------------------------------------------------------------
k = 5
dataset_boundaries = (3.5, 1.5)   # thresholds on input IPR -- dataset generation only
inputs, _, labels = generate_ipr_dataset(k=k, boundaries=dataset_boundaries, num_states=60, seed=SEED)
inputs_train, labels_train, _, inputs_val, labels_val, _ = train_val_split(
    inputs, labels, labels, val_fraction=0.25, seed=SEED,
)

# --- topology (encoder = k; latent kept small: 2-8) ---------------------------
cost_boundaries = (0.6, 0.9)   # asymmetric thresholds on the model's own output populations
topo  = Topology(encoder_neurons=k, latent=4, decoder_neurons=2)
model = ClusteringModel(topo, gamma_in=np.ones(k), gamma_out=np.ones(2), gamma_dep=0.03,
                         boundaries=cost_boundaries)
H_vec_init = random_H_vec(topo.encoder_neurons, topo.latent, topo.decoder_neurons, scale=0.5, seed=SEED)

# --- train ---------------------------------------------------------------------
H_trained, train_hist, checkpoints = adam_train(
    model, H_vec_init, inputs_train, labels_train,
    n_steps=300, lr=0.05, print_every=20,
    inputs_val=inputs_val, targets_val=labels_val,
    score_fn=clustering_score_fn,
)

# --- evaluate + align cluster indices to true labels for display -------------
preds_train = np.array([model.predict_label(H_trained, x) for x in inputs_train])
preds_val   = np.array([model.predict_label(H_trained, x) for x in inputs_val])
mapping = best_cluster_label_mapping(labels_train, preds_train, 2)
preds_train_aligned = mapping[preds_train]
preds_val_aligned   = mapping[preds_val]

train_scores = clustering_score_fn(model, H_trained, inputs_train, labels_train)
val_scores   = clustering_score_fn(model, H_trained, inputs_val, labels_val)
print(f"\nFinal train Rand-Index: {train_scores['rand_index']:.3f}"
      f"   val Rand-Index: {val_scores['rand_index']:.3f}")

# --- visualize -----------------------------------------------------------------
class_names = ['delocalized', 'localized']
fig_true_labels = plot_ipr_distribution(inputs, labels, class_names=class_names, title='IPR -- true labels')
fig_pred_clusters = plot_ipr_distribution(
    inputs_train + inputs_val, np.concatenate([preds_train_aligned, preds_val_aligned]),
    class_names=class_names, title='IPR -- predicted clusters (Hungarian-aligned)',
)
fig_curves = plot_training_curves(train_hist, checkpoints, title='IPR clustering')
fig_confusions = plot_confusion_matrices(
    {'train': (labels_train, preds_train_aligned), 'val': (labels_val, preds_val_aligned)}, n_classes=2,
    class_names=class_names,
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
