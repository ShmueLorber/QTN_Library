"""
Classification on the Overlap3D dataset (port of Overlap3DWaveFunctionGenerator.m),
trained with particle-swarm optimization (training.optimizers.pso_train) instead
of Adam -- the same kind of zeroth-order, population-based search
Classification_matlab_files' PSO reference used (see models/classification.py's
module docstring). Same dataset/topology/model as examples/classification_overlap3d.py,
so the two are directly comparable; run both to see PSO vs. Adam side by side.

Wiring only -- reuses ClassificationModel, pso_train, classification_score_fn,
and the existing dataset/training-curve/confusion-matrix plots as-is.
"""

import numpy as np

from core.hamiltonian import random_H_vec
from data.datasets import generate_overlap3d_dataset
from models.base import Topology
from models.classification import ClassificationModel, classification_score_fn
from training.optimizers import pso_train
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
    [0, 10, -15]
])
q = centers.shape[0]
inputs, targets, labels = generate_overlap3d_dataset(centers, num_states=60, width=0.3, seed=SEED)
inputs_train, targets_train, labels_train, inputs_val, targets_val, labels_val = train_val_split(
    inputs, targets, labels, val_fraction=0.25, seed=SEED,
)

# --- topology (input sites fixed at 3 by the generator; latent kept small: 2-8) --
topo  = Topology(input_sites=3, latent=4, output_sites=q)
model = ClassificationModel(topo, gamma_in=np.ones(3), gamma_out=np.ones(q), gamma_dep=0.0)
H_vec_init = random_H_vec(topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=SEED)

# --- train -------------------------------------------------------------------
# PSO scores every particle's H_vec each iteration (25 particles x 150 iters =
# 3750 full forward solves here), vs. Adam's one H_vec per step -- expect this
# to take a few minutes, not the few seconds classification_overlap3d.py takes.
H_trained, train_hist, checkpoints = pso_train(
    model, H_vec_init, inputs_train, targets_train,
    n_particles=25, n_iters=150, print_every=30,
    seed=SEED,
    inputs_val=inputs_val, targets_val=targets_val,
    score_fn=classification_score_fn,
)

# --- evaluate + visualize ---------------------------------------------------
preds_train = np.array([model.predict_label(H_trained, x) for x in inputs_train])
preds_val   = np.array([model.predict_label(H_trained, x) for x in inputs_val])
train_acc = float(np.mean(preds_train == labels_train))
val_acc   = float(np.mean(preds_val == labels_val))
print(f"\nFinal train accuracy: {train_acc:.3f}   val accuracy: {val_acc:.3f}")

fig_dataset    = plot_overlap3d_dataset(inputs, labels)
fig_curves     = plot_training_curves(train_hist, checkpoints, title='Overlap3D classification (PSO)')
fig_confusions = plot_confusion_matrices(
    {'train': (labels_train, preds_train), 'val': (labels_val, preds_val)}, n_classes=q,
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
