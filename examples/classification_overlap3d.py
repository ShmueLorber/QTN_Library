"""
Classification on the Overlap3D dataset (port of Overlap3DWaveFunctionGenerator.m).

q classes of points on the unit 2-sphere, clustered around q directions with
a width interpolation parameter. Wiring only -- reuses ClassificationModel,
adam_train, classification_score_fn, and the training-curve/confusion-matrix
plots as-is.
"""

import numpy as np

from core.hamiltonian import random_H_vec
from data.datasets import generate_overlap3d_dataset
from models.base import Topology
from models.classification import ClassificationModel, classification_score_fn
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
    [0, 10, -15]
])
q = centers.shape[0]
inputs, targets, labels = generate_overlap3d_dataset(centers, num_states=60, width=0.3, seed=SEED)
inputs_train, targets_train, labels_train, inputs_val, targets_val, labels_val = train_val_split(
    inputs, targets, labels, val_fraction=0.25, seed=SEED,
)

# --- topology (encoder fixed at 3 by the generator; latent kept small: 2-8) --
topo  = Topology(encoder_neurons=3, latent=4, decoder_neurons=q)
model = ClassificationModel(topo, gamma_in=np.ones(3), gamma_out=np.ones(q), gamma_dep=0.03)
H_vec_init = random_H_vec(topo.encoder_neurons, topo.latent, topo.decoder_neurons, scale=0.5, seed=SEED)

# --- train -------------------------------------------------------------------
H_trained, train_hist, checkpoints = adam_train(
    model, H_vec_init, inputs_train, targets_train,
    n_steps=300, lr=0.05, print_every=20,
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
fig_curves     = plot_training_curves(train_hist, checkpoints, title='Overlap3D classification')
fig_confusions = plot_confusion_matrices(
    {'train': (labels_train, preds_train), 'val': (labels_val, preds_val)}, n_classes=q,
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
