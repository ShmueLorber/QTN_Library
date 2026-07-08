"""
Classification on the IPR (localization) dataset (port of IPRgenerator.m).

Binary classification: delocalized (high inverse-participation-ratio) vs.
localized (low IPR) state vectors of dimension k. Wiring only -- reuses
ClassificationModel, adam_train, classification_score_fn, and the
training-curve/confusion-matrix plots as-is.
"""

import numpy as np

from core.hamiltonian import random_H_vec
from data.datasets import generate_ipr_dataset
from models.base import Topology
from models.classification import ClassificationModel, classification_score_fn
from training.optimizers import adam_train
from training.splits import train_val_split
from viz.confusion import plot_confusion_matrices
from viz.dataset_plots import plot_ipr_distribution
from viz.training_curves import plot_training_curves

SEED = 0

# --- dataset -----------------------------------------------------------------
# k kept small (the reference debug example used k=10; smaller keeps the
# network light per "the method is heavy"). boundaries = (b_hi, b_lo), gap
# between 1.5 and 3.5 out of a max possible IPR of k=5.
k = 5
boundaries = (3.5, 1.5)
inputs, targets, labels = generate_ipr_dataset(k=k, boundaries=boundaries, num_states=60, seed=SEED)
inputs_train, targets_train, labels_train, inputs_val, targets_val, labels_val = train_val_split(
    inputs, targets, labels, val_fraction=0.25, seed=SEED,
)

# --- topology (encoder = k; latent kept small: 2-8) ---------------------------
topo  = Topology(encoder_neurons=k, latent=4, decoder_neurons=2)
model = ClassificationModel(topo, gamma_in=np.ones(k), gamma_out=np.ones(2), gamma_dep=0.03)
H_vec_init = random_H_vec(topo.encoder_neurons, topo.latent, topo.decoder_neurons, scale=0.5, seed=SEED)

# --- train ---------------------------------------------------------------------
H_trained, train_hist, checkpoints = adam_train(
    model, H_vec_init, inputs_train, targets_train,
    n_steps=300, lr=0.05, print_every=20,
    inputs_val=inputs_val, targets_val=targets_val,
    score_fn=classification_score_fn,
)

# --- evaluate + visualize -------------------------------------------------------
preds_train = np.array([model.predict_label(H_trained, x) for x in inputs_train])
preds_val   = np.array([model.predict_label(H_trained, x) for x in inputs_val])
train_acc = float(np.mean(preds_train == labels_train))
val_acc   = float(np.mean(preds_val == labels_val))
print(f"\nFinal train accuracy: {train_acc:.3f}   val accuracy: {val_acc:.3f}")

fig_dataset    = plot_ipr_distribution(inputs, labels, class_names=['delocalized', 'localized'])
fig_curves     = plot_training_curves(train_hist, checkpoints, title='IPR classification')
fig_confusions = plot_confusion_matrices(
    {'train': (labels_train, preds_train), 'val': (labels_val, preds_val)}, n_classes=2,
    class_names=['delocalized', 'localized'],
)

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    plt.show()
