import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')   # headless: no GUI popups during test runs
from matplotlib.figure import Figure

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from models.classification import ClassificationModel, classification_score_fn
from tests.test_models_classification import _make_two_class_toy_dataset
from training.optimizers import adam_train
from viz.confusion import plot_confusion_matrices
from viz.training_curves import plot_training_curves


class TestTrainingVisualization(unittest.TestCase):
    def setUp(self):
        self.topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        self.model = ClassificationModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
        )
        self.H_vec_init = random_H_vec(
            self.topo.encoder_neurons, self.topo.latent, self.topo.decoder_neurons,
            scale=0.5, seed=2,
        )

        inputs, targets, labels = _make_two_class_toy_dataset(n_per_class=12, seed=42)
        # simple 8/4 per-class train/val split
        train_idx = list(range(8)) + list(range(12, 20))
        val_idx   = list(range(8, 12)) + list(range(20, 24))
        self.inputs_train  = [inputs[i]  for i in train_idx]
        self.targets_train = [targets[i] for i in train_idx]
        self.labels_train  = labels[train_idx]
        self.inputs_val    = [inputs[i]  for i in val_idx]
        self.targets_val    = [targets[i] for i in val_idx]
        self.labels_val     = labels[val_idx]

        self.H_vec_trained, self.train_hist, self.checkpoints = adam_train(
            self.model, self.H_vec_init, self.inputs_train, self.targets_train,
            n_steps=150, lr=0.05, print_every=10,
            inputs_val=self.inputs_val, targets_val=self.targets_val,
            score_fn=classification_score_fn,
        )

    def test_training_curves_figure(self):
        fig = plot_training_curves(self.train_hist, self.checkpoints, title='Toy classification run')
        self.assertIsInstance(fig, Figure)
        # 1 cost panel + 3 score panels (accuracy, precision, recall)
        self.assertEqual(len(fig.axes), 4)
        with tempfile.TemporaryDirectory() as tmp:
            fig.savefig(Path(tmp) / 'training_curves.png')

    def test_confusion_matrices_figure(self):
        preds_train = np.array([self.model.predict_label(self.H_vec_trained, x) for x in self.inputs_train])
        preds_val   = np.array([self.model.predict_label(self.H_vec_trained, x) for x in self.inputs_val])

        fig = plot_confusion_matrices(
            {'train': (self.labels_train, preds_train), 'val': (self.labels_val, preds_val)},
            n_classes=2,
        )
        self.assertIsInstance(fig, Figure)
        # 2 confusion-matrix panels + 1 shared colorbar axes
        self.assertEqual(len(fig.axes), 3)
        with tempfile.TemporaryDirectory() as tmp:
            fig.savefig(Path(tmp) / 'confusion_matrices.png')


if __name__ == '__main__':
    unittest.main(verbosity=2)
