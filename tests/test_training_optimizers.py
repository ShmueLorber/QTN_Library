import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from models.classification import ClassificationModel, classification_score_fn
from training.optimizers import adam_train, pso_train
from tests.test_training_adjoint import _DummyRatioModel


class TestAdamTrain(unittest.TestCase):
    def test_cost_decreases(self):
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = _DummyRatioModel(
            topo, gamma_in=np.ones(topo.input_sites),
            gamma_out=np.ones(topo.output_sites), gamma_dep=0.03,
        )
        inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]

        H_vec_init = random_H_vec(
            topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=3,
        )

        _, train_hist, _ = adam_train(
            model, H_vec_init, inputs, targets,
            n_steps=100, lr=0.05, print_every=0,
        )

        self.assertLess(train_hist[-1], train_hist[0])


class TestPsoTrain(unittest.TestCase):
    def setUp(self):
        self.topo = Topology(input_sites=2, latent=3, output_sites=2)
        self.model = _DummyRatioModel(
            self.topo, gamma_in=np.ones(self.topo.input_sites),
            gamma_out=np.ones(self.topo.output_sites), gamma_dep=0.03,
        )
        self.inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        self.targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        self.H_vec_init = random_H_vec(
            self.topo.input_sites, self.topo.latent, self.topo.output_sites, scale=0.5, seed=3,
        )

    def test_cost_decreases(self):
        _, train_hist, _ = pso_train(
            self.model, self.H_vec_init, self.inputs, self.targets,
            n_particles=8, n_iters=15, seed=0, print_every=0,
        )
        self.assertLess(train_hist[-1], train_hist[0])

    def test_output_shapes_and_history_length(self):
        H_best, train_hist, checkpoints = pso_train(
            self.model, self.H_vec_init, self.inputs, self.targets,
            n_particles=8, n_iters=10, seed=0, print_every=0,
        )
        self.assertEqual(H_best.shape, self.H_vec_init.shape)
        self.assertEqual(len(train_hist), 10)
        self.assertEqual(checkpoints, [])

    def test_print_every_yields_start_and_end_checkpoints_only(self):
        _, _, checkpoints = pso_train(
            self.model, self.H_vec_init, self.inputs, self.targets,
            n_particles=8, n_iters=10, seed=0, print_every=5,
        )
        self.assertEqual([c.step for c in checkpoints], [0, 10])

    def test_reproducible_with_seed(self):
        H_best_a, hist_a, _ = pso_train(
            self.model, self.H_vec_init, self.inputs, self.targets,
            n_particles=6, n_iters=8, seed=42, print_every=0,
        )
        H_best_b, hist_b, _ = pso_train(
            self.model, self.H_vec_init, self.inputs, self.targets,
            n_particles=6, n_iters=8, seed=42, print_every=0,
        )
        np.testing.assert_allclose(H_best_a, H_best_b)
        np.testing.assert_allclose(hist_a, hist_b)

    def test_score_fn_checkpoints_use_best_position(self):
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = ClassificationModel(topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.0)
        H_vec_init = random_H_vec(topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=1)
        inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]

        _, _, checkpoints = pso_train(
            model, H_vec_init, inputs, targets,
            n_particles=10, n_iters=20, seed=0, print_every=10,
            score_fn=classification_score_fn,
        )
        self.assertEqual(len(checkpoints), 2)
        self.assertLessEqual(checkpoints[-1].train_cost, checkpoints[0].train_cost)
        self.assertGreaterEqual(checkpoints[-1].train_scores['accuracy'], checkpoints[0].train_scores['accuracy'])


if __name__ == '__main__':
    unittest.main()
