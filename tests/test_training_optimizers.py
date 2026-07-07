import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from training.optimizers import adam_train
from tests.test_training_adjoint import _DummyRatioModel


class TestAdamTrain(unittest.TestCase):
    def test_cost_decreases(self):
        topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        model = _DummyRatioModel(
            topo, gamma_in=np.ones(topo.encoder_neurons),
            gamma_out=np.ones(topo.decoder_neurons), gamma_dep=0.03,
        )
        inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]

        H_vec_init = random_H_vec(
            topo.encoder_neurons, topo.latent, topo.decoder_neurons, scale=0.5, seed=3,
        )

        _, train_hist, _ = adam_train(
            model, H_vec_init, inputs, targets,
            n_steps=100, lr=0.05, print_every=0,
        )

        self.assertLess(train_hist[-1], train_hist[0])


if __name__ == '__main__':
    unittest.main()
