import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from models.clustering import ClusteringModel
from training.qlustering_search import qlustering_search_train


class TestQlusteringSearch(unittest.TestCase):
    """
    Port of Qlustering_matlab_files/QlusteringFunction.m: a zeroth-order
    search alternative to adam_train for ClusteringModel's general cost,
    kept available for anyone who wants the literal MATLAB training
    algorithm (min-group-size rejection) rather than the diversity-penalty
    heuristic that models/clustering.py now defaults to for Adam.
    """

    def setUp(self):
        self.topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=3)
        # diversity_penalty=0.0: the search optimizer is a from-scratch
        # alternative to the Adam collapse-avoidance mechanism, not meant to
        # be combined with it.
        self.model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
            diversity_penalty=0.0,
        )
        self.inputs = [
            np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]),
            np.array([-1.0, 1.0]), np.array([1.0, -1.0]), np.array([-1.0, -1.0]),
        ]
        self.H_vec_init = random_H_vec(
            self.topo.encoder_neurons, self.topo.latent, self.topo.decoder_neurons, scale=0.5, seed=0,
        )

    def test_never_leaves_a_cluster_empty(self):
        H_best, cost_hist, occupancy_hist = qlustering_search_train(
            self.model, self.H_vec_init, self.inputs,
            n_iterations=10, num_particles=6, seed=1,
        )
        for occ in occupancy_hist:
            self.assertGreaterEqual(occ.min(), 1, msg=f"empty cluster in occupancy {occ}")

    def test_cost_history_is_non_increasing(self):
        _, cost_hist, _ = qlustering_search_train(
            self.model, self.H_vec_init, self.inputs,
            n_iterations=10, num_particles=6, seed=1,
        )
        for c_prev, c_next in zip(cost_hist, cost_hist[1:]):
            self.assertLessEqual(c_next, c_prev + 1e-12)

    def test_returns_valid_h_vec_shape(self):
        H_best, _, _ = qlustering_search_train(
            self.model, self.H_vec_init, self.inputs,
            n_iterations=3, num_particles=4, seed=1,
        )
        self.assertEqual(H_best.shape, self.H_vec_init.shape)


if __name__ == '__main__':
    unittest.main(verbosity=2)
