import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from models.clustering import ClusteringModel
from training.consensus import (
    co_association_matrix, consensus_linkage, consensus_clustering, run_repeated_clustering,
)


class TestCoAssociationMatrix(unittest.TestCase):
    def test_identical_runs_give_all_ones_within_cluster(self):
        # 2 runs, both agreeing: samples 0,1 -> cluster 0; samples 2,3 -> cluster 1
        cluster_assignments = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        co_assoc = co_association_matrix(cluster_assignments)
        expected = np.array([
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ], dtype=float)
        np.testing.assert_allclose(co_assoc, expected, atol=1e-12)

    def test_disagreeing_runs_give_fractional_values(self):
        # run 0: [0,0,1,1]; run 1: [0,1,1,0] -- samples (0,1) agree in run 0 only
        cluster_assignments = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
        co_assoc = co_association_matrix(cluster_assignments)
        # pair (0,1): same in run0 (0==0), different in run1 (0 vs 1) -> 0.5
        self.assertAlmostEqual(co_assoc[0, 1], 0.5, places=12)
        # diagonal always 1 (a sample always agrees with itself)
        np.testing.assert_allclose(np.diag(co_assoc), 1.0, atol=1e-12)

    def test_symmetric(self):
        rng = np.random.default_rng(0)
        cluster_assignments = rng.integers(0, 3, size=(10, 5))
        co_assoc = co_association_matrix(cluster_assignments)
        np.testing.assert_allclose(co_assoc, co_assoc.T, atol=1e-12)


class TestConsensusClustering(unittest.TestCase):
    def test_recovers_perfect_agreement(self):
        # 3 runs, all identical, 2 well-separated blocks of true structure
        run = np.array([0, 0, 0, 1, 1, 1])
        cluster_assignments = np.tile(run[:, None], (1, 3))
        consensus = consensus_clustering(cluster_assignments, n_clusters=2)

        # cluster assignment recovered exactly, up to a global relabeling
        self.assertEqual(len(set(consensus[:3])), 1)
        self.assertEqual(len(set(consensus[3:])), 1)
        self.assertNotEqual(consensus[0], consensus[3])

    def test_returns_zero_indexed_labels(self):
        run = np.array([0, 0, 1, 1])
        cluster_assignments = np.tile(run[:, None], (1, 2))
        consensus = consensus_clustering(cluster_assignments, n_clusters=2)
        self.assertEqual(set(np.unique(consensus).tolist()), {0, 1})

    def test_consensus_linkage_matches_manual_shape(self):
        cluster_assignments = np.array([[0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0]])
        Z = consensus_linkage(cluster_assignments)
        n_samples = cluster_assignments.shape[0]
        self.assertEqual(Z.shape, (n_samples - 1, 4))


class TestRunRepeatedClustering(unittest.TestCase):
    def setUp(self):
        self.topo = Topology(input_sites=2, latent=3, output_sites=2)
        self.inputs = [
            np.array([1.0, 0.0]), np.array([0.9, 0.1]),
            np.array([0.0, 1.0]), np.array([0.1, 0.9]),
        ]
        self.labels = np.array([0, 0, 1, 1])

    def _model_factory(self):
        return ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
            diversity_penalty=0.0,
        )

    def _train_fn(self, model, H_vec_init):
        from training.optimizers import adam_train
        return adam_train(model, H_vec_init, self.inputs, self.labels, n_steps=20, lr=0.05, print_every=0)

    def test_output_shapes_and_keys(self):
        seeds = iter(range(10))
        result = run_repeated_clustering(
            model_factory=self._model_factory,
            H_vec_init_factory=lambda: random_H_vec(2, 3, 2, scale=0.5, seed=next(seeds)),
            train_fn=self._train_fn,
            inputs=self.inputs, labels=self.labels, iterations=3, verbose=False,
        )
        for key in (
            'cluster_assignments', 'run_rand_index', 'run_adjusted_rand_index',
            'mean_rand_index', 'mean_adjusted_rand_index',
            'consensus_labels', 'consensus_rand_index', 'consensus_adjusted_rand_index',
        ):
            self.assertIn(key, result)

        self.assertEqual(result['cluster_assignments'].shape, (4, 3))
        self.assertEqual(result['run_rand_index'].shape, (3,))
        self.assertEqual(result['consensus_labels'].shape, (4,))

    def test_mean_matches_manual_average(self):
        seeds = iter(range(10))
        result = run_repeated_clustering(
            model_factory=self._model_factory,
            H_vec_init_factory=lambda: random_H_vec(2, 3, 2, scale=0.5, seed=next(seeds)),
            train_fn=self._train_fn,
            inputs=self.inputs, labels=self.labels, iterations=4, verbose=False,
        )
        self.assertAlmostEqual(result['mean_rand_index'], np.mean(result['run_rand_index']), places=12)
        self.assertAlmostEqual(
            result['mean_adjusted_rand_index'], np.mean(result['run_adjusted_rand_index']), places=12,
        )

    def test_fresh_model_per_run_resets_diversity_ema(self):
        """model_factory must be called fresh each run -- stale EMA state must not leak across runs."""
        call_count = {'n': 0}

        def counting_model_factory():
            call_count['n'] += 1
            return ClusteringModel(
                self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
            )

        seeds = iter(range(10))
        run_repeated_clustering(
            model_factory=counting_model_factory,
            H_vec_init_factory=lambda: random_H_vec(2, 3, 2, scale=0.5, seed=next(seeds)),
            train_fn=self._train_fn,
            inputs=self.inputs, labels=self.labels, iterations=3, verbose=False,
        )
        # +1 for the internal model_factory() call used to read n_clusters up front
        self.assertEqual(call_count['n'], 3 + 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
