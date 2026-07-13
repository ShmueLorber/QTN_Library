import unittest

import numpy as np

from training.metrics import (
    rand_index, adjusted_rand_index, cluster_purity, best_cluster_label_mapping,
)


class TestClusteringMetrics(unittest.TestCase):
    def setUp(self):
        self.y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

    def test_perfect_match_gives_one(self):
        y_pred = self.y_true.copy()
        self.assertAlmostEqual(rand_index(self.y_true, y_pred), 1.0, places=12)
        self.assertAlmostEqual(adjusted_rand_index(self.y_true, y_pred), 1.0, places=12)
        self.assertAlmostEqual(cluster_purity(self.y_true, y_pred, 3), 1.0, places=12)

    def test_permutation_invariant(self):
        """Relabeling clusters (0->2, 1->0, 2->1) must not change RI/ARI/purity."""
        perm = {0: 2, 1: 0, 2: 1}
        y_pred = np.array([perm[c] for c in self.y_true])

        self.assertAlmostEqual(rand_index(self.y_true, y_pred), 1.0, places=12)
        self.assertAlmostEqual(adjusted_rand_index(self.y_true, y_pred), 1.0, places=12)
        self.assertAlmostEqual(cluster_purity(self.y_true, y_pred, 3), 1.0, places=12)

    def test_best_cluster_label_mapping_recovers_permutation(self):
        perm = {0: 2, 1: 0, 2: 1}
        y_pred = np.array([perm[c] for c in self.y_true])

        mapping = best_cluster_label_mapping(self.y_true, y_pred, 3)
        aligned = mapping[y_pred]
        np.testing.assert_array_equal(aligned, self.y_true)

    def test_worse_than_perfect_scores_lower(self):
        y_pred_bad = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])   # every cluster mixes all 3 true labels
        self.assertLess(rand_index(self.y_true, y_pred_bad), 1.0)
        self.assertLess(adjusted_rand_index(self.y_true, y_pred_bad), 1.0)
        self.assertLess(cluster_purity(self.y_true, y_pred_bad, 3), 1.0)

    def test_rand_index_bounded_in_unit_interval(self):
        rng = np.random.default_rng(0)
        y_pred = rng.integers(0, 3, size=9)
        ri = rand_index(self.y_true, y_pred)
        self.assertGreaterEqual(ri, 0.0)
        self.assertLessEqual(ri, 1.0)

    def test_single_sample_edge_case(self):
        # total_pairs == 0 -- both metrics should return the "perfect" convention (1.0)
        self.assertEqual(rand_index([0], [0]), 1.0)
        self.assertEqual(adjusted_rand_index([0], [0]), 1.0)

    def test_purity_with_empty_cluster(self):
        # cluster index 2 never predicted -- must not raise, and count only occupied clusters
        y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1])
        purity = cluster_purity(self.y_true, y_pred, n_clusters=3)
        # cluster 0: 3 samples, all true label 0 -> 3 correct
        # cluster 1: 6 samples, true labels [1,1,1,2,2,2] -> majority (1) count = 3
        self.assertAlmostEqual(purity, (3 + 3) / 9, places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
