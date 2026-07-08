import unittest

import numpy as np

from data.datasets import generate_overlap3d_dataset, generate_ipr_dataset, ipr


class TestOverlap3DDataset(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_exact_sample_count_and_balance(self):
        inputs, targets, labels = generate_overlap3d_dataset(self.centers, num_states=20, width=0.3, seed=1)
        self.assertEqual(len(inputs), 20)
        self.assertEqual(len(targets), 20)
        self.assertEqual(len(labels), 20)
        counts = np.bincount(labels, minlength=3)
        np.testing.assert_array_equal(counts, [7, 7, 6])   # 20 // 3 = 6 rem 2 -> first 2 groups get +1

    def test_inputs_are_unit_vectors(self):
        inputs, _, _ = generate_overlap3d_dataset(self.centers, num_states=15, width=0.5, seed=2)
        for x in inputs:
            self.assertAlmostEqual(np.linalg.norm(x), 1.0, places=12)

    def test_one_hot_targets_match_labels(self):
        _, targets, labels = generate_overlap3d_dataset(self.centers, num_states=12, width=0.3, seed=3)
        for t, l in zip(targets, labels):
            self.assertEqual(int(np.argmax(t)), l)

    def test_width_zero_gives_exact_center_direction(self):
        inputs, _, labels = generate_overlap3d_dataset(self.centers, num_states=9, width=0.0, seed=4)
        for x, l in zip(inputs, labels):
            expected = self.centers[l] / np.linalg.norm(self.centers[l])
            np.testing.assert_allclose(x, expected, atol=1e-12)

    def test_deterministic_with_seed(self):
        a = generate_overlap3d_dataset(self.centers, num_states=10, width=0.4, seed=42)
        b = generate_overlap3d_dataset(self.centers, num_states=10, width=0.4, seed=42)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[2], b[2])


class TestIPRDataset(unittest.TestCase):
    def test_group_iprs_respect_thresholds(self):
        boundaries = (3.5, 1.5)
        inputs, targets, labels = generate_ipr_dataset(k=5, boundaries=boundaries, num_states=20, seed=1)
        self.assertEqual(len(inputs), 20)
        for x, label in zip(inputs, labels):
            value = ipr(np.asarray(x))
            if label == 0:
                self.assertGreaterEqual(value, boundaries[0] - 1e-9)
            else:
                self.assertLessEqual(value, boundaries[1] + 1e-9)

    def test_inputs_are_unit_vectors(self):
        inputs, _, _ = generate_ipr_dataset(k=6, boundaries=(4.0, 2.0), num_states=10, seed=2)
        for x in inputs:
            self.assertAlmostEqual(np.linalg.norm(x), 1.0, places=12)

    def test_edge_case_rows_match_closed_form(self):
        k = 5
        inputs, _, labels = generate_ipr_dataset(k=k, boundaries=(3.5, 1.5), num_states=10, seed=3)

        uniform = np.sqrt(np.full(k, 1.0 / k))
        np.testing.assert_allclose(inputs[0], uniform, atol=1e-12)
        self.assertEqual(labels[0], 0)

        near_uniform = np.zeros(k)
        near_uniform[1:] = np.sqrt(1.0 / (k - 1))
        np.testing.assert_allclose(inputs[1], near_uniform, atol=1e-12)
        self.assertEqual(labels[1], 0)

        one_hot = np.zeros(k)
        one_hot[0] = 1.0
        np.testing.assert_allclose(inputs[-1], one_hot, atol=1e-12)
        self.assertEqual(labels[-1], 1)

    def test_one_hot_targets_match_labels(self):
        _, targets, labels = generate_ipr_dataset(k=5, boundaries=(3.5, 1.5), num_states=12, seed=4)
        for t, l in zip(targets, labels):
            self.assertEqual(int(np.argmax(t)), l)

    def test_unreachable_threshold_raises(self):
        # IPR can never exceed k=5, so this floor is unreachable regardless of attempts.
        with self.assertRaises(RuntimeError):
            generate_ipr_dataset(k=5, boundaries=(5.5, 1.5), num_states=2, seed=5, max_attempts=20)


if __name__ == '__main__':
    unittest.main(verbosity=2)
