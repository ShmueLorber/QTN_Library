import unittest

import numpy as np

from data.encodings import amplitude_encode


class TestAmplitudeEncode(unittest.TestCase):
    def test_normalizes_to_unit_vector(self):
        x = amplitude_encode(np.array([3.0, 4.0, 0.0]))
        self.assertAlmostEqual(np.linalg.norm(x), 1.0, places=12)
        np.testing.assert_allclose(x, [0.6, 0.8, 0.0], atol=1e-12)

    def test_no_feature_indices_keeps_all_columns(self):
        x = amplitude_encode(np.array([1.0, 2.0, 2.0, 4.0]))
        self.assertEqual(len(x), 4)

    def test_feature_indices_selects_and_reorders_subset(self):
        x = amplitude_encode(np.array([1.0, 5.0, 3.0, 4.0]), feature_indices=(0, 2, 3))
        expected = np.array([1.0, 3.0, 4.0])
        expected = expected / np.linalg.norm(expected)
        np.testing.assert_allclose(x, expected, atol=1e-12)

    def test_batched_input_normalizes_each_row_independently(self):
        X = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
        Y = amplitude_encode(X)
        self.assertEqual(Y.shape, X.shape)
        np.testing.assert_allclose(np.linalg.norm(Y, axis=1), [1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(Y[0], [0.6, 0.8, 0.0], atol=1e-12)
        np.testing.assert_allclose(Y[1], [0.0, 0.0, 1.0], atol=1e-12)

    def test_batched_input_with_feature_indices(self):
        X = np.array([[1.0, 99.0, 3.0, 4.0], [2.0, 99.0, 0.0, 0.0]])
        Y = amplitude_encode(X, feature_indices=(0, 2, 3))
        self.assertEqual(Y.shape, (2, 3))
        np.testing.assert_allclose(Y[1], [1.0, 0.0, 0.0], atol=1e-12)

    def test_direction_preserved(self):
        x_raw = np.array([-1.0, 2.0, -2.0])
        x = amplitude_encode(x_raw)
        ratios = x / x_raw
        np.testing.assert_allclose(ratios, ratios[0], atol=1e-12)
        self.assertGreater(ratios[0], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
