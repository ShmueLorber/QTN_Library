import unittest

import numpy as np

from training.splits import train_val_split


class TestTrainValSplit(unittest.TestCase):
    def setUp(self):
        self.inputs  = [np.array([float(i), float(i)]) for i in range(20)]
        self.targets = [np.eye(2)[i % 2] for i in range(20)]
        self.labels  = np.array([i % 2 for i in range(20)])

    def test_sizes(self):
        it, tt, lt, iv, tv, lv = train_val_split(self.inputs, self.targets, self.labels, val_fraction=0.25, seed=0)
        self.assertEqual(len(iv), 5)
        self.assertEqual(len(it), 15)
        self.assertEqual(len(tt), 15)
        self.assertEqual(len(tv), 5)
        self.assertEqual(len(lt), 15)
        self.assertEqual(len(lv), 5)

    def test_no_overlap_and_full_coverage(self):
        it, _, _, iv, _, _ = train_val_split(self.inputs, self.targets, self.labels, val_fraction=0.3, seed=1)
        train_vals = {x[0] for x in it}
        val_vals   = {x[0] for x in iv}
        self.assertEqual(len(train_vals & val_vals), 0)
        self.assertEqual(train_vals | val_vals, set(range(20)))

    def test_deterministic_with_seed(self):
        a = train_val_split(self.inputs, self.targets, self.labels, val_fraction=0.2, seed=7)
        b = train_val_split(self.inputs, self.targets, self.labels, val_fraction=0.2, seed=7)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[3], b[3])

    def test_labels_align_with_inputs(self):
        it, tt, lt, iv, tv, lv = train_val_split(self.inputs, self.targets, self.labels, val_fraction=0.2, seed=3)
        for x, label in zip(it, lt):
            self.assertEqual(int(x[0]) % 2, label)
        for x, label in zip(iv, lv):
            self.assertEqual(int(x[0]) % 2, label)


if __name__ == '__main__':
    unittest.main(verbosity=2)
