import unittest
import numpy as np

from core.hamiltonian import H_from_vec, random_H_vec
from core.topology import _site_labels, print_H_net

_k, _m, _q = 3, 2, 3
_H_vec = random_H_vec(_k, _m, _q, scale=0.5, seed=42)
_H_net = H_from_vec(_H_vec, _k, _m, _q)


class TestSiteLabels(unittest.TestCase):
    def test_labels_count_and_order(self):
        labels = _site_labels(_k, _m, _q)
        self.assertEqual(labels, ['vac', 'e1', 'e2', 'e3', 'l1', 'l2', 'd1', 'd2', 'd3'])

    def test_labels_with_intermediate_layers(self):
        labels = _site_labels(2, 3, 2, inter_k=1, inter_q=1)
        self.assertEqual(labels, ['vac', 'e1', 'e2', 'ik1', 'l1', 'l2', 'l3', 'iq1', 'd1', 'd2'])


class TestPrintHNet(unittest.TestCase):
    """print_H_net must run without error on real- and complex-valued networks."""

    def test_print_real(self):
        print("\nNetwork Hamiltonian H_net:")
        print_H_net(_H_net, _k, _m, _q)

    def test_print_complex(self):
        H_complex = _H_net.copy()
        H_complex[1, 2] += 0.05j
        H_complex[2, 1] -= 0.05j
        print("\nNetwork Hamiltonian H_net (complex):")
        print_H_net(H_complex, _k, _m, _q)


if __name__ == '__main__':
    unittest.main(verbosity=2)
