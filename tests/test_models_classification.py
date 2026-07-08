import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from models.classification import ClassificationModel
from training.adjoint import batch_cost_and_gradient
from training.metrics import accuracy_precision_recall
from training.optimizers import adam_train


class TestEncode(unittest.TestCase):
    def setUp(self):
        topo = Topology(encoder_neurons=3, latent=2, decoder_neurons=2)
        self.model = ClassificationModel(
            topo, gamma_in=np.ones(3), gamma_out=np.ones(2), gamma_dep=0.03,
        )

    def test_encode_normalizes(self):
        for x in ([3.0, 4.0, 0.0], [-1.0, 2.0, -2.0], [1.0, 1.0, 1.0]):
            psi = self.model.encode(np.array(x))
            self.assertAlmostEqual(np.linalg.norm(psi), 1.0, places=12)
            # direction preserved: psi is a positive scalar multiple of x
            x_arr = np.array(x)
            ratios = psi[x_arr != 0] / x_arr[x_arr != 0]
            np.testing.assert_allclose(ratios, ratios[0], atol=1e-12)
            self.assertGreater(ratios[0], 0.0)


def _make_two_class_toy_dataset(n_per_class: int = 10, angle_noise: float = 0.15, seed: int = 42):
    """
    Two noisy classes in the 2D encoder-site space: samples clustered around
    0 and pi/2 radians (i.e. near [1,0] and [0,1]) with Gaussian angle noise.

    Returns (inputs, targets, labels): targets are one-hot, labels are plain
    ints -- shared by TestClassificationAbility and tests/test_viz_training.py.
    """
    rng = np.random.default_rng(seed)

    def make_samples(center_angle, label, n):
        angles = center_angle + rng.normal(0.0, angle_noise, size=n)
        xs     = [np.array([np.cos(a), np.sin(a)]) for a in angles]
        return xs, [np.eye(2)[label]] * n, [label] * n

    xs0, t0, y0 = make_samples(0.0,       0, n_per_class)
    xs1, t1, y1 = make_samples(np.pi / 2, 1, n_per_class)
    return xs0 + xs1, t0 + t1, np.array(y0 + y1)


class TestCostAnalytic(unittest.TestCase):
    def setUp(self):
        self.topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        self.model = ClassificationModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
        )
        self.l = self.topo.l
        self.d_start = self.topo.n - self.topo.decoder_neurons + 1

    def _rho_with_decoder_pop(self, pop_values):
        rho = np.zeros((self.l, self.l), dtype=complex)
        for j, v in enumerate(pop_values):
            rho[self.d_start + j, self.d_start + j] = v
        return rho

    def test_cost_zero_at_perfect_prediction(self):
        target = np.array([1.0, 0.0])
        rho = self._rho_with_decoder_pop(target)
        value, grad = self.model.cost(rho, target)
        self.assertAlmostEqual(value, 0.0, places=12)
        np.testing.assert_allclose(np.diag(grad).real[self.d_start:self.d_start + 2], 0.0, atol=1e-12)

    def test_cost_matches_manual_value(self):
        target = np.array([1.0, 0.0])
        rho = self._rho_with_decoder_pop([0.3, 0.7])   # p = [0.3, 0.7], total = 1.0
        value, _ = self.model.cost(rho, target)
        expected = (0.3 - 1.0) ** 2 + (0.7 - 0.0) ** 2
        self.assertAlmostEqual(value, expected, places=12)

    def test_cost_zero_population_fallback(self):
        target = np.array([1.0, 0.0])
        rho = np.zeros((self.l, self.l), dtype=complex)
        value, grad = self.model.cost(rho, target)
        self.assertEqual(value, 1.0)
        np.testing.assert_array_equal(grad, np.zeros_like(rho))


class TestGradientAgainstFiniteDifference(unittest.TestCase):
    def setUp(self):
        self.topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        self.model = ClassificationModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
        )
        self.inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]
        self.targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])]
        self.H_vec = random_H_vec(
            self.topo.encoder_neurons, self.topo.latent, self.topo.decoder_neurons,
            scale=0.5, seed=3,
        )

    def test_gradient_matches_finite_difference(self):
        cost0, grad = batch_cost_and_gradient(self.model, self.H_vec, self.inputs, self.targets)

        eps = 1e-6
        rng = np.random.default_rng(1)
        idxs = rng.choice(len(self.H_vec), size=8, replace=False)
        for i in idxs:
            H_plus  = self.H_vec.copy(); H_plus[i]  += eps
            H_minus = self.H_vec.copy(); H_minus[i] -= eps
            c_plus,  _ = batch_cost_and_gradient(self.model, H_plus,  self.inputs, self.targets)
            c_minus, _ = batch_cost_and_gradient(self.model, H_minus, self.inputs, self.targets)
            fd = (c_plus - c_minus) / (2 * eps)
            self.assertAlmostEqual(grad[i], fd, places=5,
                                    msg=f"index {i}: analytic={grad[i]!r} fd={fd!r}")

    def test_cost_is_finite_and_nonnegative(self):
        cost, _ = batch_cost_and_gradient(self.model, self.H_vec, self.inputs, self.targets)
        self.assertTrue(np.isfinite(cost))
        self.assertGreaterEqual(cost, 0.0)


class TestTrainingReducesCost(unittest.TestCase):
    def test_cost_decreases(self):
        topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        model = ClassificationModel(
            topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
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


class TestClassificationAbility(unittest.TestCase):
    """
    End-to-end check that training makes the network actually discriminate
    between two noisy classes (argmax of decoder-population readout), not
    just that the scalar cost goes down.
    """

    def setUp(self):
        self.topo = Topology(encoder_neurons=2, latent=3, decoder_neurons=2)
        self.model = ClassificationModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
        )
        # seed=2 starts at chance-level accuracy (0.5) on this toy dataset, so the
        # test can prove training does the work rather than the classes already
        # being separable under an arbitrary random Hamiltonian.
        self.H_vec_init = random_H_vec(
            self.topo.encoder_neurons, self.topo.latent, self.topo.decoder_neurons,
            scale=0.5, seed=2,
        )

        self.inputs, self.targets, self.labels = _make_two_class_toy_dataset()

    def _metrics_at(self, H_vec):
        preds = np.array([self.model.predict_label(H_vec, x) for x in self.inputs])
        return accuracy_precision_recall(self.labels, preds, n_classes=2)

    def test_training_improves_classification_accuracy(self):
        before = self._metrics_at(self.H_vec_init)

        H_vec_trained, train_hist, _ = adam_train(
            self.model, self.H_vec_init, self.inputs, self.targets,
            n_steps=150, lr=0.05, print_every=0,
        )
        after = self._metrics_at(H_vec_trained)

        self.assertLess(train_hist[-1], train_hist[0])
        self.assertGreater(after.accuracy, before.accuracy,
            msg=f"before={before.accuracy:.2f} after={after.accuracy:.2f}")
        self.assertGreaterEqual(after.accuracy, 0.9)
        self.assertGreaterEqual(after.precision, 0.9)
        self.assertGreaterEqual(after.recall, 0.9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
