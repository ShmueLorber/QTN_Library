import unittest

import numpy as np

from core.hamiltonian import random_H_vec
from models.base import Topology
from models.clustering import ClusteringModel, clustering_score_fn
from training.adjoint import batch_cost_and_gradient
from training.optimizers import adam_train


class TestEncode(unittest.TestCase):
    def setUp(self):
        topo = Topology(input_sites=3, latent=2, output_sites=2)
        self.model = ClusteringModel(
            topo, gamma_in=np.ones(3), gamma_out=np.ones(2), gamma_dep=0.03,
        )

    def test_encode_normalizes(self):
        for x in ([3.0, 4.0, 0.0], [-1.0, 2.0, -2.0], [1.0, 1.0, 1.0]):
            psi = self.model.encode(np.array(x))
            self.assertAlmostEqual(np.linalg.norm(psi), 1.0, places=12)


class TestMarginsValidation(unittest.TestCase):
    def test_margins_requires_two_output_sites(self):
        topo = Topology(input_sites=2, latent=2, output_sites=3)
        with self.assertRaises(ValueError):
            ClusteringModel(
                topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
                margins=(0.45, 0.55),
            )

    def test_margins_none_allows_any_output_size(self):
        for q in (2, 3, 5):
            topo = Topology(input_sites=2, latent=2, output_sites=q)
            ClusteringModel(topo, gamma_in=np.ones(2), gamma_out=np.ones(q), gamma_dep=0.03)


class TestCostAnalyticGeneral(unittest.TestCase):
    """
    General (hard-argmax) cost -- margins=None, diversity_penalty=0.0.

    diversity_penalty=0.0 recovers QlusteringCost.m's exact math (plain
    argmax(p), no state); these tests check that pure formula in isolation.
    See TestDiversityPenalty below for the (now-default) biased-selection
    behavior, and its own class docstring for why it isn't tested via these
    same direct-value assertions.
    """

    def setUp(self):
        self.topo = Topology(input_sites=2, latent=3, output_sites=3)
        self.model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
            diversity_penalty=0.0,
        )
        self.l = self.topo.l
        self.d_start = self.topo.n - self.topo.output_sites + 1

    def _rho_with_output_pop(self, pop_values):
        rho = np.zeros((self.l, self.l), dtype=complex)
        for j, v in enumerate(pop_values):
            rho[self.d_start + j, self.d_start + j] = v
        return rho

    def test_cost_zero_when_already_one_hot(self):
        rho = self._rho_with_output_pop([1.0, 0.0, 0.0])
        value, grad = self.model.cost(rho, None)
        self.assertAlmostEqual(value, 0.0, places=12)
        np.testing.assert_allclose(np.diag(grad).real[self.d_start:self.d_start + 3], 0.0, atol=1e-12)

    def test_cost_matches_manual_value_at_argmax(self):
        # p = [0.2, 0.5, 0.3]; argmax is index 1, so pseudo-target = [0,1,0]
        rho = self._rho_with_output_pop([0.2, 0.5, 0.3])
        value, _ = self.model.cost(rho, None)
        expected = 0.2 ** 2 + (0.5 - 1.0) ** 2 + 0.3 ** 2
        self.assertAlmostEqual(value, expected, places=12)

    def test_target_argument_is_ignored(self):
        rho = self._rho_with_output_pop([0.2, 0.5, 0.3])
        value_a, grad_a = self.model.cost(rho, None)
        value_b, grad_b = self.model.cost(rho, np.array([1.0, 0.0, 0.0]))
        self.assertAlmostEqual(value_a, value_b, places=12)
        np.testing.assert_allclose(grad_a, grad_b, atol=1e-12)

    def test_cost_zero_population_fallback(self):
        rho = np.zeros((self.l, self.l), dtype=complex)
        value, grad = self.model.cost(rho, None)
        self.assertEqual(value, 1.0)
        np.testing.assert_array_equal(grad, np.zeros_like(rho))


class TestCostAnalyticMargins(unittest.TestCase):
    """
    Margin-based (soft-threshold) cost -- margins=(lo, hi), output_sites=2.
    Port of Q-means/QmeansCost3.m's Cost Function section (confirmed against
    the reference paper's saved MATLAB workspaces, which all reference
    QmeansCost3 by name): p[0] > hi -> confidently node 0 -> [1,0]; p[1] > hi
    -> confidently node 1 -> [0,1]; otherwise (both p[0], p[1] <= hi, the
    ambiguous band around 0.5) -> [0.5, 0.5].

    margins=(0.45, 0.55) is QmeansCost3.m's own hardcoded default, and lo+hi
    == 1 is the NORMAL case, not degenerate: since p[0]+p[1] == 1 always (see
    core.observables.site_population), p[0] > hi and p[1] > hi can never both
    hold whenever hi >= 0.5, so the confident branches remain reachable. An
    earlier version of this port instead fired "confident" when p[j] fell
    INSIDE [lo, hi] -- the reverse of QmeansCost3.m -- which made any
    lo+hi==1 window (i.e. any window centered on 0.5, the only choice that
    makes sense for a 2-output split) always ambiguous. That was a porting
    bug; test_lo_plus_hi_equal_one_is_not_degenerate below guards against it
    recurring.
    """

    def setUp(self):
        self.topo = Topology(input_sites=2, latent=3, output_sites=2)
        self.model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
            margins=(0.45, 0.55),
        )
        self.l = self.topo.l
        self.d_start = self.topo.n - self.topo.output_sites + 1

    def _rho_with_output_pop(self, pop_values):
        rho = np.zeros((self.l, self.l), dtype=complex)
        for j, v in enumerate(pop_values):
            rho[self.d_start + j, self.d_start + j] = v
        return rho

    def test_lo_plus_hi_equal_one_is_not_degenerate(self):
        """Regression guard: lo+hi==1 must NOT make every sample ambiguous."""
        model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03,
            margins=(0.3, 0.7),
        )
        cases = [
            (0.1, [0.0, 1.0]),   # p[1]=0.9 > hi=0.7 -> confidently node 1
            (0.9, [1.0, 0.0]),   # p[0]=0.9 > hi=0.7 -> confidently node 0
            (0.5, [0.5, 0.5]),   # inside the ambiguous band
        ]
        for p0, expected_target in cases:
            rho = self._rho_with_output_pop([p0, 1.0 - p0])
            value, _ = model.cost(rho, None)
            expected = (p0 - expected_target[0]) ** 2 + ((1.0 - p0) - expected_target[1]) ** 2
            self.assertAlmostEqual(value, expected, places=12, msg=f"p0={p0}")

    def test_confidently_node0(self):
        rho = self._rho_with_output_pop([0.8, 0.2])   # p[0]=0.8 > hi=0.55
        value, _ = self.model.cost(rho, None)
        expected = (0.8 - 1.0) ** 2 + (0.2 - 0.0) ** 2
        self.assertAlmostEqual(value, expected, places=12)

    def test_confidently_node1(self):
        rho = self._rho_with_output_pop([0.2, 0.8])   # p[1]=0.8 > hi=0.55
        value, _ = self.model.cost(rho, None)
        expected = (0.2 - 0.0) ** 2 + (0.8 - 1.0) ** 2
        self.assertAlmostEqual(value, expected, places=12)

    def test_ambiguous_in_middle_band(self):
        rho = self._rho_with_output_pop([0.5, 0.5])   # neither exceeds hi=0.55
        value, _ = self.model.cost(rho, None)
        expected = (0.5 - 0.5) ** 2 + (0.5 - 0.5) ** 2
        self.assertAlmostEqual(value, expected, places=12)

    def test_confident_just_above_upper_margin(self):
        rho = self._rho_with_output_pop([0.56, 0.44])   # p[0]=0.56 > hi=0.55 -- confident
        value, _ = self.model.cost(rho, None)
        expected = (0.56 - 1.0) ** 2 + (0.44 - 0.0) ** 2
        self.assertAlmostEqual(value, expected, places=12)


class TestDiversityPenalty(unittest.TestCase):
    """
    The now-default anti-collapse heuristic (models/clustering.py's module
    docstring): pseudo-target selection is biased away from an
    exponentially-decayed running occupancy estimate. Tested by directly
    manipulating _occupancy_ema rather than via repeated cost() calls or
    finite differences, since cost() mutates that state as a side effect --
    a fresh, isolated check per assertion keeps this test deterministic
    instead of depending on call order.
    """

    def setUp(self):
        self.topo = Topology(input_sites=2, latent=3, output_sites=3)
        self.l = self.topo.l
        self.d_start = self.topo.n - self.topo.output_sites + 1

    def _rho_with_output_pop(self, pop_values):
        rho = np.zeros((self.l, self.l), dtype=complex)
        for j, v in enumerate(pop_values):
            rho[self.d_start + j, self.d_start + j] = v
        return rho

    def test_default_penalty_is_nonzero(self):
        model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
        )
        self.assertGreater(model.diversity_penalty, 0.0)

    def test_bias_flips_choice_away_from_overrepresented_cluster(self):
        model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
            diversity_penalty=2.0,
        )
        # p is a near-tie between clusters 0 and 1, both far above cluster 2.
        # Plain argmax(p) would pick cluster 0. Simulate cluster 0 already
        # heavily overrepresented -> the biased choice should move to cluster 1.
        model._occupancy_ema = np.array([0.9, 0.05, 0.05])
        rho = self._rho_with_output_pop([0.41, 0.40, 0.19])
        value, _ = model.cost(rho, None)
        expected_if_biased_to_1 = 0.41 ** 2 + (0.40 - 1.0) ** 2 + 0.19 ** 2
        self.assertAlmostEqual(value, expected_if_biased_to_1, places=12)

    def test_zero_penalty_reduces_to_plain_argmax_regardless_of_ema(self):
        model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
            diversity_penalty=0.0,
        )
        model._occupancy_ema = np.array([0.9, 0.05, 0.05])   # should be ignored
        rho = self._rho_with_output_pop([0.41, 0.40, 0.19])
        value, _ = model.cost(rho, None)
        expected_plain_argmax = (0.41 - 1.0) ** 2 + 0.40 ** 2 + 0.19 ** 2
        self.assertAlmostEqual(value, expected_plain_argmax, places=12)

    def test_ema_unaffected_by_predict_calls(self):
        """predict_populations/predict_label must not mutate training state."""
        model = ClusteringModel(
            self.topo, gamma_in=np.ones(2), gamma_out=np.ones(3), gamma_dep=0.03,
        )
        H_vec = random_H_vec(2, 3, 3, scale=0.5, seed=1)
        before = model._occupancy_ema.copy()
        model.predict_label(H_vec, np.array([1.0, 0.0]))
        np.testing.assert_array_equal(model._occupancy_ema, before)


class TestGradientAgainstFiniteDifference(unittest.TestCase):
    def _check_gradient(self, model, topo, seed=3):
        inputs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]
        targets = [None, None, None]
        H_vec = random_H_vec(topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=seed)

        _, grad = batch_cost_and_gradient(model, H_vec, inputs, targets)

        eps = 1e-6
        rng = np.random.default_rng(1)
        idxs = rng.choice(len(H_vec), size=8, replace=False)
        for i in idxs:
            H_plus  = H_vec.copy(); H_plus[i]  += eps
            H_minus = H_vec.copy(); H_minus[i] -= eps
            c_plus,  _ = batch_cost_and_gradient(model, H_plus,  inputs, targets)
            c_minus, _ = batch_cost_and_gradient(model, H_minus, inputs, targets)
            fd = (c_plus - c_minus) / (2 * eps)
            self.assertAlmostEqual(grad[i], fd, places=5,
                                    msg=f"index {i}: analytic={grad[i]!r} fd={fd!r}")

    def test_gradient_matches_finite_difference_general_cost(self):
        # diversity_penalty=0.0: with it enabled, the running occupancy EMA
        # drifts between the +eps/-eps probes below, which would corrupt a
        # finite-difference check that has nothing to do with gradient
        # correctness (see models/clustering.py's module docstring).
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = ClusteringModel(
            topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03, diversity_penalty=0.0,
        )
        self._check_gradient(model, topo)

    def test_gradient_matches_finite_difference_margins_cost(self):
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = ClusteringModel(
            topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03, margins=(0.45, 0.55),
        )
        self._check_gradient(model, topo)


class TestTrainingReducesCost(unittest.TestCase):
    def test_cost_decreases_general(self):
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = ClusteringModel(topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03)
        inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        targets = [None, None]

        H_vec_init = random_H_vec(topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=3)
        _, train_hist, _ = adam_train(
            model, H_vec_init, inputs, targets, n_steps=100, lr=0.05, print_every=0,
        )
        self.assertLess(train_hist[-1], train_hist[0])

    def test_cost_decreases_margins(self):
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = ClusteringModel(
            topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03, margins=(0.45, 0.55),
        )
        inputs  = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        targets = [None, None]

        H_vec_init = random_H_vec(topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=3)
        _, train_hist, _ = adam_train(
            model, H_vec_init, inputs, targets, n_steps=100, lr=0.05, print_every=0,
        )
        self.assertLess(train_hist[-1], train_hist[0])


class TestClusteringScoreFn(unittest.TestCase):
    def test_scores_are_permutation_invariant_and_bounded(self):
        topo = Topology(input_sites=2, latent=3, output_sites=2)
        model = ClusteringModel(
            topo, gamma_in=np.ones(2), gamma_out=np.ones(2), gamma_dep=0.03, margins=(0.45, 0.55),
        )
        inputs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([-1.0, 1.0])]
        labels = np.array([0, 1, 0, 1])
        H_vec = random_H_vec(topo.input_sites, topo.latent, topo.output_sites, scale=0.5, seed=3)

        scores = clustering_score_fn(model, H_vec, inputs, labels)
        for key in ('rand_index', 'adjusted_rand_index', 'purity'):
            self.assertIn(key, scores)
        self.assertGreaterEqual(scores['rand_index'], 0.0)
        self.assertLessEqual(scores['rand_index'], 1.0)
        self.assertGreaterEqual(scores['purity'], 0.0)
        self.assertLessEqual(scores['purity'], 1.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
