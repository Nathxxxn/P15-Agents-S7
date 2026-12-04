import unittest

import numpy as np

from experiments.sloppiness.parameter_sets import load_assets
from experiments.sloppiness.sensitivity import (
    COMPENSATION, directional_profiles, finite_difference, normalized_jacobians, objective,
    reference_variances,
)
from experiments.sloppiness.simulator import innovations, observables, paths
from experiments.sloppiness.spectral_analysis import mean_factor, mode_comparison, reduce_rows, spectrum


class SloppinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.theta = load_assets(["US"])[0].theta
        cls.noise = innovations(321, 1280)
        cls.initial = np.array([0.0, 0.017, 0.0, 0.0])
        cls.burn_in = 80
        cls.state = paths(cls.theta, cls.noise, cls.initial)
        cls.reference = observables(cls.state, cls.burn_in)
        cls.variance = reference_variances(cls.reference)
        cls.jacobians = cls.derivative_at(cls.theta, cls.reference, "centered", 1e-4)

    @classmethod
    def derivative_at(cls, theta, reference, method, step, linear=False):
        return finite_difference(theta, cls.noise, cls.initial, cls.burn_in, reference,
                                 step, method, linear)

    def test_innovations_and_trajectories_are_reproducible(self):
        np.testing.assert_array_equal(self.noise, innovations(321, 1280))
        np.testing.assert_array_equal(self.noise, innovations(321, 2000)[:, :1280])
        self.assertFalse(np.array_equal(self.noise, innovations(322, 1280)))
        np.testing.assert_array_equal(self.state, paths(self.theta, self.noise, self.initial))

    def test_monthly_dynamics_use_previous_return(self):
        kappa, beta, gamma, alpha, sigma_n, sigma_v = self.theta
        noise = np.array([[1.0, -0.5], [2.0, 1.0]])
        initial = np.array([0.1, 0.2, 0.3, 0.4])
        state = paths(self.theta, noise, initial)
        first_return = kappa * 0.1 + beta * np.tanh(gamma * 0.3) + sigma_n
        first = [0.1 + first_return, 0.2 + 2 * sigma_v,
                 (1 - alpha) * 0.3 + alpha * 0.4, first_return]
        np.testing.assert_allclose(state[1], first, atol=1e-15, rtol=0)
        self.assertAlmostEqual(state[2, 2], (1 - alpha) * first[2] + alpha * first_return)
        np.testing.assert_allclose(observables(state, 0)[1], np.diff(state[:, 0]), atol=1e-15)

    def test_reference_loss_and_factor_of_two(self):
        np.testing.assert_array_equal(objective(self.reference, self.reference, self.variance), 0)
        perturbed = self.reference + 0.02
        half = objective(perturbed, self.reference, self.variance)
        np.testing.assert_allclose(objective(perturbed, self.reference, self.variance, 1.0), 2 * half)

    def test_rank_one_fundamental_value(self):
        jacobian = self.jacobians[-1]
        np.testing.assert_array_equal(jacobian[:, :-1], 0)
        expected = self.theta[-1] * np.cumsum(self.noise[1])[self.burn_in:]
        np.testing.assert_allclose(jacobian[:, -1], expected, atol=1e-10, rtol=2e-8)
        spec = spectrum(reduce_rows(jacobian), jacobian.shape[0])
        self.assertEqual(spec["numerical_rank"], 1)
        np.testing.assert_array_equal(spec["eigenvalues"][1:], 0)
        np.testing.assert_allclose(np.abs(spec["eigenvectors"][:, 0]), [0, 0, 0, 0, 0, 1],
                                   atol=1e-14)
        self.assertTrue(np.isinf(spec["condition"]))

    def test_gram_psd_and_svd(self):
        for jacobian in normalized_jacobians(self.jacobians, self.variance, 0.5):
            spec = spectrum(reduce_rows(jacobian), len(jacobian))
            hessian = spec["hessian"]
            np.testing.assert_allclose(hessian, jacobian.T @ jacobian, atol=2e-14)
            np.testing.assert_array_equal(hessian, hessian.T)
            eigenvalues = np.linalg.eigvalsh(hessian)[::-1]
            self.assertGreaterEqual(eigenvalues[-1], -1e-13)
            resolved = spec["eigenvalues"] > 1e-12 * spec["eigenvalues"][0]
            np.testing.assert_allclose(spec["eigenvalues"][resolved], eigenvalues[resolved],
                                       rtol=2e-7, atol=1e-14)

    def test_averaging_preserves_gram_and_small_singular_values(self):
        rng = np.random.default_rng(42)
        jacobians = rng.normal(size=(3, 42, 6)) * np.geomspace(1, 1e-12, 6)
        reduced = mean_factor([reduce_rows(jacobian) for jacobian in jacobians])
        original = jacobians.reshape(-1, 6) / np.sqrt(len(jacobians))
        np.testing.assert_allclose(reduced.T @ reduced, original.T @ original, rtol=1e-13, atol=0)
        np.testing.assert_allclose(np.linalg.svd(reduced, compute_uv=False),
                                   np.linalg.svd(original, compute_uv=False), rtol=1e-13, atol=0)

    def test_beta_gamma_exact_degeneracy_in_linear_variant(self):
        reference = observables(paths(self.theta, self.noise, self.initial, True), self.burn_in)
        derivative = self.derivative_at(self.theta, reference, "centered", 1e-4, linear=True)
        normalized = normalized_jacobians(derivative, reference_variances(reference), 0.5)
        np.testing.assert_allclose(normalized @ COMPENSATION, 0, atol=3e-11, rtol=0)
        nonlinear = normalized_jacobians(self.jacobians, self.variance, 0.5)[0]
        curvature = np.linalg.norm(nonlinear @ COMPENSATION) ** 2
        self.assertGreater(curvature, 0)
        self.assertLess(curvature / np.linalg.norm(nonlinear, ord=2) ** 2, 0.01)

    def test_tangent_matches_centered_near_reference_in_signed_coordinates(self):
        theta = load_assets(["CORN"])[0].theta
        ref = observables(paths(theta, self.noise, self.initial), self.burn_in)
        tangent = self.derivative_at(theta, ref, "tangent", 0.0)
        centered = self.derivative_at(theta, ref, "centered", 1e-4)
        np.testing.assert_allclose(tangent, centered, atol=5e-8, rtol=2e-7)
        positive = theta.copy()
        positive[1] *= 1.01
        observed = observables(paths(positive, self.noise, self.initial), self.burn_in)
        forward = self.derivative_at(theta, ref, "forward", 0.01)
        np.testing.assert_allclose(forward[:, :, 1], (observed - ref) / np.log1p(0.01))

    def test_degenerate_subspaces_and_zero_observable(self):
        left = spectrum(np.diag([4.0, 2.0, 2.0, 1.0, 0.0, 0.0]), 6)
        right = {**left, "eigenvectors": left["eigenvectors"].copy()}
        right["eigenvectors"][:, 1:3] = right["eigenvectors"][:, 1:3] @ (
            np.array([[1, 1], [1, -1]]) / np.sqrt(2))
        right["eigenvectors"][:, 0] *= -1
        result = list(mode_comparison(left, right, 0.15))
        self.assertEqual([(r["first_rank"], r["last_rank"]) for r in result],
                         [(1, 1), (2, 3), (4, 4), (5, 6)])
        np.testing.assert_allclose([r["min_cosine"] for r in result], 1)
        self.assertTrue(result[-1]["contains_unresolved_modes"])
        zero = normalized_jacobians(np.zeros((1, 6, 6)), np.zeros(1), 0.5)
        spec = spectrum(zero[0], 6)
        self.assertEqual(spec["participation"], 0)
        self.assertTrue(np.isnan(spec["condition"]))
        np.testing.assert_array_equal(spec["relative_ranks"], 0)
        with self.assertRaises(ValueError):
            normalized_jacobians(np.ones((1, 6, 6)), np.zeros(1), 0.5)

    def test_objective_profiles_match_local_curvature(self):
        normalized = normalized_jacobians(self.jacobians, self.variance, 0.5)[0]
        spec = spectrum(reduce_rows(normalized), len(normalized))
        profile = directional_profiles(self.theta, [self.noise], self.initial, self.burn_in,
                                       [-1e-4, 0.0, 1e-4], spec["eigenvectors"], spec["hessian"])
        np.testing.assert_array_equal(profile["mean_loss"][:, 1], 0)
        np.testing.assert_allclose(profile["mean_loss"][:, [0, 2]] / profile["quadratic"][:, [0, 2]],
                                   1, atol=0.005, rtol=0)


if __name__ == "__main__":
    unittest.main()
