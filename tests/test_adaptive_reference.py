from dataclasses import replace
import unittest

import torch

from adaptive_experiments.quadratic import QuadraticPotential, inner_hessian, make_problem, reference_solution
from adaptive_experiments.reference import ReferenceOptions, solve_reference
from adaptive_experiments.validate_reference import scipy_crosscheck


class SmoothConvexPotential(torch.nn.Module):
    def forward(self, z):
        return (0.15 * z.square() + torch.nn.functional.softplus(2 * z)).sum(dim=-1, keepdim=True)


class ReferenceTests(unittest.TestCase):
    def test_quadratics_across_condition_and_curvature_scales(self):
        for condition in (1, 100, 1000):
            for scale in (0.001, 0.1, 10.0):
                with self.subTest(condition=condition, scale=scale):
                    model, xt = make_problem(10, 42, condition, scale)
                    t = 0.95
                    h = inner_hessian(model.matrix, t)
                    exact = reference_solution(h, xt, t)
                    result = solve_reference(model, xt, t)
                    self.assertTrue(result.accepted, result)
                    torch.testing.assert_close(result.z, exact, atol=1e-10, rtol=1e-10)
                    eig = torch.linalg.eigvalsh(h)
                    self.assertAlmostEqual(result.min_eigenvalue, eig[0].item(), places=10)
                    self.assertAlmostEqual(result.max_eigenvalue, eig[-1].item(), places=9)
                    self.assertAlmostEqual(result.objective, (-xt @ exact / 2).item(), places=10)
                    self.assertLessEqual((result.z - exact).norm().item(), result.solution_bound + 1e-11)

    def test_nonlinear_known_minimizer_and_independent_scipy(self):
        model = SmoothConvexPotential().eval()
        exact = torch.tensor([0.4, -0.7], dtype=torch.float64)
        t = 0.73
        sigmoid = torch.sigmoid(2 * exact)
        grad = 0.3 * exact + 2 * sigmoid
        expected_hessian = (1 - t) + t * (0.3 + 4 * sigmoid * (1 - sigmoid))
        xt = (1 - t) * exact + t * grad
        starts = (xt, exact.new_tensor([-7, 9]), torch.zeros_like(exact))
        for start in starts:
            result = solve_reference(model, xt, t, initial=start)
            self.assertTrue(result.accepted, result)
            torch.testing.assert_close(result.z, exact, atol=2e-11, rtol=0)
            self.assertAlmostEqual(result.min_eigenvalue, expected_hessian.min().item(), places=10)
            self.assertAlmostEqual(result.max_eigenvalue, expected_hessian.max().item(), places=10)
            self.assertAlmostEqual(result.objective, (t * model(exact).item() + (1-t)*exact.dot(exact).item()/2 - xt.dot(exact).item()))
            self.assertAlmostEqual(result.residual_l2, ((1-t)*result.z + t*(0.3*result.z+2*torch.sigmoid(2*result.z))-xt).norm().item(), places=14)
            self.assertEqual(result.newton_iterations, len(result.trace))
            self.assertEqual(result.hessian_evaluations, result.newton_iterations + 1)
            self.assertEqual(result.gradient_evaluations, 1 + result.line_search_evaluations)
        for method in ("trust-exact", "hybr"):
            scipy_z, stats = scipy_crosscheck(model, xt, t, torch.zeros_like(exact), method=method)
            self.assertLess(stats["residual_l2"], 1e-8)
            torch.testing.assert_close(scipy_z, exact, atol=1e-8, rtol=0)

    def test_time_zero_and_endpoint_statuses(self):
        model = SmoothConvexPotential().eval()
        xt = torch.zeros(2, dtype=torch.float64)
        result = solve_reference(model, xt, 0, initial=torch.full_like(xt, float("nan")))
        self.assertEqual(result.status, "exact_zero_time")
        self.assertTrue(torch.equal(result.z, xt))
        self.assertEqual(result.gradient_evaluations + result.hessian_evaluations + result.line_search_evaluations, 0)
        self.assertEqual(result.solution_bound, 0.0)
        near = solve_reference(model, xt, 1e-9)
        self.assertTrue(near.accepted)
        near_one = solve_reference(model, xt, 1 - 1e-6)
        self.assertTrue(near_one.accepted)
        endpoint = solve_reference(model, xt, 1)
        self.assertEqual(endpoint.status, "stationary_uncertified")
        self.assertIsNone(endpoint.solution_bound)
        self.assertFalse(endpoint.accepted)
        flat = QuadraticPotential(torch.zeros((2, 2), dtype=torch.float64))
        degenerate = solve_reference(flat, xt, 1)
        self.assertEqual(degenerate.status, "endpoint_degenerate")
        self.assertFalse(degenerate.accepted)

    def test_nonfinite_input_and_unconverged_cap(self):
        model = SmoothConvexPotential().eval()
        xt = torch.tensor([1, -2], dtype=torch.float64)
        for invalid, time in ((xt, float("nan")), (torch.full_like(xt, float("inf")), 0.3)):
            self.assertEqual(solve_reference(model, invalid, time).status, "invalid_input")
        limited = replace(ReferenceOptions(), max_iterations=0)
        result = solve_reference(model, xt, 0.5, options=limited)
        self.assertEqual(result.status, "iteration_limit")
        self.assertFalse(result.accepted)
        self.assertGreater(result.residual_l2, limited.residual_tol)

    def test_nonfinite_model_and_backtracking_budget(self):
        class NonfinitePotential(torch.nn.Module):
            def forward(self, z):
                return z.sum(dim=-1) * float("nan")

        xt = torch.tensor([1, 1], dtype=torch.float64)
        self.assertEqual(
            solve_reference(NonfinitePotential().eval(), xt, 0.5).status,
            "nonfinite_value_or_residual",
        )

        class ExponentialPotential(torch.nn.Module):
            def forward(self, z):
                return z.exp().sum(dim=-1)

        options = replace(ReferenceOptions(), max_backtracks=1)
        target = xt * 2
        result = solve_reference(ExponentialPotential().eval(), target, 0.99, initial=-10 * xt, options=options)
        self.assertEqual(result.status, "line_search_limit")
        self.assertEqual(result.line_search_evaluations, 1)
        self.assertEqual(result.newton_iterations, 0)

    def test_regularization_is_reported_for_ill_conditioned_direction(self):
        matrix = torch.diag(torch.tensor([0.0, 1e6], dtype=torch.float64))
        model = QuadraticPotential(matrix)
        rhs = matrix.new_tensor([0.0, 1.0])
        t = 1 - 1e-10
        exact = reference_solution(inner_hessian(matrix, t), rhs, t)
        result = solve_reference(model, rhs, t)
        self.assertGreater(result.regularized_solves, 0)
        self.assertGreater(result.max_diagonal_shift, 0)
        torch.testing.assert_close(result.z, exact, atol=1e-15, rtol=1e-12)
        # The absolute residual can reach the rounding floor while the global
        # curvature bound is still too weak. Preserve that unsuccessful return.
        self.assertIn(result.status, {"stagnation", "line_search_limit"})
        self.assertFalse(result.accepted)
        self.assertGreater(result.solution_bound, ReferenceOptions().solution_bound_tol)
