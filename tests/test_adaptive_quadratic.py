import math
import unittest
from unittest.mock import patch

import torch

from adaptive_experiments.metrics import problem_metrics, solution_metrics
from adaptive_experiments.quadratic import (
    QuadraticPotential, inner_hessian, make_problem, objective, reference_solution,
)
from adaptive_experiments.solvers import solve


class QuadraticTests(unittest.TestCase):
    def test_analytic_derivatives_match_potential_objective(self):
        model, rhs = make_problem(10, 42, 100, 0.01)
        t = 0.95
        hessian = inner_hessian(model.matrix, t)
        z = rhs.clone().requires_grad_(True)

        def from_potential(x):
            return t * model(x).sum() + (1 - t) * x.square().sum() / 2 - rhs @ x

        torch.testing.assert_close(from_potential(z), objective(hessian, rhs, z))
        torch.testing.assert_close(torch.autograd.grad(from_potential(z), z)[0], hessian @ z - rhs)
        torch.testing.assert_close(torch.func.hessian(from_potential)(z), hessian, atol=1e-13, rtol=1e-13)

    def test_psd_bound_and_exact_diagonal_minimizer(self):
        spectrum = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float64)
        matrix = torch.diag(spectrum)
        rhs = spectrum.new_tensor([2, -1, 1])
        t = 0.999
        hessian = inner_hessian(matrix, t)
        reference = reference_solution(hessian, rhs, t)
        exact = rhs / (1 - t + t * spectrum)
        torch.testing.assert_close(reference, exact)
        torch.testing.assert_close(hessian @ reference, rhs)
        eig = torch.linalg.eigvalsh(hessian)
        self.assertAlmostEqual(eig[0].item(), 1 - t)
        z = reference + rhs.new_tensor([1, 0, 0])
        row = solution_metrics(hessian, rhs, reference, z, t, eig[0].item(), 1e-6)
        self.assertLessEqual(row["solution_error_l2"], row["solution_bound_guaranteed"] + 1e-11)
        self.assertAlmostEqual(row["solution_error_l2"], row["solution_bound_spectral"], places=10)
        self.assertAlmostEqual(row["ofm_v_error"], 2 * row["stabilized_velocity_error"])
        self.assertAlmostEqual(row["objective_gap_quadratic_form"], (1 - t) / 2)

    def test_determinism_and_rotation_spectrum(self):
        model, rhs = make_problem(10, 42, 1000, 0.01)
        same, same_rhs = make_problem(10, 42, 1000, 0.01)
        other, other_rhs = make_problem(10, 43, 1000, 0.01)
        self.assertTrue(torch.equal(model.matrix, same.matrix))
        self.assertTrue(torch.equal(rhs, same_rhs))
        self.assertFalse(torch.equal(model.matrix, other.matrix))
        self.assertFalse(torch.equal(rhs, other_rhs))
        diagonal, _ = make_problem(10, 42, 1000, 0.01, rotated=False)
        torch.testing.assert_close(torch.linalg.eigvalsh(model.matrix), diagonal.matrix.diag())
        h = inner_hessian(model.matrix, 0.9)
        info = problem_metrics(h, rhs, reference_solution(h, rhs, 0.9), 0.9)
        self.assertAlmostEqual(info["hessian_condition"], (0.1 + 9) / (0.1 + 0.009), places=10)

    def test_zero_and_one_endpoint_handling(self):
        model = QuadraticPotential(torch.zeros((2, 2), dtype=torch.float64))
        rhs = model.matrix.new_tensor([2, -1])
        hessian = inner_hessian(model.matrix, 0)
        torch.testing.assert_close(reference_solution(hessian, rhs, 0), rhs)
        for method in ("plain", "strong_wolfe"):
            z, stats = solve(model, rhs, 0, method, 1e-6, 10)
            self.assertTrue(torch.equal(z, rhs))
            self.assertEqual(stats["termination"], "analytic_zero_time")
            self.assertEqual(sum(stats[k] for k in (
                "wrapper_calls", "optimizer_iterations", "closure_evaluations", "diagnostic_evaluations"
            )), 0)
        for time in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                inner_hessian(model.matrix, time)

    def test_solver_and_accounting_on_well_conditioned_problem(self):
        model, rhs = make_problem(2, 42, 1, 0.5)
        t = 0.5
        h = inner_hessian(model.matrix, t)
        reference = reference_solution(h, rhs, t)
        original_step = torch.optim.LBFGS.step
        for method in ("plain", "strong_wolfe"):
            calls = []
            iterations = []

            def counted_step(optimizer, closure):
                def counted_closure():
                    calls[-1] += 1
                    return closure()
                calls.append(0)
                loss = original_step(optimizer, counted_closure)
                iterations.append(optimizer.state_dict()["state"][0]["n_iter"])
                return loss

            with patch.object(torch.optim.LBFGS, "step", counted_step):
                z, stats = solve(model, rhs, t, method, 1e-6, 10)
            torch.testing.assert_close(z, reference, atol=1e-10, rtol=1e-10)
            self.assertEqual(stats["wrapper_calls"], len(calls))
            self.assertEqual(stats["optimizer_iterations"], iterations[-1])
            self.assertEqual(stats["closure_evaluations"], sum(calls))
            self.assertEqual(stats["diagnostic_evaluations"], len(calls) + 1)
            self.assertEqual(stats["termination"], "no_optimizer_iteration_advance")

    def test_ill_conditioning_and_fixed_budget_metrics(self):
        model, rhs = make_problem(32, 43, 1000, 0.01)
        t = 0.999
        h = inner_hessian(model.matrix, t)
        reference = reference_solution(h, rhs, t)
        info = problem_metrics(h, rhs, reference, t)
        self.assertGreater(info["hessian_condition"], 900)
        for method in ("plain", "strong_wolfe"):
            z, stats = solve(model, rhs, t, method, 1e-12, 1)
            row = solution_metrics(h, rhs, reference, z, t, info["hessian_min_eigenvalue"], 1e-12)
            self.assertEqual(row["status"], "tolerance_miss")
            self.assertEqual(stats["termination"], "wrapper_cap")
            self.assertTrue(math.isfinite(row["objective_gap_quadratic_form"]))
            self.assertGreater(row["residual_l2"], 1e-12)
            self.assertLessEqual(row["solution_error_l2"], row["solution_bound_spectral"] + 1e-10)
            self.assertLessEqual(row["solution_bound_spectral"], row["solution_bound_guaranteed"])

    def test_failed_and_zero_reference_metrics(self):
        h = torch.eye(2, dtype=torch.float64)
        rhs = h.new_zeros(2)
        self.assertEqual(solution_metrics(h, rhs, rhs, None, 0.5, 1, 1e-6)["status"], "failed")
        self.assertIsNone(solution_metrics(h, rhs, rhs, rhs, 0.5, 1, 1e-6)["relative_solution_error"])


if __name__ == "__main__":
    unittest.main()
