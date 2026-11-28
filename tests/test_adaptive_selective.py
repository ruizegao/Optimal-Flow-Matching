import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from adaptive_experiments.accuracy_policy import AccuracyPolicy, assess
from adaptive_experiments.selective import RefinementBudget, selective_solve


class Quadratic(torch.nn.Module):
    def __init__(self, eigenvalues):
        super().__init__()
        self.eigenvalues = torch.nn.Parameter(torch.tensor(eigenvalues, dtype=torch.float64), requires_grad=False)

    def forward(self, z):
        return (.5 * z.square() * self.eigenvalues).sum(dim=1, keepdim=True)

    def push_nograd(self, z):
        return z.detach() * self.eigenvalues

    def push(self, z):
        return z * self.eigenvalues


def checkpoint(eigenvalues):
    return SimpleNamespace(model=Quadratic(eigenvalues).eval(), initial_guess=lambda x, t: x.clone())


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.xt = torch.tensor([[.1, .3], [1., -2.], [-.1, .2]], dtype=torch.float64)
        self.t = torch.tensor([0., .9, .7], dtype=torch.float64)

    def test_exact_cases_and_velocity_bound(self):
        for spectrum in ([1., 1.], [1e-4, 10.], [1e-8, 1e-8]):
            with self.subTest(spectrum=spectrum):
                cp = checkpoint(spectrum)
                exact = self.xt / (1 - self.t[:, None] + self.t[:, None] * cp.model.eigenvalues)
                close = exact.clone()
                close[1:] += 1e-7
                result = assess(cp.model, self.xt, self.t, close, AccuracyPolicy("time_scaled", .001))
                error = 2 * (close - exact).norm(dim=1) / (self.t + 1e-5)
                self.assertTrue((error[result.accepted] <= .001).all())
                self.assertEqual(result.gradient_samples, 2)
                self.assertEqual(result.status[0], "analytic_zero")
                self.assertTrue(assess(cp.model, self.xt, self.t, exact, AccuracyPolicy("fixed", 1e-8)).accepted.all())

    def test_mixed_real_optimizer_preserves_order(self):
        cp = checkpoint([.01, 8.])
        policy = AccuracyPolicy("fixed", 1e-6)
        result = selective_solve(cp, self.xt, self.t, policy, RefinementBudget(4, 4, 150, 2000))
        self.assertTrue(torch.equal(result.z[0], self.xt[0]))
        self.assertTrue(result.work["rounds"])
        self.assertLessEqual(result.work["refinement"]["wrapper_calls"], 4)
        exact = self.xt / (1 - self.t[:, None] + self.t[:, None] * cp.model.eigenvalues)
        torch.testing.assert_close(result.z, exact, atol=2e-4, rtol=0)
        self.assertEqual(result.work["gradient_samples"],
                         result.work["initial"]["gradient_samples"] + result.work["initial_assessment"]["gradient_samples"]
                         + result.work["refinement"]["gradient_samples"])

    def test_empty_and_budget(self):
        exact = selective_solve(checkpoint([1., 1.]), self.xt, self.t, AccuracyPolicy("fixed", .001))
        self.assertEqual(exact.work["termination"], "all_accepted")
        self.assertEqual(exact.work["rounds"], [])
        limited = selective_solve(checkpoint([.01, 8.]), self.xt, self.t, AccuracyPolicy("fixed", 1e-9),
                                  RefinementBudget(2, 0, 0, 0))
        self.assertEqual(limited.work["termination"], "work_budget")

    def test_endpoint_and_nonfinite_assessment(self):
        cp = checkpoint([0., 0.])
        t = torch.tensor([1e-9, 1. - 1e-15, 1.], dtype=torch.float64)
        bad = self.xt.clone()
        bad[2] = float("nan")
        policy = AccuracyPolicy("time_scaled", 1e-12)
        self.assertEqual(assess(cp.model, self.xt, t, bad, policy).status[2], "nonfinite_coordinates")
        result = assess(cp.model, self.xt, t, self.xt, policy)
        self.assertFalse(result.accepted.any())
        self.assertEqual(result.status[1:], ["precision_limited", "exact_one_uncertified"])

    def test_whole_batch_keeps_accepted_rows_and_rejects_worse_objective(self):
        cp = checkpoint([0., 19.])
        t = torch.tensor([.5, .5], dtype=torch.float64)
        xt = torch.zeros(2, 2, dtype=torch.float64)
        initial = torch.tensor([[0., 0.], [0., .2]], dtype=torch.float64)
        trial = torch.tensor([[9., 9.], [2., 0.]], dtype=torch.float64)
        work = dict(wrapper_calls=1, optimizer_iterations=1, closure_evaluations=3,
                    gradient_samples=8, gradient_calls=4, solver_seconds=0.)
        with patch("adaptive_experiments.selective.lbfgs_attempt",
                   side_effect=[(initial, work), (trial, work)]):
            result = selective_solve(cp, xt, t, AccuracyPolicy("fixed", .01),
                                     RefinementBudget(1, 1, 1, 1), whole_batch=True)
        self.assertEqual(result.work["rounds"][0]["selected"], [0, 1])
        self.assertTrue(torch.equal(result.z, initial))
        self.assertEqual(result.work["overshoot"], {"closure_evaluations": 2, "gradient_samples": 9})

    def test_per_row_allowance_and_configurable_restart(self):
        cp = checkpoint([1., 1.])
        initial = self.xt.clone()
        initial[1] += .3
        work = dict(wrapper_calls=1, optimizer_iterations=1, closure_evaluations=6,
                    gradient_samples=7, gradient_calls=7, solver_seconds=0.)
        budget = RefinementBudget(2, 2, 40, 999, gradient_samples_per_row=2)
        for restart in ("current", "xt"):
            with self.subTest(restart=restart), patch(
                "adaptive_experiments.selective.lbfgs_attempt",
                side_effect=[(initial, work), (self.xt[1:2], work)],
            ) as calls:
                result = selective_solve(cp, self.xt, self.t, AccuracyPolicy("fixed", .01), budget,
                                         initial_tolerance=.03, initial_cap=1, restart=restart)
                self.assertEqual(calls.call_args_list[0].kwargs["cap"], 1)
                self.assertEqual(calls.call_args_list[0].kwargs["tolerance"], .03)
                expected = initial[1:2] if restart == "current" else self.xt[1:2]
                self.assertTrue(torch.equal(calls.call_args_list[1].args[3], expected))
                self.assertEqual(result.work["refinement_limits"]["gradient_samples"], 6)
                self.assertEqual(result.work["overshoot"]["gradient_samples"], 2)
                self.assertEqual(result.work["restart_solver_gradient_samples"], 7 if restart == "xt" else 0)
        self.assertIsNone(replace(budget, gradient_samples_per_row=None).gradient_samples_per_row)

    def test_singleton_multiple_rounds_restart_and_rejected_trial(self):
        cp = checkpoint([1., 1.])
        initial = self.xt.clone()
        initial[1] = float("nan")
        partial = self.xt[1:2] + .1
        bad = torch.full_like(partial, torch.nan)
        def work(n):
            return dict(wrapper_calls=1, optimizer_iterations=1, closure_evaluations=1,
                        gradient_samples=2*n, gradient_calls=2, solver_seconds=0.)
        with patch("adaptive_experiments.selective.lbfgs_attempt",
                   side_effect=[(initial, work(3)), (partial, work(1)), (bad, work(1))]) as attempt:
            result = selective_solve(cp, self.xt, self.t, AccuracyPolicy("fixed", 1e-6))
        self.assertEqual([r["selected"] for r in result.work["rounds"]], [[1], [1]])
        self.assertTrue(torch.equal(attempt.call_args_list[1].args[3], self.xt[1:2]))
        self.assertEqual(result.work["rounds"][0]["nonfinite_restarts"], 1)
        self.assertEqual(result.work["termination"], "no_improvement")
        self.assertTrue(torch.equal(result.z[1:2], partial))
        self.assertTrue(torch.equal(result.z[[0, 2]], self.xt[[0, 2]]))


if __name__ == "__main__":
    unittest.main()
