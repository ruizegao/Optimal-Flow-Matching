from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from adaptive_experiments import production
from adaptive_experiments.fidelity import EPS, gradient_errors, loss_vector, parameter_gradient, point_diagnostics
from adaptive_experiments.reference import ReferenceResult
from adaptive_experiments.run_frozen import batches, evaluate_batch, make_inputs, reference_cache


class ParametricPotential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficient = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))

    def forward(self, z):
        return self.coefficient * z.square().sum(dim=-1, keepdim=True) / 2


class FrozenComparisonTests(unittest.TestCase):
    def test_pairing_and_batch_layout_preserve_exact_inputs(self):
        inputs = make_inputs(torch.float32)
        self.assertEqual(inputs, make_inputs(torch.float32))
        for layout in ("individual", "batched"):
            emitted = [r for mode, _, rows in batches(inputs) if layout == mode for r in rows]
            self.assertEqual(emitted, inputs)
        for row in inputs:
            t = torch.tensor(row["t"], dtype=torch.float32)
            x0, x1 = (torch.tensor(row[k], dtype=torch.float32) for k in ("x0", "x1"))
            self.assertEqual(row["xt"], ((1 - t) * x0 + t * x1).tolist())

    def test_reference_computed_once_and_reused_for_both_layouts(self):
        model = ParametricPotential().eval().requires_grad_(False)
        inputs = make_inputs(torch.float64)[:3]
        gradient_model = deepcopy(model).requires_grad_(True)
        with patch("adaptive_experiments.run_frozen.solve_reference") as mock:
            mock.side_effect = lambda model, xt, t: ReferenceResult(xt, status="iteration_limit")
            cache = reference_cache(model, gradient_model, inputs)
            for _, _, group in batches(inputs):
                xt = torch.tensor([r["xt"] for r in group], dtype=torch.float64)
                solution = production.ProductionSolve(xt, xt, ["wrapper_stopped"] * len(group), {})
                rows, batch = evaluate_batch(model, gradient_model, "plain", group, solution, cache)
                self.assertEqual(len(rows), len(group))
                self.assertEqual(batch["gradient_scope"], "none")
                for row in rows:
                    self.assertNotIn("solution_error_l2", row)
                    self.assertNotIn("objective_gap", row)
                    self.assertIsNone(row["ihv_error_l2"])
                    self.assertFalse(row["reference_accepted"])
                    self.assertIn("residual_l2", row)
            self.assertEqual(mock.call_count, len(inputs))

    def test_lbfgs_dispatch_warm_start_retry_and_accounting(self):
        xt = torch.ones((2, 2), dtype=torch.float64)
        t = xt.new_tensor([0.25, 0.5])
        checkpoint = SimpleNamespace(model=object(), amortizer=object(), initial_guess=lambda x, t: x + t[:, None])
        for method in ("plain", "wolfe", "retry", "mlp", "mlp-retry"):
            with self.subTest(method=method):
                retried = method in {"retry", "mlp-retry"}

                def fake(model, x, time, params, stats):
                    self.assertIs(model, checkpoint.model)
                    self.assertIs(x, xt)
                    self.assertIs(time, t)
                    self.assertEqual(params.lbfgs_params["tolerance_grad"], 0.01)
                    self.assertEqual(params.lbfgs_params["line_search_fn"], "strong_wolfe" if method == "wolfe" else None)
                    self.assertEqual(params.wolfe_retry_displacement, 25 if retried else None)
                    self.assertEqual(params.max_iter, 10)
                    if method in production.AMORTIZED:
                        torch.testing.assert_close(params.initial_guess, xt + t[:, None])
                    else:
                        self.assertIsNone(params.initial_guess)
                    stats.update(steps=3, inner_iterations=49, func_evals=65)
                    if retried:
                        stats.update(wolfe_retried=True, plain_steps=10, wolfe_steps=3,
                                     plain_func_evals=45, wolfe_func_evals=20)
                    return x

                with patch("adaptive_experiments.production.ofm_inverse", side_effect=fake):
                    result = production.solve_production(checkpoint, method, xt, t)
                self.assertEqual(result.work["wrapper_calls"], 13 if retried else 3)
                self.assertEqual(result.work["returned_attempt_wrapper_calls"], 3)
                self.assertEqual(result.work["retry_count"], int(retried))
                self.assertEqual(result.work["closure_evaluations"], 65)
                self.assertEqual(result.work["optimizer_iterations"], 49)

    def test_nesterov_dispatch_separates_work_and_nonfinite_rows(self):
        xt = torch.ones((2, 2), dtype=torch.float64)
        t = xt.new_tensor([0.0, 0.9])
        checkpoint = SimpleNamespace(model=object(), amortizer=None)

        def fake(model, x, time, params, stats):
            self.assertEqual((params.psi_m, params.psi_L, params.velocity_tol, params.max_iter),
                             (0, 2.5, 0.1, 300))
            stats.update(sample_steps=torch.tensor([0, 300]), certified=torch.tensor([True, False]),
                         cap_hit=True, inner_iterations=300, func_evals=600, gradient_samples=600)
            return torch.stack((x[0], torch.full_like(x[1], float("nan"))))

        with patch("adaptive_experiments.production.estimate_smoothness", return_value=2.5), \
                patch("adaptive_experiments.production.ofm_inverse", side_effect=fake):
            result = production.solve_production(checkpoint, "nesterov", xt, t)
        self.assertEqual(result.row_status, ["analytic_zero", "nonfinite_return"])
        self.assertEqual(result.work["nesterov_updates"], 300)
        self.assertEqual(result.work["gradient_evaluation_calls"], 600)
        self.assertNotIn("closure_evaluations", result.work)

    def test_velocity_and_implicit_gradient_against_exact_derivative(self):
        model = ParametricPotential().eval()
        frozen = deepcopy(model).requires_grad_(False)
        xt = torch.tensor([1.2, -0.4], dtype=torch.float64)
        x0 = xt.new_tensor([0.2, 0.7])
        t = 0.35
        theta = model.coefficient
        h = (1 - t) + t * theta
        exact_z = xt / h
        stabilized_loss = ((x0 - exact_z) / (t + EPS)).square().sum()
        exact_gradient, = torch.autograd.grad(stabilized_loss, theta)
        # The inherited proxy differs from the stabilized exact derivative by (t+eps)/t.
        expected = exact_gradient * (t + EPS) / t
        _, w = point_diagnostics(frozen, x0, xt, t, exact_z.detach())
        actual = parameter_gradient(model, exact_z, w)
        torch.testing.assert_close(actual[0], expected, atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(w, loss_vector(x0, exact_z.detach(), t) / h.detach())
        shifted = exact_z.detach() + 0.1
        reference = ReferenceResult(exact_z.detach(), status="accepted_bound", objective=0.0)
        diag, _ = point_diagnostics(frozen, x0, xt, t, shifted, reference)
        self.assertAlmostEqual(diag["stabilized_velocity_vector_error_l2"], 2 * (shifted - exact_z).norm().item() / (t + EPS))
        self.assertIsNone(model.coefficient.grad)
        self.assertFalse(frozen.coefficient.requires_grad)

    def test_batch_gradient_is_mean_before_comparison_and_missing_rows_remain(self):
        model = ParametricPotential().eval().requires_grad_(False)
        trainable = deepcopy(model).requires_grad_(True)
        group = make_inputs(torch.float64)[:2]
        refs = reference_cache(model, trainable, group)
        xt = torch.tensor([row["xt"] for row in group], dtype=torch.float64)
        # Larger coefficients are avoided here so the default numerical reference accepts both rows.
        z = torch.stack([refs[r["sample_id"]][0].z + 0.01 for r in group])
        solution = production.ProductionSolve(xt, z, ["wrapper_stopped"] * 2, {})
        rows, batch = evaluate_batch(model, trainable, "plain", group, solution, refs)
        candidate = []
        for i, case in enumerate(group):
            _, w = point_diagnostics(model, xt.new_tensor(case["x0"]), xt[i], case["t"], z[i])
            candidate.append(parameter_gradient(trainable, z[i], w))
        expected = gradient_errors(torch.stack(candidate).mean(0), torch.stack([r[2] for r in refs.values()]).mean(0))
        self.assertEqual(batch["gradient_scope"], "full_batch")
        self.assertAlmostEqual(batch["gradient_error_l2"], expected["gradient_error_l2"])
        self.assertEqual(len(rows), 2)
        z[1] = torch.nan
        rows, batch = evaluate_batch(model, trainable, "plain", group, solution, refs)
        self.assertEqual(batch["gradient_scope"], "matched_subset")
        self.assertEqual(batch["gradient_pair_count"], 1)
        self.assertFalse(rows[1]["finite"])
        self.assertEqual(len(rows), 2)
        zero = xt.new_zeros(1)
        score = gradient_errors(zero, zero)
        self.assertIsNone(score["gradient_relative_l2"])
        self.assertIsNone(score["gradient_cosine"])
