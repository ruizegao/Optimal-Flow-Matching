"""Checks for locked selection and failure-aware Gaussian analysis."""
import unittest

import pandas as pd

from adaptive_experiments.analyze_gaussian import operating_points
from adaptive_experiments.gaussian_evaluation import summarize_for_selection


class GaussianEvaluationTests(unittest.TestCase):
    def test_selection_counts_incomplete_batches_and_rows(self):
        records = [
            dict(arm="a", size=2, work=dict(gradient_scope="full_batch", gradient_relative_l2=.02,
                 gradient_samples=16, unresolved=1),
                 rows=[dict(gradient_relative_l2=.02), dict(gradient_relative_l2=.03)]),
            dict(arm="a", size=2, work=dict(gradient_scope="matched_subset", gradient_relative_l2=.0001,
                 gradient_samples=24), rows=[dict(gradient_relative_l2=.01), {}]),
        ]
        info = summarize_for_selection(records, {"id": "a"})
        self.assertEqual(info["missing"], 1)
        self.assertEqual(info["missing_rows"], 1)
        self.assertEqual(float(info["median"]), .02)
        self.assertEqual(info["unresolved"], .25)
        self.assertEqual(info["work"], 10)

    def test_equal_accuracy_excludes_incomplete_lower_cost_result(self):
        base = dict(phase="heldout", checkpoint="plain", size=8, family="tight", nonfinite_rows=0)
        table = pd.DataFrame([
            base | dict(arm="cheap", incomplete_batch_gradient=1,
                        batch_gradient_median=.001, work_per_row_median=1, runtime_median=.1),
            base | dict(arm="valid", incomplete_batch_gradient=0,
                        batch_gradient_median=.005, work_per_row_median=5, runtime_median=.2),
        ])
        result = operating_points(table, {"illustrative_batch_gradient_gates": [.01]})
        self.assertEqual(result[result.dimension == "accuracy"].arm.tolist(), ["valid"])


if __name__ == "__main__":
    unittest.main()
