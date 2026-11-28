import unittest

import numpy as np
import pandas as pd
import torch

from adaptive_experiments.analyze_baseline import CALL_KEYS, distribution, prepare
from adaptive_experiments.plot_baseline import plottable
from adaptive_experiments.run_baseline import STRESS_SEED, materialize, plan


class BaselineTests(unittest.TestCase):
    def test_plan_preserves_pairs_and_isolates_exact_one(self):
        inputs = materialize((9101, 9102), 8, torch.float32)
        self.assertEqual(inputs, materialize((9101, 9102), 8, torch.float32))
        for layout, cohort, group in plan(inputs, (1, 4, 8)):
            self.assertEqual(len(group), int(layout.split("_")[1]))
            self.assertEqual(len({row["seed"] for row in group}), 1)
            self.assertTrue(all(row["cohort"] == cohort for row in group))
            if any(row["t"] == 1 for row in group):
                self.assertEqual((cohort, len(group), group[0]["seed"]), ("exact_one", 1, STRESS_SEED))
            for row in group:
                x0, x1 = (torch.tensor(row[k], dtype=torch.float32) for k in ("x0", "x1"))
                t = x0.new_tensor(row["t"])
                self.assertEqual(row["xt"], ((1 - t) * x0 + t * x1).tolist())

    def test_per_call_accounting_and_unaccepted_reference_filter(self):
        keys = dict(zip(CALL_KEYS, ("cuda", "torch.float32", "plain", "plain", "batch_4", "full_range", "a")))
        call = keys | {"batch_size": 2, "solver_seconds": 2.0,
                       "warm_start_seconds": 0.25, "smoothness_seconds": np.nan}
        sample = keys | {"finite": True, "solution_error_l2": 1.0, "stabilized_velocity_vector_error_l2": 2.0,
                         "objective_gap": 3.0, "gradient_error_l2": 4.0, "gradient_relative_l2": 5.0,
                         "gradient_cosine": 0.9, "local_condition_number": 1.2}
        samples = pd.DataFrame([sample | {"sample_id": 0, "reference_accepted": True},
                                sample | {"sample_id": 1, "reference_accepted": False}])
        inputs = pd.DataFrame([{"sample_id": i, "time_bin": "mid", "seed": 1} for i in range(2)])
        measured, calls = prepare(samples, pd.DataFrame([call]), inputs)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls["inverse_seconds"].sum(), 2.25)
        self.assertEqual(measured["solution_error_l2"].count(), 1)
        self.assertTrue(pd.isna(measured.iloc[1]["gradient_relative_l2"]))
        with self.assertRaisesRegex(ValueError, "Duplicate solver-call"):
            prepare(samples, pd.DataFrame([call, call]), inputs)

    def test_log_plot_omissions_and_zero_in_quantiles(self):
        df = pd.DataFrame({"t": [0.0, 0.5, 0.5, 0.8, 0.9], "error": [1, 0, np.nan, np.inf, 2]})
        visible, missing, nonpositive = plottable(df, "t", "error", xlog=False, ylog=True)
        self.assertEqual(list(visible.index), [0, 4])
        self.assertEqual((missing, nonpositive), (2, 1))
        stat = distribution(df["error"])
        self.assertEqual((stat["n"], stat["total_n"], stat["zeros"], stat["median"]), (3, 5, 1, 1.0))
