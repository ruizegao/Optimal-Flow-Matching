import unittest

import pandas as pd
import torch

from adaptive_experiments.analyze_practical import table
from adaptive_experiments.practical_training import Batches, fingerprint


class PracticalTests(unittest.TestCase):
    def test_paired_data_stream_is_independent_of_arm(self):
        first, second = Batches(9601), Batches(9601)
        for _ in range(3):
            self.assertEqual(fingerprint(first.sample(8,torch.device("cpu"))),
                             fingerprint(second.sample(8,torch.device("cpu"))))

    def test_matched_time_uses_last_observation_at_or_before_budget(self):
        rows, quality = [], []
        for arm,cost in (("original",1.),("tight",2.)):
            quality.append(dict(seed=1,arm=arm,step=0,elapsed_seconds=0.,sliced_w2=.4))
            for step in range(1,5):
                row = dict(seed=1,arm=arm,step=step,elapsed_seconds=cost*step)
                rows.append(row | dict(update_norm=1.,true_loss=2.,gradient_norm=3.,spike=False,
                    residual_max=.01,retry_count=0,unresolved=None,residual_above_common_gate=0,eligible=8,
                    amortizer_targets=8,iteration_seconds=cost,inverse_seconds=.5,assessment_seconds=0.,
                    closure_evaluations=6,optimizer_iterations=4,gradient_samples=56))
                quality.append(row | dict(sliced_w2=.4/step))
        summary,_ = table(pd.DataFrame(rows),pd.DataFrame(quality),2)
        summary = summary.set_index("arm")
        self.assertEqual(summary.loc["tight","matched_time_step"],2)
        self.assertEqual(summary.loc["tight","common_seconds"],4.)
        self.assertEqual(summary.loc["tight","matched_evaluation_step"],4)


if __name__=="__main__":
    unittest.main()
