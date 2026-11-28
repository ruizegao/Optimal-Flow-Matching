import tempfile
import pickle
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from adaptive_experiments.checkpoints import reconstruct_gaussian_checkpoint
from ofmsrc.icnn import ICNN2CPF

from adaptive_experiments.spike_replay import assessments, load_capture, select_rows


class SpikeReplayTests(unittest.TestCase):
    def test_protected_loading_preserves_represented_inputs(self):
        xt = torch.tensor([[0.33333334, -0.0]])
        batch = {"X0": xt, "X1": xt, "Xt": xt, "t": torch.tensor([.9999])}
        event = {"batch": batch, "z": xt.clone()}
        with patch("adaptive_experiments.spike_replay.torch.load", return_value=event) as loader:
            recovered = load_capture("capture.pt")
        loader.assert_called_once_with("capture.pt", map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(recovered["batch"]["Xt"].view(torch.int32), xt.view(torch.int32)))

    def test_rejects_invalid_time_and_unsupported_object(self):
        xt = torch.zeros(1, 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "capture.pt"
            torch.save({"batch": {"X0": xt, "X1": xt, "Xt": xt, "t": torch.tensor([1.2])}, "z": xt}, path)
            with self.assertRaisesRegex(ValueError, "Time outside"):
                load_capture(path)
            torch.save(Path("arbitrary"), path)
            with self.assertRaisesRegex(pickle.UnpicklingError, "Weights only load failed"):
                load_capture(path)

    def test_reconstructs_live_state_instead_of_ema(self):
        model = ICNN2CPF(dim=2, dimh=4, num_hidden_layers=2, batch_size=2, actnorm_initialized=True)
        live = model.state_dict()
        saved = {"model": live, "ema": {k: v + 5 for k, v in live.items()},
                 "config": {"method": "plain", "width": 4, "batch_size": 2}, "next_iteration": 19}
        rebuilt = reconstruct_gaussian_checkpoint(saved, dtype=torch.float64)
        self.assertEqual(rebuilt.next_iteration, 19)
        for key, value in rebuilt.model.state_dict().items():
            torch.testing.assert_close(value, live[key].double(), rtol=0, atol=0)
        self.assertFalse(any(parameter.requires_grad for parameter in rebuilt.model.parameters()))

    def test_selection_and_unavailable_assessments(self):
        x = torch.arange(10, dtype=torch.float32)
        z = torch.zeros(10, 2)
        z[3] = torch.nan
        chosen = select_rows(x, x, x, x, z, 4)
        self.assertEqual(chosen[:3], [3, 9, 0])
        rows = [
            dict(reference_accepted=True, residual_l2=.002, solution_error_l2=.02),
            dict(reference_accepted=True, residual_l2=.002, solution_error_l2=float("nan")),
            dict(reference_accepted=False, residual_l2=.002, solution_error_l2=.02),
        ]
        result = next(r for r in assessments(rows) if r["criterion"] == "residual_l2"
                      and r["threshold"] == .001 and r["target"] == "solution_error_l2")
        self.assertEqual((result["tp"], result["unavailable"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
