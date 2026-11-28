import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from adaptive_experiments.checkpoints import load_gaussian_checkpoint, validate_checkpoint
from ofmsrc.icnn import ICNN2CPF


class GaussianCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.pt"
        self.export = {
            "config": {"method": "plain", "width": 4, "batch_size": 16},
            "next_iteration": 25,
            "model": ICNN2CPF(
                dim=2, dimh=4, num_hidden_layers=2, batch_size=16, actnorm_initialized=True
            ).state_dict(),
        }

    def load(self, **kwargs):
        torch.save(self.export, self.path)
        return load_gaussian_checkpoint(self.path, **kwargs)

    def attach_amortizer(self):
        self.export["config"]["method"] = "mlp-retry"
        self.export["amortizer"] = nn.Sequential(
            nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        ).state_dict()

    def test_safe_loading_and_unchanged_bytes(self):
        torch.save(self.export, self.path)
        original = self.path.read_bytes()
        with patch("adaptive_experiments.checkpoints.torch.load", wraps=torch.load) as loader:
            checkpoint = load_gaussian_checkpoint(self.path)
        loader.assert_called_once_with(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint.next_iteration, 25)
        self.assertEqual(self.path.read_bytes(), original)
        for key, value in checkpoint.model.state_dict().items():
            torch.testing.assert_close(value, self.export["model"][key], rtol=0, atol=0)

    def test_protected_loader_rejects_serialized_python_class(self):
        self.export["unsupported"] = GaussianCheckpointTests
        with self.assertRaisesRegex(pickle.UnpicklingError, "Unsupported global"):
            self.load()

    def test_strict_architecture_and_state_keys(self):
        config = self.export["config"]
        config["width"] = 5
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            self.load()
        config["width"] = 4
        self.export["model"].pop("Wzs.0.weight")
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            self.load()

    def test_missing_or_malformed_fields(self):
        for field, bad_value in (("width", True), ("batch_size", 0), ("method", []), ("ffhq_data", "latents")):
            with self.subTest(field=field):
                with patch.dict(self.export["config"], {field: bad_value}):
                    with self.assertRaises(ValueError):
                        self.load()
        for field in ("config", "model", "next_iteration"):
            with self.subTest(field=field):
                with patch.dict(self.export):
                    self.export.pop(field)
                    with self.assertRaises(ValueError):
                        self.load()

    def test_cpu_dtypes_and_frozen_input_differentiation(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                checkpoint = self.load(dtype=dtype)
                self.assertFalse(checkpoint.model.training)
                self.assertIsNone(checkpoint.amortizer)
                point = torch.ones((2, 2), dtype=dtype, requires_grad=True)
                push = checkpoint.model.push(point)
                self.assertTrue(torch.isfinite(torch.autograd.grad(push.sum(), point)[0]).all())
                for parameter in checkpoint.model.parameters():
                    self.assertFalse(parameter.requires_grad)
                    self.assertEqual(parameter.device.type, "cpu")
                    self.assertEqual(parameter.dtype, dtype)
                validate_checkpoint(checkpoint)

    def test_amortizer_formula_and_matching_dimensions(self):
        self.attach_amortizer()
        checkpoint = self.load(dtype=torch.float64)
        self.assertFalse(checkpoint.amortizer.training)
        self.assertFalse(any(p.requires_grad for p in checkpoint.amortizer.parameters()))
        xt = torch.tensor([[0.2, -0.3], [0.4, 0.1]], dtype=torch.float64, requires_grad=True)
        t = xt.new_tensor([0.0, 0.75])
        predicted = checkpoint.initial_guess(xt, t)
        expected = xt + t[:, None] * checkpoint.amortizer(torch.column_stack((xt, t)))
        torch.testing.assert_close(predicted, expected, rtol=0, atol=0)
        torch.testing.assert_close(predicted[0], xt[0], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(predicted.sum(), xt)[0]).all())
        with self.assertRaises(ValueError):
            checkpoint.initial_guess(xt[:, :1], t)

        self.export["amortizer"]["0.weight"] = torch.zeros((64, 4))
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            self.load()
        self.export.pop("amortizer")
        with self.assertRaisesRegex(ValueError, "amortizer presence"):
            self.load()

    def test_nonfinite_state_and_dtype_conversion_overflow(self):
        tensor = self.export["model"]["Wzs.0.weight"]
        tensor[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.load()
        self.export["model"]["Wzs.0.weight"] = torch.full(tensor.shape, 1e100, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "overflows"):
            self.load(dtype=torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_device_and_dtype(self):
        self.attach_amortizer()
        for dtype in (torch.float32, torch.float64):
            checkpoint = self.load(device="cuda", dtype=dtype)
            for module in (checkpoint.model, checkpoint.amortizer):
                for parameter in module.parameters():
                    self.assertEqual(parameter.device.type, "cuda")
                    self.assertEqual(parameter.dtype, dtype)
            validate_checkpoint(checkpoint)
