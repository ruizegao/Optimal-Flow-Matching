"""Protected loader and small diagnostics for published Eight Gaussians exports."""

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import pickle

import torch
from torch import nn

from ofmsrc.icnn import ICNN2CPF

DIMENSION = 2
AMORTIZED_METHODS = frozenset({"mlp", "mlp-retry"})
METHODS = AMORTIZED_METHODS | {
    "plain", "wolfe", "retry", "restricted", "restricted-wolfe", "cap1000", "nesterov"
}


@dataclass(frozen=True)
class GaussianCheckpoint:
    model: ICNN2CPF
    amortizer: nn.Sequential | None
    config: dict
    next_iteration: int

    def initial_guess(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return the saved warm-start rule, or the inherited default start."""
        if xt.ndim != 2 or xt.shape[1] != DIMENSION or t.shape != (len(xt),):
            raise ValueError("Expected xt shaped (batch, 2) and t shaped (batch,)")
        if self.amortizer is None:
            return xt.clone()
        times = t[:, None]
        return xt + times * self.amortizer(torch.cat((xt, times), dim=1))


def _integer(mapping: Mapping, field: str, minimum: int) -> int:
    value = mapping.get(field)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _load_state(module: nn.Module, state: object, field: str) -> None:
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"{field} must be a nonempty state dictionary")
    dtype = next(module.parameters()).dtype
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{field} must map string keys to tensors")
        if tensor.layout != torch.strided or tensor.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"{field}.{name} must be a dense float32 or float64 tensor")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"{field}.{name} contains nonfinite values")
        if tensor.dtype != dtype:
            # Detect overflow before strict loading casts into the destination module.
            if not torch.isfinite(tensor.to(dtype=dtype)).all().item():
                raise ValueError(f"{field}.{name} overflows at the requested dtype")
    module.load_state_dict(state, strict=True)


def load_gaussian_checkpoint(
    path: str | Path, *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
) -> GaussianCheckpoint:
    """Load a published Gaussian export without permitting arbitrary pickle objects."""
    export = torch.load(path, map_location="cpu", weights_only=True)
    return reconstruct_gaussian_checkpoint(export, device=device, dtype=dtype)


def reconstruct_gaussian_checkpoint(
    export: Mapping, *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
) -> GaussianCheckpoint:
    """Strictly reconstruct a live model from a protected-loaded state mapping."""
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"} or dtype not in (torch.float32, torch.float64):
        raise ValueError("Use a CPU or CUDA device and float32 or float64 dtype")
    if not isinstance(export, Mapping) or not isinstance(export.get("config"), Mapping):
        raise ValueError("Expected a published export with a config mapping")
    config = dict(export["config"])
    if config.get("ffhq_data") is not None:
        raise ValueError("Expected a Gaussian export, received an FFHQ configuration")
    method = config.get("method")
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("config.method must name a published Gaussian solver")
    width = _integer(config, "width", 1)
    batch_size = _integer(config, "batch_size", 1)
    iteration = _integer(export, "next_iteration", 0)
    has_amortizer = "amortizer" in export
    if has_amortizer != (method in AMORTIZED_METHODS):
        raise ValueError(f"amortizer presence does not match method {method}")

    # Constructors initialize parameters before loading. Preserve the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = ICNN2CPF(
            dim=DIMENSION, dimh=width, num_hidden_layers=2, batch_size=batch_size,
            actnorm_initialized=True,
        ).to(dtype=dtype)
        amortizer = None
        if has_amortizer:
            amortizer = nn.Sequential(
                nn.Linear(DIMENSION + 1, 64), nn.SiLU(),
                nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, DIMENSION),
            ).to(dtype=dtype)

    _load_state(model, export.get("model"), "model")
    model = model.to(device=device).eval().requires_grad_(False)
    if amortizer is not None:
        _load_state(amortizer, export["amortizer"], "amortizer")
        amortizer = amortizer.to(device=device).eval().requires_grad_(False)
    return GaussianCheckpoint(model, amortizer, config, iteration)


def validate_checkpoint(checkpoint: GaussianCheckpoint) -> dict:
    """Check local derivatives on a fixed three-point batch without running inversion."""
    model = checkpoint.model
    modules = [model] if checkpoint.amortizer is None else [model, checkpoint.amortizer]
    parameters = [p for module in modules for p in module.parameters()]
    before = [{key: tensor.clone() for key, tensor in module.state_dict().items()} for module in modules]
    points = parameters[0].new_tensor([[-0.5, 0.25], [0.2, -0.3], [0.3, 0.4]]).requires_grad_()
    potential = model(points)
    gradient = model.push(points)
    hessian = model.hessian_nograd(points.detach()).squeeze(1)
    times = points.new_tensor([0.0, 0.5, 0.95])
    guess = checkpoint.initial_guess(points, times)
    if (potential.shape, gradient.shape, hessian.shape, guess.shape) != (
        (3, 1), (3, 2), (3, 2, 2), (3, 2)
    ):
        raise ValueError("Unexpected potential, gradient, Hessian, or warm-start shape")
    if not all(torch.isfinite(value).all().item() for value in (potential, gradient, hessian, guess)):
        raise ValueError("Evaluation produced nonfinite values")

    asymmetry = (hessian - hessian.mT).abs().max().item()
    minimum_eigenvalue = torch.linalg.eigvalsh((hessian + hessian.mT) / 2).min().item()
    tolerance = 1e-5 if points.dtype == torch.float32 else 1e-10
    if asymmetry > tolerance or minimum_eigenvalue < -tolerance:
        raise ValueError(f"Sampled Hessian check failed: asymmetry={asymmetry}, min eigenvalue={minimum_eigenvalue}")
    if not torch.equal(guess[0], points[0]):
        raise ValueError("Warm start must agree with xt at time zero")
    after = [module.state_dict() for module in modules]
    if any(p.requires_grad or p.grad is not None for p in parameters) or not all(
        current.keys() == original.keys() and all(torch.equal(current[k], v) for k, v in original.items())
        for current, original in zip(after, before)
    ):
        raise ValueError("Checkpoint state changed or model parameters were not frozen")

    return {
        "hessian_max_asymmetry": asymmetry,
        "sampled_min_hessian_eigenvalue": minimum_eigenvalue,
        "hessian_absolute_tolerance": tolerance,
        "max_warm_start_displacement": (guess - points).norm(dim=1).max().item(),
        "potential_shape": list(potential.shape),
        "gradient_shape": list(gradient.shape),
        "hessian_shape": list(hessian.shape),
        "warm_start_shape": list(guess.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    args = parser.parse_args()
    torch.set_num_threads(2)
    failed = False
    for path in args.paths:
        report = {"path": str(path), "device": args.device, "dtype": args.dtype}
        try:
            with path.open("rb") as stream:
                report["sha256"] = file_digest(stream, "sha256").hexdigest()
            checkpoint = load_gaussian_checkpoint(path, device=args.device, dtype=getattr(torch, args.dtype))
            report.update(
                config=checkpoint.config, next_iteration=checkpoint.next_iteration,
                amortizer=checkpoint.amortizer is not None,
                **validate_checkpoint(checkpoint),
            )
            report["status"] = "pass"
        except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
            report.update(status="fail", error=f"{type(exc).__name__}: {exc}")
            failed = True
        print(json.dumps(report), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
