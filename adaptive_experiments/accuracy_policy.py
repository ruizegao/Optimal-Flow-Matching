"""Deployable OFM accuracy assessments using coordinates and potential derivatives."""
from dataclasses import dataclass
import math

import torch

from .fidelity import EPS


@dataclass(frozen=True)
class AccuracyPolicy:
    kind: str
    threshold: float

    def __post_init__(self):
        if self.kind not in {"fixed", "time_scaled"} or not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("Choose fixed or time_scaled with a positive finite threshold")


@dataclass
class Assessment:
    residual: torch.Tensor
    target: torch.Tensor
    objective: torch.Tensor
    objective_allowance: torch.Tensor
    roundoff_scale: torch.Tensor
    accepted: torch.Tensor
    status: list[str]
    gradient_calls: int
    gradient_samples: int


def assess(model, xt, t, z, policy: AccuracyPolicy):
    """Evaluate native derivatives, promoting the residual algebra to float64."""
    if xt.ndim != 2 or z.shape != xt.shape or t.shape != (len(xt),):
        raise ValueError("Expected matching coordinate batches and one time per row")
    if not xt.isfinite().all() or not ((t >= 0) & (t <= 1)).all():
        raise ValueError("Inputs must be finite with times in [0, 1]")
    times = t.double()
    endpoint = (times == 1) & (policy.kind == "time_scaled")
    target = torch.full_like(times, policy.threshold)
    if policy.kind == "time_scaled":
        target = (times + EPS) * (1 - times) * (policy.threshold / 2)
    objective, residual, allowance, floor = (torch.full_like(times, torch.nan) for _ in range(4))
    finite = z.isfinite().all(dim=1)
    exact = (times == 0) & finite & (z == xt).all(dim=1)
    residual[exact] = 0
    objective[exact] = -0.5 * xt[exact].double().square().sum(dim=1)
    use = finite & (times > 0)
    count = int(use.sum().item())
    if count:
        with torch.enable_grad():
            point = z[use].detach().requires_grad_()
            value = model(point).reshape(-1)
            push, = torch.autograd.grad(value.sum(), point)
        p, g, x, s = point.detach().double(), push.detach().double(), xt[use].double(), times[use, None]
        r = torch.where(s < .5, (p - x) + s * (g - p), (g - x) + (1 - s) * (p - g))
        residual[use] = r.norm(dim=1)
        eps = torch.finfo(xt.dtype).eps
        floor[use] = 4 * eps * ((1 - s) * p.abs() + s * g.abs() + x.abs()).norm(dim=1)
        terms = torch.cat((s * value.detach().double()[:, None], (1 - s) * p.square() / 2, -x * p), dim=1)
        objective[use] = terms.sum(dim=1)
        allowance[use] = 8 * eps * terms.abs().sum(dim=1)
    valid = residual.isfinite() & objective.isfinite()
    accepted = exact | (use & ~endpoint & valid & (target > 0) & (residual <= target))
    statuses = []
    for is_exact, is_finite, is_endpoint, is_valid, passed, threshold, scale in zip(
        exact.tolist(), finite.tolist(), endpoint.tolist(), valid.tolist(), accepted.tolist(),
        target.tolist(), floor.tolist(),
    ):
        statuses.append(
            "analytic_zero" if is_exact else "nonfinite_coordinates" if not is_finite else
            "exact_one_uncertified" if is_endpoint else "invalid_residual_or_objective" if not is_valid else
            ("stationarity_met" if policy.kind == "fixed" else "velocity_bound_met") if passed else
            "precision_limited" if threshold <= 0 or threshold <= scale else "residual_above_threshold"
        )
    return Assessment(residual, target, objective, allowance, floor, accepted, statuses, int(count > 0), count)
