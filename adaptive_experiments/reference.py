"""Independent, per-row CPU float64 OFM inverse reference."""

from dataclasses import dataclass, field
import math
from time import perf_counter

import torch
from torch import nn


@dataclass(frozen=True)
class ReferenceOptions:
    residual_tol: float = 1e-11
    solution_bound_tol: float = 1e-8
    velocity_bound_tol: float = 1e-7
    delta: float = 1e-5
    max_iterations: int = 50
    max_backtracks: int = 24
    curvature_floor_ratio: float = 1e-12
    sufficient_decrease: float = 1e-4

    def __post_init__(self):
        positive = (self.residual_tol, self.solution_bound_tol, self.velocity_bound_tol, self.delta)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Accuracy thresholds and delta must be finite and positive")
        if type(self.max_iterations) is not int or self.max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer")
        if type(self.max_backtracks) is not int or self.max_backtracks < 1:
            raise ValueError("max_backtracks must be a positive integer")
        if not 0 < self.curvature_floor_ratio < 1 or not 0 < self.sufficient_decrease < 1:
            raise ValueError("Curvature floor ratio and sufficient decrease must be in (0, 1)")


@dataclass
class ReferenceResult:
    z: torch.Tensor
    status: str = "invalid_input"
    objective: float | None = None
    residual_l2: float | None = None
    residual_inf: float | None = None
    min_eigenvalue: float | None = None
    max_eigenvalue: float | None = None
    condition_number: float | None = None
    solution_bound: float | None = None
    ofm_v_error_bound: float | None = None
    newton_iterations: int = 0
    gradient_evaluations: int = 0
    hessian_evaluations: int = 0
    objective_evaluations: int = 0
    line_search_evaluations: int = 0
    linear_solves: int = 0
    regularized_solves: int = 0
    max_diagonal_shift: float = 0.0
    elapsed_seconds: float = 0.0
    trace: list[dict] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.status in {"accepted_bound", "exact_zero_time"}


def _value_residual(model, z, xt, t):
    # Stable endpoint forms of the same unregularized residual.
    with torch.enable_grad():
        point = z.detach().requires_grad_()
        value = model(point[None, :]).reshape(())
        grad, = torch.autograd.grad(value, point)
    residual = ((z - xt) + t * (grad - z) if t < 0.5
                else (grad - xt) + (1 - t) * (z - grad))
    return t * value.detach() + (1 - t) * z.dot(z) / 2 - xt.dot(z), residual


def _local_hessian(model, z, t, identity):
    with torch.enable_grad():
        potential_hessian = torch.func.hessian(lambda point: model(point[None, :]).reshape(()))(z)
    symmetric = (potential_hessian + potential_hessian.T) / 2
    return t * symmetric + (1 - t) * identity


def solve_reference(
    model: nn.Module, xt: torch.Tensor, t: float, *, initial: torch.Tensor | None = None,
    options: ReferenceOptions = ReferenceOptions(),
    potential_strong_convexity: float = 0.0,
) -> ReferenceResult:
    """Solve one inverse with a frozen CPU float64 scalar potential.

    Supply a positive potential bound only when its global guarantee is known.
    Local eigenvalues describe
    the returned Hessian and are never used as global curvature bounds.
    """
    started = perf_counter()
    if not math.isfinite(potential_strong_convexity) or potential_strong_convexity < 0:
        raise ValueError("Global potential curvature must be finite and nonnegative")
    if model.training or any(
        value.device.type != "cpu" or (value.is_floating_point() and value.dtype != torch.float64)
        or value.requires_grad for value in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("Reference requires a frozen CPU float64 model in eval mode")
    xt = xt.detach().to(device="cpu", dtype=torch.float64)
    z = xt.clone() if initial is None else initial.detach().to(xt).clone()
    if xt.ndim != 1 or not xt.numel() or z.shape != xt.shape:
        raise ValueError("Expected matching nonempty 1D coordinate tensors")
    result = ReferenceResult(z=z)

    if not math.isfinite(t) or not 0 <= t <= 1 or not torch.isfinite(xt).all():
        result.elapsed_seconds = perf_counter() - started
        return result
    elif t == 0:
        # At zero the potential and supplied start are irrelevant.
        result.z = xt.clone()
        value = (-xt.dot(xt) / 2).item()
        result.status = "exact_zero_time" if math.isfinite(value) else "nonfinite_objective"
        result.objective = value if math.isfinite(value) else None
        result.residual_l2 = result.residual_inf = result.solution_bound = result.ofm_v_error_bound = 0.0
        result.min_eigenvalue = result.max_eigenvalue = result.condition_number = 1.0
    elif torch.isfinite(z).all():
        _iterate(model, xt, t, result, options, (1 - t) + t * potential_strong_convexity)
    result.elapsed_seconds = perf_counter() - started
    return result


def _iterate(model, xt, t, result, options, global_curvature):
    identity = torch.eye(xt.numel(), dtype=xt.dtype)

    def evaluate(z):
        result.objective_evaluations += 1
        result.gradient_evaluations += 1
        value, residual = _value_residual(model, z, xt, t)
        return value.item(), residual, residual.norm().item()

    z = result.z
    value, residual, norm = evaluate(z)
    while True:
        if not math.isfinite(value) or not math.isfinite(norm):
            result.status = "nonfinite_value_or_residual"
            return
        result.z = z
        result.objective = value
        result.residual_l2 = norm
        result.residual_inf = residual.abs().max().item()
        if global_curvature > 0:
            result.solution_bound = norm / global_curvature
            result.ofm_v_error_bound = 2 * result.solution_bound / (t + options.delta)

        result.min_eigenvalue = result.max_eigenvalue = result.condition_number = None
        result.hessian_evaluations += 1
        hessian = _local_hessian(model, z, t, identity)
        if not torch.isfinite(hessian).all():
            result.status = "nonfinite_hessian"
            return
        try:
            eigenvalues = torch.linalg.eigvalsh(hessian)
        except torch.linalg.LinAlgError:
            result.status = "eigensolve_failed"
            return
        minimum, maximum = eigenvalues[0].item(), eigenvalues[-1].item()
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            result.status = "nonfinite_spectrum"
            return
        result.min_eigenvalue, result.max_eigenvalue = minimum, maximum
        if minimum > 0:
            result.condition_number = maximum / minimum
        spectrum_scale = max(abs(minimum), abs(maximum))
        roundoff = 32 * torch.finfo(xt.dtype).eps * max(1.0, spectrum_scale)
        if minimum < global_curvature - roundoff:
            result.status = "curvature_violation"
            return
        if norm <= options.residual_tol:
            if global_curvature == 0:
                result.status = "stationary_uncertified" if minimum > 0 else "endpoint_degenerate"
                return
            if (result.solution_bound <= options.solution_bound_tol
                    and result.ofm_v_error_bound <= options.velocity_bound_tol):
                result.status = "accepted_bound"
                return
        if result.newton_iterations == options.max_iterations:
            result.status = "iteration_limit"
            return

        floor = max(torch.finfo(xt.dtype).tiny, options.curvature_floor_ratio * spectrum_scale)
        shift = max(0.0, floor - minimum)
        result.linear_solves += 1
        result.regularized_solves += int(shift > 0)
        result.max_diagonal_shift = max(result.max_diagonal_shift, shift)
        direction, info = torch.linalg.solve_ex(hessian + shift * identity, -residual)
        objective_slope = residual.dot(direction).item()
        merit_slope = residual.dot(hessian @ direction).item()
        if info.item() or not torch.isfinite(direction).all():
            result.status = "linear_solve_failed"
            return
        if not (math.isfinite(objective_slope) and math.isfinite(merit_slope)
                and objective_slope < 0 and merit_slope < 0):
            result.status = "no_descent_direction"
            return
        norm_slope = merit_slope / norm

        for attempt in range(options.max_backtracks):
            alpha = 0.5 ** attempt
            trial = z + alpha * direction
            result.line_search_evaluations += 1
            if not torch.isfinite(trial).all():
                continue
            if torch.equal(trial, z):
                result.status = "stagnation"
                return
            trial_value, trial_residual, trial_norm = evaluate(trial)
            threshold = norm + options.sufficient_decrease * alpha * norm_slope
            if math.isfinite(trial_value) and trial_norm < norm and trial_norm <= threshold:
                result.trace.append({
                    "iteration": result.newton_iterations + 1, "objective_before": value,
                    "objective_after": trial_value, "residual_before": norm,
                    "residual_after": trial_norm, "step_size": alpha,
                    "line_search_trials": attempt + 1, "diagonal_shift": shift,
                })
                z, value, residual, norm = trial, trial_value, trial_residual, trial_norm
                result.newton_iterations += 1
                break
        else:
            result.status = "line_search_limit"
            return
