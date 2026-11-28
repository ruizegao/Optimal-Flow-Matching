"""Numerical and detached implicit-gradient diagnostics at supplied inverse points."""

import math

import torch

EPS = 1e-5
# Relative and directional statistics below this absolute parameter-gradient norm are undefined.
GRADIENT_NORM_FLOOR = 1e-14


def loss_vector(x0, z, t, eps=EPS):
    return 2 * (x0 - z) / (t + eps)


def point_diagnostics(model, x0, xt, t, z, reference=None):
    """Evaluate the original objective in diagnostic precision without rerunning a solver."""
    if z is None or not z.isfinite().all().item():
        return {"finite": False, "diagnostic_status": "missing_or_nonfinite_coordinates"}, None
    point = z.detach().requires_grad_()
    value = model(point[None]).reshape(())
    grad, = torch.autograd.grad(value, point)
    hessian = torch.func.hessian(lambda q: model(q[None]).reshape(()))(point.detach())
    matrix = t * (hessian + hessian.T) / 2 + (1 - t) * torch.eye(len(z), dtype=z.dtype)
    objective = t * value.detach() + (1 - t) * z.dot(z) / 2 - xt.dot(z)
    residual = ((z - xt) + t * (grad - z) if t < 0.5
                else (grad - xt) + (1 - t) * (z - grad))
    v = loss_vector(x0, z, t)
    if not all(q.isfinite().all().item() for q in (objective, residual, matrix, v)):
        return {"finite": False, "diagnostic_status": "nonfinite_diagnostics"}, None

    eig = torch.linalg.eigvalsh(matrix)
    low, high = eig[0].item(), eig[-1].item()
    residual_l2 = residual.norm().item()
    metrics = {
        "finite": True, "diagnostic_status": "ok", "objective": objective.item(),
        "residual_l2": residual_l2, "residual_inf": residual.abs().max().item(),
        "hessian_min_eigenvalue": low, "hessian_max_eigenvalue": high,
        "local_condition_number": high / low if low > 0 else None,
        "global_curvature_lower_bound": 1 - t if t < 1 else None,
        "solution_error_bound": residual_l2 / (1 - t) if t < 1 else None,
        "displacement_l2": (z - xt).norm().item(),
    }
    if reference is not None and reference.accepted:
        metrics.update(solution_error_l2=(z - reference.z).norm().item(),
                       stabilized_velocity_vector_error_l2=2 * (z - reference.z).norm().item() / (t + EPS),
                       objective_gap=objective.item() - reference.objective)
    w, info = torch.linalg.solve_ex(matrix, v)
    if info.item() != 0 or not w.isfinite().all().item():
        metrics["diagnostic_status"] = "ihv_solve_failed"
        return metrics, None
    return metrics, w.detach()


def parameter_gradient(model, z, w):
    """VJP of the potential push, with inverse coordinates and IHV detached."""
    point = z.detach().requires_grad_()
    value = model(point[None]).reshape(())
    push, = torch.autograd.grad(value, point, create_graph=True)
    params = tuple(model.parameters())
    gradients = torch.autograd.grad(push.dot(w.detach()), params, allow_unused=True)
    return torch.cat([torch.zeros_like(p).flatten() if g is None else g.detach().flatten()
                      for p, g in zip(params, gradients)])


def gradient_errors(candidate, reference):
    if candidate is None or reference is None:
        return {"gradient_status": "unavailable"}
    if not (candidate.isfinite().all().item() and reference.isfinite().all().item()):
        return {"gradient_status": "nonfinite"}
    norm_candidate, norm_reference = candidate.norm().item(), reference.norm().item()
    absolute = (candidate - reference).norm().item()
    if not all(map(math.isfinite, (norm_candidate, norm_reference, absolute))):
        return {"gradient_status": "nonfinite"}
    valid_relative = norm_reference > GRADIENT_NORM_FLOOR
    valid_cosine = valid_relative and norm_candidate > GRADIENT_NORM_FLOOR
    return {
        "gradient_status": "ok" if valid_cosine else "negligible_gradient_norm",
        "candidate_gradient_l2": norm_candidate, "reference_gradient_l2": norm_reference,
        "gradient_error_l2": absolute, "gradient_relative_l2": absolute / norm_reference if valid_relative else None,
        "gradient_cosine": (candidate / norm_candidate).dot(reference / norm_reference).clamp(-1, 1).item()
        if valid_cosine else None,
    }
