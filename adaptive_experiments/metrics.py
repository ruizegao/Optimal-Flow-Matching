"""Measurements relative to the float64 linear solve."""

import torch

VELOCITY_EPSILON = 1e-5


def problem_metrics(hessian, rhs, reference, t):
    eig = torch.linalg.eigvalsh(hessian)
    minimum = eig[0].item()
    maximum = eig[-1].item()
    return {
        "hessian_min_eigenvalue": minimum,
        "hessian_max_eigenvalue": maximum,
        "hessian_condition": maximum / minimum,
        "guaranteed_curvature": 1 - t,
        "reference_residual_l2": (hessian @ reference - rhs).norm().item(),
    }


def solution_metrics(hessian, rhs, reference, z, t, minimum, tolerance):
    if z is None:
        return {"status": "failed", "converged": False}
    residual = hessian @ z - rhs
    error = z - reference
    norm = error.norm().item()
    reference_norm = reference.norm().item()
    residual_l2 = residual.norm().item()
    residual_inf = residual.abs().max().item()
    if not all(torch.isfinite(x).all() for x in (error, residual)):
        return {"status": "failed", "converged": False}
    converged = residual_inf <= tolerance
    return {
        "status": "converged" if converged else "tolerance_miss",
        "converged": converged,
        "residual_l2": residual_l2,
        "residual_inf": residual_inf,
        "solution_error_l2": norm,
        "relative_solution_error": norm / reference_norm if reference_norm else None,
        "objective_gap_quadratic_form": (0.5 * (error @ hessian @ error)).item(),
        "stabilized_velocity_error": norm / (t + VELOCITY_EPSILON),
        "ofm_v_error": 2 * norm / (t + VELOCITY_EPSILON),
        "solution_bound_spectral": residual_l2 / minimum,
        "solution_bound_guaranteed": residual_l2 / (1 - t),
    }
