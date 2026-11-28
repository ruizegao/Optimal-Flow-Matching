"""Portable adapters for the published Gaussian production inverse settings."""

from dataclasses import dataclass
from time import perf_counter

import torch

from ofmsrc.inverse import NesterovInvParams, TorchlbfgsInvParams, ofm_inverse

METHODS = ("plain", "wolfe", "retry", "mlp", "mlp-retry", "nesterov")
AMORTIZED = {"mlp", "mlp-retry"}
LBFGS_TOLERANCE = 0.01
LBFGS_CAP = 10
RETRY_DISPLACEMENT = 25.0
NESTEROV_CAP = 300
VELOCITY_TOLERANCE = 0.1
PROBE_COUNT = 15
HESSIAN_CHUNK = 128


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def estimate_smoothness(model, xt):
    points = torch.cat((xt[:PROBE_COUNT], torch.zeros_like(xt[:1])))
    hessians = torch.cat([model.hessian_nograd(p).squeeze(1) for p in points.split(HESSIAN_CHUNK)])
    if not hessians.isfinite().all().item():
        raise FloatingPointError("Non-finite Hessian in Nesterov smoothness estimate")
    return max(2 * torch.linalg.eigvalsh(hessians)[..., -1].max().item(), 1e-6)


@dataclass
class ProductionSolve:
    initial: torch.Tensor
    z: torch.Tensor | None
    row_status: list[str]
    work: dict


def solve_production(checkpoint, method, xt, t):
    if method not in METHODS:
        raise ValueError(f"Unknown Gaussian production method {method!r}")
    if method in AMORTIZED and checkpoint.amortizer is None:
        raise ValueError("A matching trained amortizer is required")
    work = {"solver_seconds": None, "warm_start_seconds": None, "smoothness_seconds": None}
    initial = xt
    stats = {}
    error = ""
    z = None
    try:
        if method in AMORTIZED:
            synchronize(xt.device)
            started = perf_counter()
            initial = checkpoint.initial_guess(xt, t).detach()
            synchronize(xt.device)
            work["warm_start_seconds"] = perf_counter() - started
        if method == "nesterov":
            synchronize(xt.device)
            started = perf_counter()
            try:
                smoothness = estimate_smoothness(checkpoint.model, xt)
            finally:
                synchronize(xt.device)
                work["smoothness_seconds"] = perf_counter() - started
            work["psi_l"] = smoothness
            work["smoothness_probe_points"] = min(len(xt), PROBE_COUNT) + 1
            params = NesterovInvParams(
                psi_m=0.0, psi_L=smoothness, velocity_tol=VELOCITY_TOLERANCE,
                max_iter=NESTEROV_CAP, report_final_norms=True,
            )
        else:
            params = TorchlbfgsInvParams(
                lbfgs_params={"tolerance_grad": LBFGS_TOLERANCE,
                              "line_search_fn": "strong_wolfe" if method == "wolfe" else None},
                max_iter=LBFGS_CAP, report_final_norms=True, report_solution=True,
                initial_guess=initial if method in AMORTIZED else None,
                wolfe_retry_displacement=RETRY_DISPLACEMENT if method in {"retry", "mlp-retry"} else None,
            )
        synchronize(xt.device)
        started = perf_counter()
        try:
            z = ofm_inverse(checkpoint.model, xt, t, params, stats)
        finally:
            synchronize(xt.device)
            work["solver_seconds"] = perf_counter() - started
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    work["error"] = error
    if z is None:
        return ProductionSolve(initial, None, ["solver_exception"] * len(t), work)
    work["optimizer_iterations"] = stats["inner_iterations"] if method != "nesterov" else None
    if method == "nesterov":
        steps = stats["sample_steps"].tolist()
        work.update(nesterov_rounds=stats["inner_iterations"], nesterov_updates=sum(steps),
                    gradient_evaluation_calls=stats["func_evals"], gradient_samples=stats["gradient_samples"],
                    cap_hit=stats["cap_hit"], nesterov_updates_per_row=steps)
        status = [
            "analytic_zero" if time == 0 else "certificate_met" if certified
            else "row_update_cap" if step == NESTEROV_CAP else "row_uncertified"
            for time, certified, step in zip(t.tolist(), stats["certified"].tolist(), steps)
        ]
    else:
        retried = bool(stats.get("wolfe_retried"))
        last_steps = stats["steps"]
        plain_steps = stats.get("plain_steps", last_steps if method != "wolfe" else 0)
        wolfe_steps = stats.get("wolfe_steps", last_steps if method == "wolfe" else 0)
        work.update(wrapper_calls=plain_steps + wolfe_steps, returned_attempt_wrapper_calls=last_steps,
                    plain_wrapper_calls=plain_steps, wolfe_wrapper_calls=wolfe_steps,
                    closure_evaluations=stats["func_evals"], retry_count=int(retried),
                    cap_hit=max(plain_steps, wolfe_steps) >= LBFGS_CAP,
                    plain_closure_evaluations=stats.get("plain_func_evals", stats["func_evals"] if method != "wolfe" else 0),
                    wolfe_closure_evaluations=stats.get("wolfe_func_evals", stats["func_evals"] if method == "wolfe" else 0),
                    plain_max_displacement=stats.get("plain_max_displacement"))
        # Report the actual starting point for rows excluded by the inherited tiny-time bypass.
        bypass = t < params.t_min
        initial = torch.where(bypass[:, None], xt, initial)
        status = [
            "time_bypass" if skipped else "returned_attempt_cap" if last_steps == LBFGS_CAP
            else "wrapper_stopped"
            for skipped in bypass.tolist()
        ]
    status = ["nonfinite_return" if not finite else label
              for finite, label in zip(z.isfinite().all(dim=1).tolist(), status)]
    return ProductionSolve(initial, z, status, work)
