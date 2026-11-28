"""Thin adapters around the inherited OFM L-BFGS implementation."""

import time

import torch

from ofmsrc.inverse import TorchlbfgsInvParams, ofm_inverse

METHODS = {"plain": None, "strong_wolfe": "strong_wolfe"}
OPTIMIZER_MAX_ITER = 20
OPTIMIZER_MAX_EVAL = 25
CHANGE_TOLERANCE = 1e-9


def solve(model, rhs, t, method, tolerance, cap):
    params = TorchlbfgsInvParams(
        lbfgs_params={
            "line_search_fn": METHODS[method],
            "tolerance_grad": tolerance,
            "tolerance_change": CHANGE_TOLERANCE,
            "max_iter": OPTIMIZER_MAX_ITER,
            "max_eval": OPTIMIZER_MAX_EVAL,
        },
        max_iter=cap,
        init_method="Xt",
        record_steps=True,
        t_min=0.0,
    )
    stats = {}
    started = time.perf_counter()
    if t == 0:
        z = rhs.clone()
        return z, {
            "termination": "analytic_zero_time",
            "wrapper_calls": 0,
            "optimizer_iterations": 0,
            "closure_evaluations": 0,
            "diagnostic_evaluations": 0,
            "final_solver_residual_evaluations": 0,
            "wall_seconds": time.perf_counter() - started,
            "loop_seconds_excluding_trace": 0.0,
            "terminal_residual_flat": False,
            "error": "",
        }

    try:
        z = ofm_inverse(model, rhs[None, :], rhs.new_tensor([t]), params, stats)[0]
    except (RuntimeError, FloatingPointError) as exc:
        return None, {
            "termination": "solver_exception",
            "wall_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }
    elapsed = time.perf_counter() - started
    history = stats["step_n_iter"]
    residual_history = stats["step_stats"][:, 0]
    flat = len(residual_history) >= 3 and residual_history[-1] == residual_history[-2] == residual_history[-3]
    if not torch.isfinite(z).all():
        termination = "nonfinite_iterate"
        z = None
    elif history[-1] == history[-2]:
        termination = "no_optimizer_iteration_advance"
    else:
        termination = "wrapper_cap"

    return z, {
        "termination": termination,
        "wrapper_calls": stats["steps"],
        "optimizer_iterations": stats["inner_iterations"],
        "closure_evaluations": stats["func_evals"],
        "diagnostic_evaluations": len(history),
        "final_solver_residual_evaluations": 1,
        "wall_seconds": elapsed,
        "loop_seconds_excluding_trace": stats["time"],
        "terminal_residual_flat": bool(flat),
        "error": "",
    }
