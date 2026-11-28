"""Experimental selective and whole-batch L-BFGS refinement."""
from dataclasses import dataclass
import math
from time import perf_counter

import torch

from ofmsrc.inverse import TorchlbfgsInvParams, ofm_inverse

from .accuracy_policy import assess
from .production import LBFGS_CAP, LBFGS_TOLERANCE, ProductionSolve, RETRY_DISPLACEMENT, synchronize


@dataclass(frozen=True)
class RefinementBudget:
    rounds: int = 2
    wrapper_calls: int = 4
    closure_evaluations: int = 100
    gradient_samples: int = 1000
    gradient_samples_per_row: int | None = None

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in
               (self.rounds, self.wrapper_calls, self.closure_evaluations, self.gradient_samples)):
            raise ValueError("Work budgets must be nonnegative integers")
        per_row = self.gradient_samples_per_row
        if per_row is not None and (type(per_row) is not int or per_row < 0):
            raise ValueError("Work budgets must be nonnegative integers")


def sample_allowance(budget, batch_rows):
    """Resolve the refinement allowance before selecting any subset."""
    per_row = budget.gradient_samples_per_row
    return budget.gradient_samples if per_row is None else per_row * batch_rows


def timed(device, action):
    synchronize(device)
    start = perf_counter()
    try:
        result = action()
    finally:
        synchronize(device)
    return result, perf_counter() - start


def lbfgs_attempt(model, xt, t, initial, *, cap, tolerance, wolfe=False, max_eval=None):
    options = {"tolerance_grad": tolerance, "line_search_fn": "strong_wolfe" if wolfe else None}
    if max_eval is not None:
        options["max_eval"] = max(1, max_eval)
        options["max_iter"] = min(20, max(1, max_eval))
    params = TorchlbfgsInvParams(lbfgs_params=options, max_iter=cap, initial_guess=initial)
    if wolfe:
        params.t_min = 0.0  # caller excludes exact zero
    stats = {}
    z, elapsed = timed(xt.device, lambda: ofm_inverse(model, xt, t, params, stats))
    eligible = int(stats["n_eligible"])
    closures = int(stats["func_evals"])
    # Inherited final residual differentiates once over the eligible batch.
    gradient_calls = closures + int(eligible > 0)
    work = dict(wrapper_calls=stats["steps"], closure_evaluations=closures,
                optimizer_iterations=stats["inner_iterations"], gradient_calls=gradient_calls,
                gradient_samples=eligible * gradient_calls, solver_seconds=elapsed, eligible_rows=eligible)
    return z, work


def initial_solve(checkpoint, xt, t, *, tolerance=LBFGS_TOLERANCE, cap=LBFGS_CAP):
    initial, warm = timed(xt.device, lambda: checkpoint.initial_guess(xt, t).detach())
    nonfinite = ~initial.isfinite().all(dim=1)
    initial = torch.where(nonfinite[:, None], xt, initial)
    bypass = t < TorchlbfgsInvParams().t_min
    initial = torch.where(bypass[:, None], xt, initial)
    z, work = lbfgs_attempt(checkpoint.model, xt, t, initial, cap=cap, tolerance=tolerance)
    statuses = ["time_bypass" if skip else "initial_return" if finite else "nonfinite_return"
                for skip, finite in zip(bypass.tolist(), z.isfinite().all(dim=1).tolist())]
    return ProductionSolve(initial, z, statuses, work | {
        "warm_start_seconds": warm, "warm_start_restarts": int(nonfinite.sum().item())})


def selective_solve(checkpoint, xt, t, policy, budget=RefinementBudget(), *,
                    whole_batch=False, displacement_limit=RETRY_DISPLACEMENT,
                    initial_tolerance=LBFGS_TOLERANCE, initial_cap=LBFGS_CAP,
                    restart="current"):
    """Refine assessed rows while preserving accepted coordinates in original order."""
    if restart not in {"current", "xt"}:
        raise ValueError("Refinement restart must be current or xt")
    if type(initial_cap) is not int or initial_cap < 1 or not math.isfinite(initial_tolerance) or initial_tolerance <= 0:
        raise ValueError("Initial solve requires a positive tolerance and wrapper cap")
    if displacement_limit is not None and (not math.isfinite(displacement_limit) or displacement_limit <= 0):
        raise ValueError("Displacement safeguard must be positive or disabled")
    synchronize(xt.device)
    started = perf_counter()
    first = initial_solve(checkpoint, xt, t, tolerance=initial_tolerance, cap=initial_cap)
    limits = dict(wrapper_calls=budget.wrapper_calls, closure_evaluations=budget.closure_evaluations,
                  gradient_samples=sample_allowance(budget, len(xt)))
    z = torch.where((t == 0)[:, None], xt, first.z)
    original = z.clone()
    assessment, initial_assessment_seconds = timed(xt.device, lambda: assess(checkpoint.model, xt, t, z, policy))
    initial_status = assessment.status.copy()
    initial_residual = assessment.residual.tolist()
    initial_assessment = dict(gradient_calls=assessment.gradient_calls, gradient_samples=assessment.gradient_samples,
                              seconds=initial_assessment_seconds)
    totals = {k: 0 for k in ("wrapper_calls", "closure_evaluations", "optimizer_iterations",
                             "gradient_calls", "gradient_samples", "solver_seconds")}
    rounds = []
    termination = "round_budget"

    for _ in range(budget.rounds):
        if assessment.accepted.all():
            termination = "all_accepted"
            break
        eligible = (t > 0) & ((t < 1) | (policy.kind == "fixed"))
        unresolved = ~assessment.accepted & eligible
        if not unresolved.any():
            termination = "no_refinable_rows"
            break
        if any(totals[k] >= limits[k] for k in ("wrapper_calls", "closure_evaluations", "gradient_samples")):
            termination = "work_budget"
            break
        selected = (eligible if whole_batch else unresolved).nonzero().flatten()
        x_sub, t_sub = xt[selected], t[selected]
        current = z[selected]
        nonfinite = ~current.isfinite().all(dim=1)
        safety = torch.zeros_like(nonfinite)
        if not rounds and displacement_limit is not None:
            safety = unresolved[selected] & ~nonfinite & ((current - x_sub).norm(dim=1) > displacement_limit)
        requested_restart = unresolved[selected] & ~nonfinite & ~safety & (restart == "xt")
        restarted = nonfinite | safety | requested_restart
        start = torch.where(restarted[:, None], x_sub, current)
        cap = min(budget.wrapper_calls - totals["wrapper_calls"], 1)
        closure_remaining = budget.closure_evaluations - totals["closure_evaluations"]
        samples_remaining = limits["gradient_samples"] - totals["gradient_samples"]
        eval_hint = min(closure_remaining, max(1, samples_remaining // len(selected) - 2))
        tolerance = max(torch.finfo(xt.dtype).tiny, min(policy.threshold, 1e-7))
        try:
            trial, solve_work = lbfgs_attempt(checkpoint.model, x_sub, t_sub, start, cap=cap,
                                             tolerance=tolerance, wolfe=True, max_eval=eval_hint)
        except (RuntimeError, FloatingPointError) as exc:
            rounds.append(dict(selected=selected.tolist(), error=f"{type(exc).__name__}: {exc}",
                               nonfinite_restarts=int(nonfinite.sum()), safety_restarts=int(safety.sum())))
            termination = "refinement_exception_unmeasured_work"
            break
        trial_accuracy, assessment_seconds = timed(
            xt.device, lambda: assess(checkpoint.model, x_sub, t_sub, trial, policy))
        current_r, current_q = assessment.residual[selected], assessment.objective[selected]
        valid = trial_accuracy.residual.isfinite() & trial_accuracy.objective.isfinite()
        improve = (trial_accuracy.residual < current_r) & (
            trial_accuracy.objective <= current_q + assessment.objective_allowance[selected]
            + trial_accuracy.objective_allowance)
        replace = unresolved[selected] & valid & (improve | ~current_r.isfinite() | ~current_q.isfinite())
        indices = selected[replace]
        z[indices] = trial[replace]
        for field in ("residual", "objective", "objective_allowance", "roundoff_scale", "accepted"):
            getattr(assessment, field)[indices] = getattr(trial_accuracy, field)[replace]
        for i, j in zip(indices.tolist(), replace.nonzero().flatten().tolist()):
            assessment.status[i] = trial_accuracy.status[j]
        for key in totals:
            totals[key] += solve_work[key]
        totals["gradient_calls"] += trial_accuracy.gradient_calls
        totals["gradient_samples"] += trial_accuracy.gradient_samples
        rounds.append(dict(selected=selected.tolist(), **solve_work,
                           requested_restarts=int(requested_restart.sum()),
                           restart_solver_gradient_samples=int(restarted.sum()) * solve_work["gradient_calls"],
                           assessment_seconds=assessment_seconds,
                           assessment_gradient_calls=trial_accuracy.gradient_calls,
                           assessment_gradient_samples=trial_accuracy.gradient_samples,
                           nonfinite_restarts=int(nonfinite.sum()), safety_restarts=int(safety.sum()),
                           newly_accepted=int(assessment.accepted[indices].sum()), replaced=int(replace.sum()),
                           nonfinite_trials=int((~valid).sum()), unresolved=int((~assessment.accepted).sum())))
        if not replace.any() and not safety.any():
            termination = "no_improvement"
            break
    if assessment.accepted.all():
        termination = "all_accepted"
    elif termination == "round_budget" and any(
        totals[k] >= limits[k] for k in ("wrapper_calls", "closure_evaluations", "gradient_samples")
    ):
        termination = "work_budget"
    synchronize(xt.device)
    elapsed = perf_counter() - started
    solver_seconds = first.work["solver_seconds"] + totals["solver_seconds"]
    work = dict(initial=first.work, initial_assessment=initial_assessment, refinement=totals, rounds=rounds,
                initial_tolerance=initial_tolerance, initial_cap=initial_cap, restart_mode=restart,
                refinement_limits=limits,
                restart_solver_gradient_samples=sum(r.get("restart_solver_gradient_samples", 0) for r in rounds),
                termination=termination, unresolved=int((~assessment.accepted).sum()),
                initial_status=initial_status, initial_residual=initial_residual, initial_coordinates=original.tolist(),
                final_residual=assessment.residual.tolist(), target=assessment.target.tolist(),
                roundoff_scale=assessment.roundoff_scale.tolist(), accepted=assessment.accepted.tolist(),
                solver_seconds=solver_seconds, warm_start_seconds=first.work["warm_start_seconds"],
                assessment_seconds=initial_assessment_seconds + sum(r.get("assessment_seconds", 0) for r in rounds),
                end_to_end_seconds=elapsed, assessment_and_management_seconds=max(
                    0., elapsed - solver_seconds - first.work["warm_start_seconds"]),
                overshoot={k: max(0, totals[k] - limits[k])
                           for k in ("closure_evaluations", "gradient_samples")})
    for k in ("wrapper_calls", "closure_evaluations", "optimizer_iterations", "gradient_calls", "gradient_samples"):
        work[k] = first.work[k] + totals[k] + initial_assessment.get(k, 0)
    return ProductionSolve(first.initial, z, assessment.status, work)
