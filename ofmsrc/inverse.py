import numpy as np
import torch
from tqdm import tqdm
from .icnn import GradNNGeneric
from IPython.display import clear_output
import torch.nn.functional as F
from .tools import freeze_context
from typing import Optional, Dict, Type
from dataclasses import dataclass, field, replace
import math
import time

###################
# ORACLE
###########

#TODO

###################
# PARAMETERS
############

@dataclass
class InvMethodParamsGeneric:

    @property
    def name(self):
        raise NotImplementedError()

    verbose: bool = False
    report_final_norms: bool = False

@dataclass
class TorchoptimInvParams(InvMethodParamsGeneric):

    @property
    def name(self):
        return 'torchoptim'

    optim_cls: Type[torch.optim.Optimizer] = torch.optim.Adam # optimizer class to use
    lr: float = 0.1 # learning rate of Adam optimizer
    max_iter: int = 1000 # max iteration steps
    grad_tol: float = 1e-5 # (batch-averaged) grad norm stopping criteria
    grad_tol_max: Optional[float] = 1e-5 # (batch-max) grad norm stopping criteria
    t_min: float = 1e-5 # threshold to prevent inverting X_t with t < t_min
    optim_params: Dict = field(default_factory=lambda: {}) # additional parameters of optimizer
    init_method: str = 'Xt'

@dataclass
class TorchlbfgsInvParams(InvMethodParamsGeneric):

    @property
    def name(self):
        return 'torchlbfgs'
    
    lbfgs_params: Dict = field(default_factory= lambda: {
        'tolerance_grad': 1e-4
    }) # additional parameters of LBFGS optimizer
    t_min: float = 1e-5 # threshold to prevent inverting X_t with t < t_min
    init_method: str = 'Xt'
    max_iter: int = 50
    record_steps: bool = False # record the residual after every outer step (costs one extra grad eval per step)
    initial_guess: Optional[torch.Tensor] = None  # one starting point per row of Xt
    wolfe_retry_displacement: Optional[float] = None  # retry if any returned point is farther from Xt
    report_solution: bool = False  # add the detached full-batch result to stats

@dataclass(kw_only=True)
class NesterovInvParams(InvMethodParamsGeneric):
    psi_L: float
    velocity_tol: float
    max_iter: int
    psi_m: float = 0.
    record_steps: bool = False

    def __post_init__(self):
        if not 0. <= self.psi_m <= self.psi_L < math.inf:
            raise ValueError("Require finite curvature bounds with 0 <= psi_m <= psi_L")
        if not 0. < self.velocity_tol < math.inf or self.max_iter < 0:
            raise ValueError("Require a positive finite velocity_tol and a nonnegative max_iter")

    @property
    def name(self):
        return 'nesterov'

@dataclass
class ManualInvParams(InvMethodParamsGeneric):
    
    @property
    def name(self):
        return 'manual'

    double_precision: bool = False
    max_iter: int = 1000
    grad_tol: float = 1e-5
    no_progress_stop: int = 5
    no_progress_tol: float = 1e-8
    min_lambda: float = 1e-8
    lr_base: float = 1.0
    lambda_corrector: float = 1e-6

###################
# functions
###############

def FUNC(D, Z0, Xt, t):
    return t * D(Z0) - (Z0 * Xt).sum(-1).view(-1, 1) + (1. - t) * (Z0 * Z0).sum(-1).view(-1, 1) / 2.

def FUNC_grad(D, Z0, Xt, t):
    return t * D.push_nograd(Z0) - Xt + (1. - t) * Z0

def FUNC_grad_norm(D, Z0, Xt, t):
    return torch.norm(FUNC_grad(D, Z0, Xt, t).detach(), dim=-1)

###################
# SOLVERS
###########

def ofm_inverse_manual(
    D: GradNNGeneric,
    Xt: torch.Tensor,
    t: torch.Tensor,
    params: ManualInvParams,
    stats: Dict = dict()
):  
    assert t.size(0) == Xt.size(0)
    assert len(t.shape) == 2
    assert t.size(1) == 1
    
    t_strt = time.perf_counter()

    if params.double_precision:
        D = D.double()
    
    t = t.clone()
    Xs_curr = Xt.clone()
    if params.double_precision:
        Xs_curr = Xs_curr.double()
        t = t.double()
    Xs_prev = Xs_curr.clone()
    Xs_prev.detach_()
    lr_base = params.lr_base
    j = 0
    max_grad_norm_history = []
    mask = torch.arange(0, Xs_curr.size(0), dtype=int)
    while True:
        _Xs_prev = Xs_prev[mask] # we optimize
        _Xs_prev.requires_grad_(True) 
        _Xs_curr = Xs_curr[mask] # reference
        _t = t[mask]
        _grad = FUNC_grad(D, _Xs_prev, _Xs_curr, _t).detach()
        prev_grad_norms = torch.norm(_grad, dim=-1)
        _lambdas = (lr_base / torch.sqrt(prev_grad_norms + params.lambda_corrector)).view(-1, 1)
        while True:
            _new_Xs = _Xs_prev - _lambdas * _grad
            curr_grad_norms = FUNC_grad_norm(D, _new_Xs, _Xs_curr, _t)
            diff = prev_grad_norms - curr_grad_norms
            if torch.sum(diff <= 0.) == 0:
                break
            if torch.min(_lambdas) < params.min_lambda:
                break
            _lambdas[diff <= 0.] *= 0.5

        _Xs_prev = _Xs_prev - _lambdas * _grad
        final_grad_norms = FUNC_grad_norm(D, _Xs_prev, _Xs_curr, _t)
        max_grad_norm_history.append(final_grad_norms.max().item())
        acheve_mask = (final_grad_norms < params.grad_tol).cpu()
        Xs_prev[mask] = _Xs_prev.detach()
        mask = mask[~acheve_mask]
        # print(len(mask))
        if len(mask) == 0:
            if params.verbose:
                print('--------------------------')
                print('Inverse Manual summary')
                print('n_iters: {}'.format(j))
                print('max grad diff: ', FUNC_grad_norm(D, Xs_prev, Xs_curr, t).max().item())
                print('--------------------------')
            break
        if j > params.max_iter:
            if params.verbose:
                print('--------------------------')
                print('Inverse Manual summary')
                print('n_iters: {}'.format(j))
                print('stopped since max_iter acheved')
                print('N not converged: ', len(mask))
                print('max grad diff: ', FUNC_grad_norm(D, Xs_prev, Xs_curr, t).max().item())
                print('--------------------------')
            break
        if j > params.no_progress_stop:
            if np.max(max_grad_norm_history[-params.no_progress_stop:]) - np.min(max_grad_norm_history[-params.no_progress_stop:]) < params.no_progress_tol:
                if params.verbose:
                    print('--------------------------')
                    print('Inverse Manual summary')
                    print('n_iters: {}'.format(j))
                    print('stopped since no progress acheved')
                    print('N not acheved: ', len(mask))
                    print('max grad diff: ', FUNC_grad_norm(D, Xs_prev, Xs_curr, t).max().item())
                    print('--------------------------')
                break
        j += 1
    stats['time'] = time.perf_counter() - t_strt
    stats['steps'] = j
    stats['converged'] = float(len(Xs_prev) - len(mask))/float(len(Xs_prev))
    fin_norms = FUNC_grad_norm(D, Xs_prev, Xs_curr, t)
    if params.report_final_norms:
        stats['norms'] = fin_norms
    stats['norms_max'] = fin_norms.max().item()
    stats['norms_mean'] = fin_norms.mean().item()
    Xs_prev = Xs_prev.detach()
    if params.double_precision:
        Xs_prev = Xs_prev.float()
        D = D.float()
    return Xs_prev

def ofm_inverse_torchlbfgs(
        model: GradNNGeneric,
        Xt: torch.Tensor,
        t: torch.Tensor,
        params: TorchlbfgsInvParams,
        stats: Optional[Dict] = None,
):
    assert t.shape == (Xt.size(0), 1)
    if stats is None:
        stats = {}
    if params.initial_guess is not None and params.initial_guess.shape != Xt.shape:
        raise ValueError("initial_guess must have the same shape as Xt")
    if params.wolfe_retry_displacement is not None and len(Xt):
        return _inverse_with_wolfe_retry(model, Xt, t, params, stats)

    Y_inv_final = Xt.clone()
    indices = t[:, 0] >= params.t_min
    Xt = Y_inv_final[indices]
    t = t[indices]
    if params.initial_guess is not None:
        Y_inv = params.initial_guess.detach().to(Xt)[indices]
    elif params.init_method == 'Xt':
        Y_inv = Xt.clone()
    elif params.init_method == 'normal':
        Y_inv = torch.randn_like(Xt)
    elif params.init_method == 'zero':
        Y_inv = torch.zeros_like(Xt)
    elif params.init_method == 'uniform':
        Y_inv = torch.rand_like(Xt)
    else:
        raise Exception(f"Unknown init_method: '{params.init_method}'")
    Y_inv.requires_grad_(True)

    stats['n_eligible'] = len(Xt)
    if not len(Xt):
        stats.update(time=0., time_diag=0., steps=0, norms_max=0., norms_mean=0.,
                     func_evals=0, inner_iterations=0)
        if params.record_steps:
            stats.update(step_stats=np.zeros((1, 3), dtype=np.float32),
                         step_n_iter=[0], step_func_evals=[0])
        if params.report_final_norms:
            stats['norms'] = Xt.new_empty((0,))
        if params.report_solution:
            stats['solution'] = Y_inv_final.detach()
        return Y_inv_final.detach()

    opt = torch.optim.LBFGS([Y_inv], **params.lbfgs_params)
    t_strt = time.perf_counter()
    n_steps = 0
    prev_n_iter = 0

    def closure():
        opt.zero_grad()
        loss = (t * model(Y_inv)).sum() - (Xt * Y_inv).sum() + ((1. - t)/2. * Y_inv * Y_inv).sum()
        loss.backward()
        return loss

    # per-step convergence diagnostics; their own time is measured and excluded from stats['time']
    step_stats, step_n_iter, step_func_evals = [], [], []
    t_diag = 0.

    def record_step():
        nonlocal t_diag
        if Xt.is_cuda:
            torch.cuda.synchronize()
        t_rec = time.perf_counter()
        # gradient at the current iterate (the optimizer's prev_flat_grad lags one iteration behind)
        loss = (t * model(Y_inv)).sum() - (Xt * Y_inv).sum() + ((1. - t)/2. * Y_inv * Y_inv).sum()
        g = torch.autograd.grad(loss, Y_inv)[0].detach()
        g_norms = torch.norm(g.flatten(start_dim=1), p=2, dim=1)
        # max |g| is what tolerance_grad is compared against, i.e. a criterion over the whole batch
        step_stats.append(torch.stack([g.abs().max(), g_norms.max(), g_norms.mean()]))
        opt_state = opt.state_dict()['state'].get(0, dict(n_iter=0, func_evals=0))
        step_n_iter.append(opt_state['n_iter'])
        step_func_evals.append(opt_state['func_evals'])
        if Xt.is_cuda:
            torch.cuda.synchronize()
        t_diag += time.perf_counter() - t_rec

    if params.record_steps:
        record_step()  # residual at the initial point
    for _ in range(params.max_iter):
        opt.step(closure)
        n_iter = opt.state[Y_inv]['n_iter']
        n_steps += 1
        if params.record_steps:
            record_step()
        if n_iter == prev_n_iter:
            break
        prev_n_iter = n_iter
    if params.record_steps:
        t_rec = time.perf_counter()
        stats['step_stats'] = torch.stack(step_stats).cpu().numpy() # (n_steps + 1, 3): max|g|, max l2 norm, mean l2 norm
        stats['step_n_iter'] = step_n_iter
        stats['step_func_evals'] = step_func_evals
        t_diag += time.perf_counter() - t_rec
    t_elaps = time.perf_counter() - t_strt - t_diag
    stats['time_diag'] = t_diag
    norms = FUNC_grad_norm(model, Y_inv, Xt, t).detach()
    stats['time'] = t_elaps
    if params.report_final_norms:
        stats['norms'] = norms
    stats['norms_max'] = norms.max().item()
    stats['norms_mean'] = norms.mean().item()
    stats['steps'] = n_steps
    stats['func_evals'] = opt.state[Y_inv].get('func_evals', 0)
    stats['inner_iterations'] = opt.state[Y_inv].get('n_iter', 0)
    if params.verbose:
        print('--------------------------')
        print('Inverse TorchLBFGS summary')
        print('Optimizer: {}'.format(opt.__class__.__name__))
        print('Batch size: {}'.format(Xt.size(0)))
        print('Grad norms max: {}'.format(norms.max().item()))
        print('Grad norms av: {}'.format(norms.mean().item()))
        print(f'Iteration steps: {n_steps}')
        print(f'Time elapsed (s): {t_elaps}')
        print('--------------------------')
    Y_inv_final[indices] = Y_inv.detach()
    if params.report_solution:
        stats['solution'] = Y_inv_final.detach()
    return Y_inv_final.detach()


def _inverse_with_wolfe_retry(model, Xt, t, params, stats):
    """Try plain L-BFGS and restart the batch if its inverse points make an extreme excursion."""
    started = time.perf_counter()
    limit = params.wolfe_retry_displacement
    if not 0. < limit < float('inf'):
        raise ValueError("wolfe_retry_displacement must be positive and finite")
    plain_params = replace(
        params, wolfe_retry_displacement=None,
        lbfgs_params={**params.lbfgs_params, 'line_search_fn': None},
    )
    plain_stats = {}
    solution = ofm_inverse_torchlbfgs(model, Xt, t, plain_params, plain_stats)
    displacement = (solution - Xt).norm(dim=1)
    max_displacement = torch.where(displacement.isfinite(), displacement, torch.inf).max().item()
    retry_stats = {}
    retried = max_displacement > limit
    if retried:
        # The plain attempt shared one optimizer across the batch. Restart
        # every row from Xt to discard its optimizer state and any bad warm start.
        retry_params = replace(
            plain_params, initial_guess=None, init_method='Xt',
            lbfgs_params={**plain_params.lbfgs_params, 'line_search_fn': 'strong_wolfe'},
        )
        solution = ofm_inverse_torchlbfgs(model, Xt, t, retry_params, retry_stats)
        if not solution.isfinite().all().item():
            raise FloatingPointError("Strong Wolfe retry returned a non-finite inverse")

    # The curve and residuals describe the returned solution. Keep separate
    # counters to account for both attempts, including any discarded work.
    stats.update(retry_stats if retried else plain_stats)
    stats.update(
        wolfe_retried=retried, plain_max_displacement=max_displacement,
        plain_steps=plain_stats['steps'], wolfe_steps=retry_stats.get('steps', 0),
        time_diag=plain_stats['time_diag'] + retry_stats.get('time_diag', 0.),
    )
    stats['plain_func_evals'] = plain_stats['func_evals']
    stats['wolfe_func_evals'] = retry_stats.get('func_evals', 0)
    stats['func_evals'] = stats['plain_func_evals'] + stats['wolfe_func_evals']
    stats['inner_iterations'] = plain_stats['inner_iterations'] + retry_stats.get('inner_iterations', 0)
    stats['time'] = time.perf_counter() - started - stats['time_diag']
    return solution


def ofm_inverse_torchoptim(
        model: GradNNGeneric,
        Xt: torch.Tensor,
        t: torch.Tensor,
        params: TorchoptimInvParams,
        stats: Dict = dict()
):
    assert t.size(0) == Xt.size(0)
    assert len(t.shape) == 2
    assert t.size(1) == 1

    # freeze(model)
    Y_inv_final = Xt.clone()
    indices = t.squeeze() >= params.t_min
    Xt = Y_inv_final[indices]
    t = t[indices]
    if params.init_method == 'Xt':
        Y_inv = Xt.clone()
    elif params.init_method == 'normal':
        Y_inv = torch.randn_like(Xt)
    elif params.init_method == 'zero':
        Y_inv = torch.zeros_like(Xt)
    elif params.init_method == 'uniform':
        Y_inv = torch.rand_like(Xt)
    else:
        raise Exception(f"Unknown init_method: '{params.init_method}'")
    Y_inv.requires_grad_(True)

    # optimizer

    opt = params.optim_cls([Y_inv], lr=params.lr, **params.optim_params)

    # opt = torch.optim.SGD([Y_inv], lr=params.lr)

    t_strt = time.perf_counter()
    n_steps = 0
    norms = None
    if len(Xt) > 0:
        for _ in range(params.max_iter):
            loss = (t * model(Y_inv)).sum() - (Xt * Y_inv).sum() + ((1. - t)/2. * Y_inv * Y_inv).sum()
            loss.backward()
            opt.step()

            norms = torch.norm(Y_inv.grad.data.flatten(start_dim=1), p=2, dim=1)
            stop_iter_flag = False
            if params.grad_tol_max is None:
                stop_iter_flag =  norms.mean() < params.grad_tol
            else:
                stop_iter_flag = norms.max() < params.grad_tol_max
            opt.zero_grad()
            n_steps += 1
            if stop_iter_flag:
                break
    t_elaps = time.perf_counter() - t_strt
    stats['time'] = t_elaps
    if params.report_final_norms:
        stats['norms'] = norms
    stats['norms_max'] = norms.max().item()
    stats['norms_mean'] = norms.mean().item()
    stats['steps'] = n_steps
    if params.verbose:
        print('--------------------------')
        print('Inverse TorchOptim summary')
        print('Optimizer: {}'.format(opt.__class__.__name__))
        print('Batch size: {}'.format(Xt.size(0)))
        if params.grad_tol_max is None:
            print('Average tolerance: {}'.format(params.grad_tol))
        else:
            print('Min tolerance: {}'.format(params.grad_tol_max))
        print(f'Iteration steps: {n_steps}')
        print(f'Time elapsed (s): {t_elaps}')
        print('--------------------------')
    Y_inv_final[indices] = Y_inv.detach()
    return Y_inv_final.detach()


@torch.no_grad()
def ofm_inverse_nesterov(
        model: GradNNGeneric,
        Xt: torch.Tensor,
        t: torch.Tensor,
        params: NesterovInvParams,
        stats: Optional[Dict] = None,
):
    """Run one accelerated inverse per row and check the returned iterate."""
    started = time.perf_counter()
    assert t.shape == (Xt.size(0), 1)
    Xt, t = Xt.detach(), t.detach()
    mu = (1 - t) + t * params.psi_m
    smoothness = (1 - t) + t * params.psi_L
    if not ((t >= 0) & (t <= 1) & (mu > 0) & smoothness.isfinite()).all().item():
        raise ValueError("Nesterov requires 0 <= t <= 1 and finite, positive interpolated curvature. "
                         "Use a positive psi_m for t=1.")
    sqrt_l, sqrt_mu = smoothness.sqrt(), mu.sqrt()
    momentum = (sqrt_l - sqrt_mu) / (sqrt_l + sqrt_mu)
    z = Xt.clone()
    previous = z.clone()
    active = torch.where(t[:, 0] > 0)[0]
    eligible = len(active)
    steps = torch.zeros(len(t), dtype=torch.long, device=t.device)
    norms = Xt.new_zeros(len(t))
    bounds = Xt.new_zeros(len(t))
    max_abs = torch.zeros_like(norms) if params.record_steps else None
    history, eval_history = [], []
    func_evals = gradient_samples = rounds = 0

    def residual(point, rows, *, divide_by_time=False):
        nonlocal func_evals, gradient_samples
        func_evals += 1
        gradient_samples += len(point)
        with torch.enable_grad():
            grad_psi = model.push_nograd(point.detach())
        time_rows = t[rows]
        target = Xt[rows]
        shift = grad_psi - point
        # Group the two terms around the closer endpoint to avoid cancellation.
        late = (grad_psi - target) - (1 - time_rows) * shift
        if divide_by_time:
            return torch.where(time_rows < .5, (point - target) / time_rows + shift,
                               late / time_rows)
        return torch.where(time_rows < .5, (point - target) + time_rows * shift, late)

    for k in range(params.max_iter + 1):
        if not len(active):
            break
        current = z[active]
        # Evaluate r/(t*mu) before taking the norm to retain accuracy at small t.
        scaled_residual = residual(current, active, divide_by_time=True)
        r = scaled_residual * t[active]
        bound = torch.linalg.vector_norm(scaled_residual / mu[active], dim=1)
        norms[active] = torch.linalg.vector_norm(r, dim=1)
        bounds[active] = bound
        if max_abs is not None:
            max_abs[active] = r.abs().amax(dim=1)
            history.append(torch.stack((max_abs.max(), norms.max(), norms.mean())))
            eval_history.append(func_evals)
        unfinished = ~(bound <= params.velocity_tol)
        active = active[unfinished]
        if not len(active) or k == params.max_iter:
            break

        current = current[unfinished]
        lookahead = current + momentum[active] * (current - previous[active])
        previous[active] = current
        # The first lookahead equals the current iterate, so reuse its residual.
        direction = r[unfinished] if k == 0 else residual(lookahead, active)
        z[active] = lookahead - direction / smoothness[active]
        steps[active] += 1
        rounds += 1

    if stats is not None:
        # t=0 gives the exact inverse without a gradient evaluation.
        stats.update(
            n_eligible=eligible, steps=steps.float().mean().item() if len(t) else 0.,
            inner_iterations=rounds, func_evals=func_evals, gradient_samples=gradient_samples,
            converged=1. - len(active) / len(t) if len(t) else 1., cap_hit=bool(len(active)),
            norms_max=norms.max().item() if len(t) else 0.,
            norms_mean=norms.mean().item() if len(t) else 0.,
            velocity_bound_max=bounds.max().item() if len(t) else 0.,
            psi_L=params.psi_L,
        )
        if params.report_final_norms:
            certified = torch.ones_like(steps, dtype=torch.bool)
            certified[active] = False
            stats.update(norms=norms, sample_steps=steps, certified=certified)
        if params.record_steps:
            stats.update(step_stats=torch.stack(history or [Xt.new_zeros(3)]).cpu().numpy(),
                         step_n_iter=list(range(len(history) or 1)),
                         step_func_evals=eval_history or [0])
        stats['time'] = time.perf_counter() - started
    return z.detach()


################
# main function

@dataclass
class NewtonCGInvParams(InvMethodParamsGeneric):
    """Per-sample truncated Newton-CG with Armijo backtracking (experimental).

    The batch objective is a sum of independent per-sample strongly convex objectives
        f_i(z) = t_i Psi(z) - <x_i, z> + (1 - t_i)/2 |z|^2,  grad = t_i grad Psi(z) + (1 - t_i) z - x_i,
        Hessian H_i = t_i Hess Psi(z) + (1 - t_i) I  (>= (1 - t_i) I),
    so every sample gets its own CG solve, step size and stopping test; converged samples
    drop out of the active set. Hessian-vector products come from double backprop.
    """

    @property
    def name(self):
        return 'newtoncg'

    tolerance_grad: float = 1e-4  # per-sample stop when max|grad_i| <= this (the L-BFGS tolerance_grad norm)
    max_iter: int = 50  # Newton iterations
    cg_max_iter: Optional[int] = None  # default: dimension (exact solve in exact arithmetic)
    cg_forcing: float = .5  # CG stops at |r| <= min(cg_forcing, sqrt|g|) |g|
    armijo: float = 1e-4
    max_backtracks: int = 30
    t_min: float = 1e-5
    initial_guess: Optional[torch.Tensor] = None
    report_solution: bool = False
    keep_hvp: bool = False  # stats['hvp'](u) = H(z*) u at the returned points, reusing the final gradient graph


def _newton_value_grad(model, z, xt, t, create_graph):
    z = z.detach().requires_grad_(True)
    with torch.enable_grad():
        f = t[:, 0] * model(z)[:, 0] - (xt * z).sum(1) + (1. - t[:, 0]) / 2. * (z * z).sum(1)
        g = torch.autograd.grad(f.sum(), z, create_graph=create_graph)[0]
    return z, f.detach(), g


def batched_cg(hvp, b, max_iter, rtol):
    """Solve H_i x_i = b_i for every row i with its own CG coefficients. Returns x and #HVP calls."""
    x = torch.zeros_like(b)
    r, p = b.clone(), b.clone()
    rs = (r * r).sum(1)
    target = (rtol * b.norm(dim=1)) ** 2
    n_hvp = 0
    tiny = torch.finfo(b.dtype).tiny
    for _ in range(max_iter):
        live = rs > target
        if not live.any():
            break
        hp = hvp(p * live[:, None])
        n_hvp += 1
        php = (p * hp).sum(1)
        alpha = torch.where(live & (php > 0), rs / php.clamp_min(tiny), torch.zeros_like(rs))
        x = x + alpha[:, None] * p
        r = r - alpha[:, None] * hp
        rs_new = (r * r).sum(1)
        beta = torch.where(live, rs_new / rs.clamp_min(tiny), torch.zeros_like(rs))
        p = r + beta[:, None] * p
        rs = torch.where(live, rs_new, rs)
    return x, n_hvp


def ofm_inverse_newtoncg(model, Xt, t, params, stats=None):
    assert t.shape == (Xt.size(0), 1)
    if stats is None:
        stats = {}
    started = time.perf_counter()
    solution = Xt.clone()
    eligible = t[:, 0] >= params.t_min
    xt, tt = Xt[eligible], t[eligible]
    z = (params.initial_guess.detach().to(Xt)[eligible] if params.initial_guess is not None else xt.clone())
    n, dim = z.shape
    cg_max = params.cg_max_iter or dim
    iterations = torch.zeros(n, dtype=torch.long, device=Xt.device)  # Newton iterations per sample
    active = torch.arange(n, device=Xt.device)
    counts = dict(grad_passes=0, hvp_passes=0, value_passes=0, newton_iterations=0, backtracks=0)
    for _ in range(params.max_iter):
        za, f, g = _newton_value_grad(model, z[active], xt[active], tt[active], create_graph=True)
        counts['grad_passes'] += 1
        done = g.detach().abs().amax(1) <= params.tolerance_grad
        if done.all():
            active = active[:0]
            break
        keep = ~done
        active, za_keep = active[keep], za
        g_all = g

        def hvp(u, keep=keep):
            full = torch.zeros_like(g_all)
            full[keep] = u
            return torch.autograd.grad(g_all, za_keep, grad_outputs=full, retain_graph=True)[0][keep].detach()

        gk = g.detach()[keep]
        rtol = torch.minimum(torch.full_like(gk[:, 0], params.cg_forcing), gk.norm(dim=1).sqrt())
        p, n_hvp = batched_cg(hvp, -gk, cg_max, rtol)
        counts['hvp_passes'] += n_hvp
        del g, g_all, za
        # Per-sample backtracking. Where the predicted decrease of f is well above float32
        # rounding of f, use strict Armijo on f. Near the solution, where changes in f drown in
        # rounding, accept a step if it lowers the gradient norm instead (Newton is in its
        # quadratic region there, so the full step is normally accepted at once).
        fk, slope = f[keep], (gk * p).sum(1)
        gk_norm = gk.norm(dim=1)
        noise = 4 * torch.finfo(fk.dtype).eps * (fk.abs() + 1)
        precise = -.5 * slope > 10 * noise
        alpha = torch.ones_like(fk)
        pending = torch.ones_like(fk, dtype=torch.bool)
        z_base = z[active]
        z_new = z_base.clone()
        x_act, t_act = xt[active], tt[active]
        for _ in range(params.max_backtracks + 1):
            idx = pending.nonzero()[:, 0]
            trial = z_base[idx] + alpha[idx, None] * p[idx]
            _, f_trial, g_trial = _newton_value_grad(model, trial, x_act[idx], t_act[idx], create_graph=False)
            counts['value_passes'] += 1
            armijo = f_trial <= fk[idx] + params.armijo * alpha[idx] * slope[idx]
            smaller = g_trial.norm(dim=1) < gk_norm[idx]
            ok = torch.where(precise[idx], armijo, smaller)
            z_new[idx[ok]] = trial[ok]
            pending[idx[ok]] = False
            if not pending.any():
                break
            alpha[idx[~ok]] *= .5
            counts['backtracks'] += 1
        # samples whose line search failed keep their point (they stay active)
        z[active] = z_new.detach()
        iterations[active] += 1
        counts['newton_iterations'] += 1
    # final residuals (and, optionally, a Hessian-vector product at the solution)
    z_final, _, g = _newton_value_grad(model, z, xt, tt, create_graph=params.keep_hvp)
    counts['grad_passes'] += 1
    if params.keep_hvp:
        stats['hvp'] = lambda u, g_graph=g: torch.autograd.grad(
            g_graph, z_final, grad_outputs=u, retain_graph=True)[0].detach()
        stats['hvp_rows'] = eligible
    g = g.detach()
    if Xt.is_cuda:
        torch.cuda.synchronize()
    norms = g.norm(dim=1)
    solution[eligible] = z.detach()
    stats.update(time=time.perf_counter() - started, time_diag=0., n_eligible=n,
                 norms=norms, norms_max=norms.max().item() if n else 0., norms_mean=norms.mean().item() if n else 0.,
                 max_abs_grad=g.abs().max().item() if n else 0., unconverged=len(active),
                 steps=counts['newton_iterations'], inner_iterations=counts['newton_iterations'],
                 func_evals=counts['grad_passes'] + counts['value_passes'],
                 per_sample_iterations=iterations, **counts)
    if params.report_solution:
        stats['solution'] = solution.detach()
    return solution.detach()


INV_METHODS2SOLVERS = {
    'torchoptim': ofm_inverse_torchoptim,
    'torchlbfgs': ofm_inverse_torchlbfgs,
    'manual': ofm_inverse_manual,
    'nesterov': ofm_inverse_nesterov,
    'newtoncg': ofm_inverse_newtoncg,
}

INV_METHODS2PARAMCLASS = {
    'torchoptim': TorchoptimInvParams,
    'torchlbfgs': TorchlbfgsInvParams,
    'manual': ManualInvParams,
    'nesterov': NesterovInvParams,
    'newtoncg': NewtonCGInvParams,
}

def ofm_inverse(
        model: GradNNGeneric,
        Xt: torch.Tensor,
        t: torch.Tensor,
        method_params: InvMethodParamsGeneric = TorchoptimInvParams(),
        stats: Optional[Dict] = None,
):
    if stats is None:
        stats = {}
    if len(t.shape) == 1:
        t = t.unsqueeze(1)
    assert t.size(0) == Xt.size(0)
    t = t.to(Xt)
    assert method_params.name in INV_METHODS2SOLVERS.keys()
    # assert isinstance(method_params, INV_METHODS2PARAMCLASS[method_params.name])
    solver = INV_METHODS2SOLVERS[method_params.name]
    with freeze_context(model):
        return solver(model, Xt, t, method_params, stats)

def ofm_inverse_grad_norms(
    model: GradNNGeneric,
    Z0: torch.Tensor,
    Xt: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    if len(t.shape) == 1:
        t = t.unsqueeze(1)
    assert t.size(0) == Xt.size(0)
    t = t.to(Xt)
    with freeze_context(model):
        return FUNC_grad_norm(model, Z0, Xt, t).detach()
