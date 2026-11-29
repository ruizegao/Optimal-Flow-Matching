"""Experimental: L-BFGS vs per-sample Newton-CG for the OFM inverse, on saved training batches.

Each case is a trainer state plus the batch it was about to train on: a spike capture
(<run>/spikes/iter_*.pt) or a checkpoint/snapshot (the batch is the trainer's next batch).
For each solver this records wall time (best of --repeats), iterations, batched network passes,
the final residual, and accuracy against a certified float64 Newton reference: per-sample z0
error, OFM loss error, and the cosine between the parameter gradient and the reference one.
It also times the implicit-gradient solve H^-1 v two ways: brute force (vmapped Hessian + inverse,
as in training) and CG that reuses the Newton solver's final gradient graph.

Usage: python cc_experiments/newton_benchmark.py CASE.pt [CASE.pt ...] [--out CSV]
"""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time

import pandas as pd
import torch

from diagnose import refine
from train import EPS, Config, Trainer
from ofmsrc.ihv import ofm_ihv_bruteforce
from ofmsrc.inverse import NewtonCGInvParams, TorchlbfgsInvParams, batched_cg, ofm_inverse
from ofmsrc.tools import freeze_context


def load_case(path, device, ffhq_data=None):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    if 'batch' in raw:  # spike capture
        state, batch = raw['state'], {k: v.to(device) for k, v in raw['batch'].items()}
        trainer = Trainer(Config(**state['config']), device, state)
    elif 'optimizer' not in raw:  # published model.pt: config and weights only (e.g. FFHQ results)
        config = dict(raw['config'])
        if config.get('ffhq_data') is not None:
            if ffhq_data is None:
                raise ValueError(f'{path} is an FFHQ model: pass --ffhq-data')
            config['ffhq_data'] = ffhq_data
        trainer = Trainer(Config(**config), device)
        trainer.model.load_state_dict(raw['model'])
        batch = trainer.batch()
        state = raw
    else:
        state = raw
        trainer = Trainer(Config(**state['config']), device, state)
        batch = trainer.batch()
    return trainer, batch, state['next_iteration']


def reference_inverse(trainer, batch, device):
    """Certified float64 reference: explicit-Hessian damped Newton in 2D, Newton-CG beyond.

    Returns z, v, residual norms and the loss-vector error bound 2|r|/((t+eps)(1-t)), which
    holds for any solver because the per-sample objective is (1-t)-strongly convex.
    """
    model64 = deepcopy(trainer.model).double()
    if batch['Xt'].shape[1] == 2:
        z, v, r, bound, *_ = refine(model64, batch, trainer.config.hessian_chunk, device=device)
        return z, v, r, bound
    b64 = {k: x.double() for k, x in batch.items()}
    t = b64['t']
    z = ofm_inverse(model64, b64['Xt'], t[:, None], NewtonCGInvParams(tolerance_grad=1e-10, max_iter=100))
    r = ((1 - t[:, None]) * z + t[:, None] * model64.push_nograd(z) - b64['Xt']).norm(dim=1)
    v = 2 * (b64['X0'] - z) / (t[:, None] + EPS)
    return z, v, r, 2 * r / ((t + EPS) * (1 - t))


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize()


def parameter_gradient(trainer, batch, z):
    step = trainer.prepare(batch, inverse=z)
    trainer.model.zero_grad(set_to_none=True)
    if not torch.isfinite(step['proxy']):
        return step, None
    step['proxy'].backward()
    grad = torch.cat([p.grad.flatten() for p in trainer.model.parameters() if p.grad is not None]).detach()
    trainer.model.zero_grad(set_to_none=True)
    return step, grad


def solve(trainer, batch, params, repeats, device):
    best, out = float('inf'), None
    for _ in range(repeats):
        stats = {}
        sync(device)
        started = time.perf_counter()
        z = ofm_inverse(trainer.model, batch['Xt'], batch['t'][:, None], params, stats)
        sync(device)
        elapsed = time.perf_counter() - started
        if elapsed < best:
            best, out = elapsed, (z, stats)
    return best, *out


def ihv_comparison(trainer, batch, z, chunk, device):
    """H^-1 v at z: brute force (as in training) vs CG on the Newton solver's retained graph."""
    t = batch['t']
    v = 2 * (batch['X0'] - z) / (t[:, None] + EPS)
    sync(device); started = time.perf_counter()
    with freeze_context(trainer.model):
        brute = torch.cat([ofm_ihv_bruteforce(trainer.model, zz.detach().clone(), vv, tt, trainer.ihv_params)
                           for zz, vv, tt in zip(z.split(chunk), v.split(chunk), t.split(chunk))])
    sync(device); t_brute = time.perf_counter() - started
    # one extra converged Newton call with keep_hvp, started at z: only the final gradient graph is built
    out = dict(ihv_bruteforce_s=t_brute)
    for rtol in (1e-6, 1e-3):  # 1e-3: a looser CG solve, as one would use in high dimension
        params = NewtonCGInvParams(max_iter=0, keep_hvp=True, initial_guess=z)
        stats = {}
        sync(device); started = time.perf_counter()
        ofm_inverse(trainer.model, batch['Xt'], t[:, None], params, stats)
        rows = stats['hvp_rows']
        x, n_hvp = batched_cg(stats['hvp'], v[rows], z.shape[1] + 2, torch.full_like(t[rows], rtol))
        cg = v.clone(); cg[rows] = x
        sync(device); t_cg = time.perf_counter() - started
        rel = ((cg - brute).norm(dim=1) / brute.norm(dim=1).clamp_min(1e-12)).max().item()
        out.update({f'ihv_cg{rtol:g}_s': t_cg, f'ihv_cg{rtol:g}_hvps': n_hvp, f'ihv_cg{rtol:g}_max_rel_diff': rel})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cases', type=Path, nargs='+')
    p.add_argument('--device', default='cuda')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--ffhq-data', type=Path, help='FFHQ latent directory, for FFHQ model files')
    p.add_argument('--solvers', nargs='+', help='Subset of solver names to run (default: all)')
    p.add_argument('--out', type=Path, default=Path(__file__).parent / 'runs' / 'newton_benchmark.csv')
    args = p.parse_args()
    rows = []
    for path in args.cases:
        trainer, batch, iteration = load_case(path, args.device, args.ffhq_data)
        chunk = trainer.config.hessian_chunk
        case = (f'{path.parent.parent.name}/{path.stem}' if path.parent.name in ('spikes', 'snapshots')
                else f'{path.parent.parent.name}/{path.parent.name}' if path.name == 'model.pt' else str(path))
        # certified float64 reference
        z_ref, v_ref, r_ref, bound_ref = reference_inverse(trainer, batch, args.device)
        z_ref = z_ref.float()
        loss_ref = v_ref.square().sum(1)
        _, g_ref = parameter_gradient(trainer, batch, z_ref)
        tol = trainer.config.tolerance
        lbfgs = trainer.inverse_params
        if not isinstance(lbfgs, TorchlbfgsInvParams):  # e.g. a nesterov model: compare with plain's L-BFGS
            lbfgs = TorchlbfgsInvParams(lbfgs_params=dict(tolerance_grad=tol, line_search_fn=None), max_iter=10,
                                        report_final_norms=True, report_solution=True)
        solvers = {
            f'lbfgs tol {tol:g} cap {lbfgs.max_iter} (training)': lbfgs,
            f'lbfgs tol 1e-4 cap {lbfgs.max_iter}': replace(lbfgs, lbfgs_params={**lbfgs.lbfgs_params, 'tolerance_grad': 1e-4}),
            f'newton-cg tol {tol:g}': NewtonCGInvParams(tolerance_grad=tol),
            'newton-cg tol 1e-4': NewtonCGInvParams(tolerance_grad=1e-4),
        }
        for name, params in solvers.items():
            if args.solvers and not any(name.startswith(x) for x in args.solvers):
                continue
            params = replace(params, wolfe_retry_displacement=None) if hasattr(params, 'wolfe_retry_displacement') else params
            seconds, z, stats = solve(trainer, batch, params, args.repeats, args.device)
            step, g = parameter_gradient(trainer, batch, z)
            v = 2 * (batch['X0'] - z) / (batch['t'][:, None] + EPS)
            loss = v.square().sum(1)
            newton = 'newton_iterations' in stats
            row = dict(
                case=case, iteration=iteration, solver=name, seconds=seconds,
                iterations=stats['inner_iterations'],
                solver_calls=None if newton else stats['steps'],
                per_sample_iters_mean=stats['per_sample_iterations'].float().mean().item() if newton else None,
                per_sample_iters_max=stats['per_sample_iterations'].max().item() if newton else None,
                grad_passes=stats['grad_passes'] if newton else stats['func_evals'],
                hvp_passes=stats.get('hvp_passes', 0), value_passes=stats.get('value_passes', 0),
                unconverged=stats.get('unconverged'),
                max_residual=stats['norms_max'],
                max_z_error=(z - z_ref).norm(dim=1).max().item(),
                p99_z_error=(z - z_ref).norm(dim=1).quantile(.99).item(),
                batch_loss=loss.mean().item(), ref_loss=loss_ref.mean().item(),
                max_sample_loss_error=(loss.double().cpu() - loss_ref.cpu()).abs().max().item(),
                grad_cosine=(torch.nn.functional.cosine_similarity(g, g_ref, dim=0).item()
                             if g is not None and g_ref is not None else float('nan')),
                grad_norm_ratio=(g.norm() / g_ref.norm()).item() if g is not None and g_ref is not None else float('nan'),
                ref_certified=(bound_ref <= 1e-6).float().mean().item(), ref_max_residual=r_ref.max().item(),
            )
            if name == 'newton-cg tol 1e-4':
                row.update(ihv_comparison(trainer, batch, z, chunk, args.device))
            rows.append(row)
            print({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(args.out)


if __name__ == '__main__':
    main()
