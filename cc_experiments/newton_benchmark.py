"""Inverse-solver benchmark on saved training states: L-BFGS vs per-sample Newton-CG.

A case is a trainer state and the batch it trains on next:
  * a spike capture (<run>/spikes/iter_*.pt), which stores its batch;
  * a checkpoint or snapshot (<run>/ckpt.pt, <run>/snapshots/ckpt_*.pt), using the trainer's next batch;
  * a published model.pt (config + weights only, e.g. results/ or ffhq_results/), using the first batch.

For every solver it records
  accuracy   against a float64 reference inverse (explicit-Hessian Newton in 2D, Newton-CG at
             tolerance 1e-10 beyond): per-sample z0 error, OFM loss error, and the cosine and
             norm ratio between the parameter gradient and the reference gradient;
  work       solver iterations, per-sample Newton iterations, gradient / Hessian-vector passes;
  time       median wall time over --repeats interleaved rounds (solver A, B, C, A, B, C, ...),
             after one untimed warm-up solve each, so a load change hits every solver alike.
It also times the implicit-gradient solve H^-1 v: brute force (vmapped Hessians, as in L-BFGS
training) vs CG on the Newton solver's final gradient graph (as in `train.py --method newton`).

Wall times are only comparable on an otherwise idle GPU. Each row records how many other
processes used the GPU and its utilization just before the case (`gpu_other_processes`,
`gpu_util_before`); discard timings where these are nonzero.

Usage:
  python cc_experiments/newton_benchmark.py CASE.pt [CASE.pt ...] [--ffhq-data DIR] [--out CSV]
  python cc_experiments/newton_benchmark.py cc_experiments/results/plain/seed_42/spikes/iter_016468.pt
  python cc_experiments/newton_benchmark.py cc_experiments/ffhq_results/*/seed_42/model.pt --ffhq-data DIR
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import statistics
import subprocess
import time

import pandas as pd
import torch

from diagnose import refine
from train import EPS, Config, Trainer
from ofmsrc.ihv import ofm_ihv_bruteforce
from ofmsrc.inverse import NewtonCGInvParams, TorchlbfgsInvParams, batched_cg, ofm_inverse
from ofmsrc.tools import freeze_context

SOLVERS = ('lbfgs-train', 'lbfgs-1e-4', 'newton-train', 'newton-1e-4')


def load_case(path, device, ffhq_data=None):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    state = raw['state'] if 'batch' in raw else raw
    config = dict(state['config'])
    if config.get('ffhq_data') is not None:
        if ffhq_data is None:
            raise SystemExit(f'{path} is an FFHQ case: pass --ffhq-data')
        config['ffhq_data'] = ffhq_data
    config = Config(**config)
    if 'batch' in raw:  # spike capture
        trainer = Trainer(config, device, state)
        batch = {k: v.to(device) for k, v in raw['batch'].items()}
    elif 'optimizer' not in raw:  # published model.pt
        trainer = Trainer(config, device)
        trainer.model.load_state_dict(raw['model'])
        batch = trainer.batch()
    else:  # checkpoint / snapshot
        trainer = Trainer(config, device, state)
        batch = trainer.batch()
    return trainer, batch, state['next_iteration']


def case_name(path):
    if path.parent.name in ('spikes', 'snapshots'):
        return f'{path.parents[2].name}/{path.parent.parent.name}/{path.stem}'
    if path.name in ('model.pt', 'ckpt.pt'):
        return f'{path.parents[2].name}/{path.parent.parent.name}/{path.parent.name}'
    return str(path)


def reference_inverse(trainer, batch, device):
    """Float64 inverse with its residual norm and loss-vector error bound 2|r|/((t+eps)(1-t)).

    The bound holds for any solver because each per-sample objective is (1-t)-strongly convex.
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


def gpu_load(device):
    """(other processes, utilization %) on this process's GPU, from nvidia-smi; NaN if unavailable."""
    if torch.device(device).type != 'cuda':
        return float('nan'), float('nan')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    gpu = visible if visible else str(torch.cuda.current_device())
    time.sleep(2)  # utilization is averaged over the last sample period; let our own work drop out
    try:
        query = ['nvidia-smi', '-i', gpu, '--format=csv,noheader,nounits']
        pids = subprocess.run(query + ['--query-compute-apps=pid'], capture_output=True, text=True,
                              check=True, timeout=20).stdout.split()
        util = subprocess.run(query + ['--query-gpu=utilization.gpu'], capture_output=True, text=True,
                              check=True, timeout=20).stdout.split()
        return len([p for p in pids if p != str(os.getpid())]), float(util[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return float('nan'), float('nan')


def parameter_gradient(trainer, batch, z):
    step = trainer.prepare(batch, inverse=z)
    trainer.model.zero_grad(set_to_none=True)
    if not torch.isfinite(step['proxy']):
        return None
    step['proxy'].backward()
    grad = torch.cat([p.grad.flatten() for p in trainer.model.parameters() if p.grad is not None]).detach()
    trainer.model.zero_grad(set_to_none=True)
    return grad


def timed(fn, device):
    sync(device)
    started = time.perf_counter()
    out = fn()
    sync(device)
    return time.perf_counter() - started, out


def solver_params(trainer, names):
    tol = trainer.config.tolerance
    lbfgs = trainer.inverse_params
    if not isinstance(lbfgs, TorchlbfgsInvParams):  # newton / nesterov states: compare with plain's L-BFGS
        lbfgs = TorchlbfgsInvParams(lbfgs_params=dict(tolerance_grad=.01, line_search_fn=None), max_iter=10,
                                    report_final_norms=True)
    lbfgs = replace(lbfgs, wolfe_retry_displacement=None, initial_guess=None, record_steps=False)
    lbfgs_tol = lbfgs.lbfgs_params['tolerance_grad']
    newton_tol = tol if isinstance(trainer.inverse_params, NewtonCGInvParams) else 1e-4
    params = {
        'lbfgs-train': (f'L-BFGS tol {lbfgs_tol:g}, {lbfgs.max_iter} calls', lbfgs),
        'lbfgs-1e-4': (f'L-BFGS tol 1e-4, {lbfgs.max_iter} calls',
                       replace(lbfgs, lbfgs_params={**lbfgs.lbfgs_params, 'tolerance_grad': 1e-4})),
        'newton-train': (f'Newton-CG tol {lbfgs_tol:g}', NewtonCGInvParams(tolerance_grad=lbfgs_tol)),
        'newton-1e-4': (f'Newton-CG tol {newton_tol:g}', NewtonCGInvParams(tolerance_grad=newton_tol)),
    }
    return {k: params[k] for k in names}


def ihv_timings(trainer, batch, z, repeats, device):
    """H^-1 v at z: brute force vs CG (relative tolerance 1e-6 and 1e-3) on Newton's final graph."""
    t, chunk = batch['t'], trainer.config.hessian_chunk
    v = 2 * (batch['X0'] - z) / (t[:, None] + EPS)

    def brute():
        with freeze_context(trainer.model):
            return torch.cat([ofm_ihv_bruteforce(trainer.model, zz.detach().clone(), vv, tt, trainer.ihv_params)
                              for zz, vv, tt in zip(z.split(chunk), v.split(chunk), t.split(chunk))])

    def cg(rtol):
        # a zero-iteration Newton call at z builds only the final gradient graph, as in training
        stats = {}
        ofm_inverse(trainer.model, batch['Xt'], t[:, None],
                    NewtonCGInvParams(max_iter=0, keep_hvp=True, initial_guess=z), stats)
        rows = stats['hvp_rows']
        x, n_hvp = batched_cg(stats['hvp'], v[rows], z.shape[1] + 2, torch.full_like(t[rows], rtol))
        out = v.clone()
        out[rows] = x
        return out, n_hvp

    variants = {'bruteforce': brute, 'cg1e-06': lambda: cg(1e-6), 'cg0.001': lambda: cg(1e-3)}
    times = {k: [] for k in variants}
    results = {k: fn() for k, fn in variants.items()}  # warm-up
    for _ in range(repeats):
        for k, fn in variants.items():
            times[k].append(timed(fn, device)[0])
    exact = results['bruteforce']
    row = {'ihv_bruteforce_s': statistics.median(times['bruteforce'])}
    for k in ('cg1e-06', 'cg0.001'):
        x, n_hvp = results[k]
        row.update({f'ihv_{k}_s': statistics.median(times[k]), f'ihv_{k}_hvps': n_hvp,
                    f'ihv_{k}_max_rel_diff': ((x - exact).norm(dim=1) / exact.norm(dim=1).clamp_min(1e-12)).max().item()})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cases', type=Path, nargs='+')
    p.add_argument('--device', default='cuda')
    p.add_argument('--repeats', type=int, default=10, help='Interleaved timing rounds (median reported)')
    p.add_argument('--ffhq-data', type=Path, help='FFHQ latent directory, for FFHQ cases')
    p.add_argument('--solvers', nargs='+', choices=SOLVERS, default=list(SOLVERS),
                   help='lbfgs-train / newton-train use the L-BFGS training tolerance; *-1e-4 use 1e-4')
    p.add_argument('--out', type=Path, default=Path(__file__).parent / 'runs' / 'newton_benchmark.csv')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be positive')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.cases:
        trainer, batch, iteration = load_case(path, args.device, args.ffhq_data)
        others, util = gpu_load(args.device)
        if others or util > 5:
            print(f'WARNING: GPU busy before {path} ({others} other processes, {util:.0f}% utilization); '
                  f'wall times are not comparable')
        z_ref, v_ref, r_ref, bound_ref = reference_inverse(trainer, batch, args.device)
        z_ref = z_ref.float()
        loss_ref = v_ref.square().sum(1)
        g_ref = parameter_gradient(trainer, batch, z_ref)
        solvers = solver_params(trainer, args.solvers)

        def solve(params):
            stats = {}
            return ofm_inverse(trainer.model, batch['Xt'], batch['t'][:, None], params, stats), stats

        results = {k: solve(params) for k, (_, params) in solvers.items()}  # warm-up, and the measured run
        times = {k: [] for k in solvers}
        for _ in range(args.repeats):
            for k, (_, params) in solvers.items():
                times[k].append(timed(lambda: solve(params), args.device)[0])
        for key, (label, _) in solvers.items():
            z, stats = results[key]
            g = parameter_gradient(trainer, batch, z)
            loss = (2 * (batch['X0'] - z) / (batch['t'][:, None] + EPS)).square().sum(1)
            newton = 'per_sample_iterations' in stats
            error = (z - z_ref).norm(dim=1)
            row = dict(
                case=case_name(path), iteration=iteration, solver=label,
                seconds_median=statistics.median(times[key]), seconds_min=min(times[key]),
                iterations=stats['inner_iterations'], solver_calls=None if newton else stats['steps'],
                per_sample_iters_mean=stats['per_sample_iterations'].float().mean().item() if newton else None,
                per_sample_iters_max=stats['per_sample_iterations'].max().item() if newton else None,
                grad_passes=stats['grad_passes'] if newton else stats['func_evals'],
                hvp_passes=stats.get('hvp_passes', 0), line_search_passes=stats.get('value_passes', 0),
                unconverged=stats.get('unconverged'), max_residual=stats['norms_max'],
                max_z_error=error.max().item(), p99_z_error=error.quantile(.99).item(),
                batch_loss=loss.mean().item(), ref_loss=loss_ref.mean().item(),
                max_sample_loss_error=(loss.double().cpu() - loss_ref.cpu()).abs().max().item(),
                grad_cosine=(torch.nn.functional.cosine_similarity(g, g_ref, dim=0).item()
                             if g is not None and g_ref is not None else float('nan')),
                grad_norm_ratio=(g.norm() / g_ref.norm()).item() if g is not None and g_ref is not None else float('nan'),
                ref_max_residual=r_ref.max().item(), ref_certified=(bound_ref <= 1e-6).float().mean().item(),
                gpu_other_processes=others, gpu_util_before=util,
            )
            if key == 'newton-1e-4':
                row.update(ihv_timings(trainer, batch, z, args.repeats, args.device))
            rows.append(row)
            print({k: (f'{x:.4g}' if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(args.out)


if __name__ == '__main__':
    main()
