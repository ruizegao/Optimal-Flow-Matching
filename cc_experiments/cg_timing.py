"""Inner-solve accuracy and H^-1 v cost on trained FFHQ checkpoints (batches of 128 training pairs).

Three measurements; run each on an otherwise idle GPU (wall times are medians over batches):

  accuracy   Every inner solver at its training settings (plus Wolfe at tolerance 1e-4, cap 100)
             on the same batches; residual = per-sample max|grad f|, measured identically for all.
             Also H^-1 v at Newton-CG's solution: brute force (chunks of 8 and 128), CG reusing
             Newton-CG's graph, CG on a freshly built graph, with their agreement.
  iteration  A whole training iteration per checkpoint with its own inner solver: inner solve +
             H^-1 v (brute force at chunk 8 / 32 / 128, or CG) + parameter backward, with the
             brute-force split into Hessian building and inversion, and peak extra memory.
  tolerance  Newton-CG inner-solve time vs stopping tolerance and CG forcing term.

Usage (repository root):
  python cc_experiments/cg_timing.py accuracy --ffhq-data DIR
  python cc_experiments/cg_timing.py iteration --ffhq-data DIR --runs plain wolfe newton
  python cc_experiments/cg_timing.py tolerance --ffhq-data DIR --runs newton wolfe
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from train import EPS, Config, FFHQBatches, new_model  # noqa: E402
from ofmsrc.ihv import BruteforceIHVParams, ofm_ihv_bruteforce  # noqa: E402
from ofmsrc.inverse import (NewtonCGInvParams, TorchlbfgsInvParams, _newton_value_grad,  # noqa: E402
                            batched_cg, ofm_inverse)
from ofmsrc.tools import freeze_context  # noqa: E402

TRAIN_INNER = {
    'plain': TorchlbfgsInvParams(lbfgs_params=dict(tolerance_grad=.01), max_iter=10),
    'wolfe': TorchlbfgsInvParams(lbfgs_params=dict(tolerance_grad=.01, line_search_fn='strong_wolfe'), max_iter=10),
    'newton': NewtonCGInvParams(tolerance_grad=1e-4, max_iter=50, keep_hvp=True),
}


def sync():
    torch.cuda.synchronize()


def timed(fn):
    """(seconds, peak extra MiB, result)."""
    sync()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    started = time.perf_counter()
    out = fn()
    sync()
    return time.perf_counter() - started, (torch.cuda.max_memory_allocated() - base) / 2**20, out


def load(results, run, device):
    state = torch.load(results / run / 'seed_42/model.pt', map_location='cpu', weights_only=False)
    config = Config(**{**state['config'], 'ffhq_data': None})
    model = new_model(config.width, 128, device, True, config.strong_convexity, ffhq=True)
    model.load_state_dict(state['model'])
    return model.eval().requires_grad_(False)


def residual(model, z, xt, t):
    return _newton_value_grad(model, z, xt, t, create_graph=False)[2].abs().amax(1)


def ihv_brute(model, z, v, t, chunk, split=None):
    """Brute-force H^-1 v; adds Hessian and inversion seconds to split[0], split[1] when given."""
    out = []
    for zz, vv, tt in zip(z.split(chunk), v.split(chunk), t.split(chunk)):
        if split is None:
            out.append(ofm_ihv_bruteforce(model, zz.clone(), vv, tt, BruteforceIHVParams()))
            continue
        started = time.perf_counter()
        hes = model.hessian_nograd(zz.clone(), batch_size=None).squeeze(1)
        sync()
        split[0] += time.perf_counter() - started
        started = time.perf_counter()
        lhs = hes * tt[:, None, None] + torch.eye(hes.shape[1], device=z.device) * (1 - tt[:, None, None])
        out.append(torch.linalg.inv(lhs).matmul(vv[..., None])[..., 0])
        sync()
        split[1] += time.perf_counter() - started
    return torch.cat(out)


def ihv_cg(model, z, xt, v, t, hvp=None):
    """CG H^-1 v on a given Hessian-vector product, or on a graph built at z. Returns (u, #HVPs)."""
    if hvp is None:
        zg, _, g = _newton_value_grad(model, z, xt, t[:, None], create_graph=True)
        hvp = lambda p: torch.autograd.grad(g, zg, grad_outputs=p, retain_graph=True)[0].detach()  # noqa: E731
    return batched_cg(hvp, v, v.shape[1] + 2, torch.full_like(t, 1e-6))


def rel_diff(a, b):
    return ((a - b).norm(dim=1) / b.norm(dim=1)).max().item()


def accuracy(args, data):
    solvers = {
        'lbfgs (train)': TRAIN_INNER['plain'], 'wolfe (train)': TRAIN_INNER['wolfe'],
        'wolfe tol1e-4 cap100': TorchlbfgsInvParams(
            lbfgs_params=dict(tolerance_grad=1e-4, line_search_fn='strong_wolfe'), max_iter=100),
        'newton (train)': TRAIN_INNER['newton'],
    }
    for run in args.runs:
        model = load(args.results, run, args.device)
        inner = {k: [] for k in solvers}
        ihv = {k: [] for k in ('brute8', 'brute128', 'cg-reuse', 'cg-build')}
        err, n_hvp = {'cg-reuse': [], 'cg-build': []}, []
        for i, b in enumerate(data):
            t, xt, x0 = b['t'], b['Xt'], b['X0']
            for name, params in solvers.items():
                stats = {}
                dt, _, z = timed(lambda: ofm_inverse(model, xt, t[:, None], params, stats))
                r = residual(model, z, xt, t[:, None])
                inner[name].append((dt, r.median().item(), r.max().item(), (r <= 1e-2).float().mean().item()))
            z0 = z.detach()  # newton's solution (the last solver)
            v = (2 * (x0 - z0) / (t[:, None] + EPS)).detach()
            rows = stats['hvp_rows']
            if i == 0:  # warm-up
                continue
            with freeze_context(model):
                for chunk in (8, 128):
                    dt, _, ref = timed(lambda: ihv_brute(model, z0, v, t, chunk))
                    ihv[f'brute{chunk}'].append(dt)
            dt, _, (u, n) = timed(lambda: ihv_cg(model, None, None, v[rows], t[rows], stats['hvp']))
            ihv['cg-reuse'].append(dt)
            n_hvp.append(n)
            err['cg-reuse'].append(rel_diff(u, ref[rows]))
            dt, _, (u, _) = timed(lambda: ihv_cg(model, z0[rows], xt[rows], v[rows], t[rows]))
            ihv['cg-build'].append(dt)
            err['cg-build'].append(rel_diff(u, ref[rows]))
            del stats['hvp']
        print(f'\n== {run} checkpoint ==\nInner solve (residual = per-sample max|grad f|):')
        for name, rs in inner.items():
            a = np.array(rs[1:])
            print(f'  {name:22s} {np.median(a[:, 0]):6.3f} s   residual median {np.median(a[:, 1]):.2e}  '
                  f'max {np.median(a[:, 2]):.2e}   samples <= 1e-2: {a[:, 3].mean():.0%}')
        print("H^-1 v at Newton-CG's solution:")
        for name, ts in ihv.items():
            extra = f'   max rel. diff vs brute force {max(err[name]):.1e}' if name in err else ''
            print(f'  {name:10s} {np.median(ts):7.4f} s{extra}')
        print(f'  CG Hessian-vector products per solve: median {int(np.median(n_hvp))}', flush=True)


def iteration(args, data):
    for run in args.runs:
        model = load(args.results, run, args.device)
        params = TRAIN_INNER[run if run in TRAIN_INNER else 'plain']
        rec = {k: [] for k in ('inner', 'brute8', 'brute32', 'brute128', 'cg', 'backward')}
        memory, split = {}, {k: [] for k in (8, 32, 128)}
        for i, b in enumerate(data):
            t, xt, x0 = b['t'], b['Xt'], b['X0']
            model.train().requires_grad_(True)
            res = {}
            res['inner'], _, z = timed(lambda: ofm_inverse(model, xt, t[:, None], params, {}))
            z = z.detach()
            v = (2 * (x0 - z) / (t[:, None] + EPS)).detach()
            with freeze_context(model):
                for chunk in (8, 32, 128):
                    sp = [0., 0.]
                    res[f'brute{chunk}'], memory[f'brute{chunk}'], ref = timed(
                        lambda: ihv_brute(model, z, v, t, chunk, sp))
                    split[chunk].append(sp)
                res['cg'], memory['cg'], (u, _) = timed(lambda: ihv_cg(model, z, xt, v, t))
            assert rel_diff(u, ref) < 1e-3

            def backward():
                model.zero_grad(set_to_none=True)
                (u * model.push(z)).sum(1).mean().backward()
            res['backward'], _, _ = timed(backward)
            if i:
                for k, x in res.items():
                    rec[k].append(x)
        med = {k: np.median(x) for k, x in rec.items()}
        print(f'\n== {run} checkpoint, {run if run in TRAIN_INNER else "plain"} inner solve ==')
        for k in rec:
            extra = ''
            if k.startswith('brute'):
                sp = np.median(np.array(split[int(k[5:])][1:]), 0)
                extra = f'  (Hessians {sp[0]:.3f} s + inverse {sp[1]:.3f} s)  peak extra memory {memory[k]:.0f} MiB'
            elif k == 'cg':
                extra = f'  peak extra memory {memory[k]:.0f} MiB'
            print(f'  {k:9s} {med[k]:7.4f} s{extra}')
        rest = med['inner'] + med['backward']
        print(f'  iteration: brute8 {rest + med["brute8"]:.3f} s, brute128 {rest + med["brute128"]:.3f} s, '
              f'cg {rest + med["cg"]:.3f} s  ->  x{(rest + med["brute8"]) / (rest + med["cg"]):.2f} vs chunk 8, '
              f'x{(rest + med["brute128"]) / (rest + med["cg"]):.2f} vs chunk 128', flush=True)


def tolerance(args, data):
    for run in args.runs:
        model = load(args.results, run, args.device)
        print(f'\n== {run} checkpoint ==  (residual = per-sample max|grad f|)')
        print(f'  {"tol":>6s} {"forcing":>7s} {"time s":>7s} {"newton it (mean/max)":>20s} {"HVPs":>5s} '
              f'{"resid median":>12s} {"resid max":>9s} {"unconv":>6s}')
        for forcing in (.5, .1):
            for tol in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
                params = NewtonCGInvParams(tolerance_grad=tol, max_iter=50, cg_forcing=forcing, keep_hvp=True)
                rows = []
                for b in data:
                    t, xt = b['t'][:, None], b['Xt']
                    stats = {}
                    dt, _, z = timed(lambda: ofm_inverse(model, xt, t, params, stats))
                    stats.pop('hvp', None)
                    r = residual(model, z, xt, t)
                    it = stats['per_sample_iterations'].float()
                    rows.append((dt, it.mean().item(), it.max().item(), stats['hvp_passes'],
                                 r.median().item(), r.max().item(), stats['unconverged']))
                a = np.median(np.array(rows[1:]), 0)
                print(f'  {tol:6.0e} {forcing:7.1f} {a[0]:7.3f} {a[1]:10.1f} / {a[2]:<8.0f} {a[3]:5.0f} '
                      f'{a[4]:12.1e} {a[5]:9.1e} {a[6]:6.0f}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('accuracy', 'iteration', 'tolerance'))
    p.add_argument('--ffhq-data', type=Path, required=True)
    p.add_argument('--results', type=Path, default=HERE / 'ffhq_results', help='Directory of <run>/seed_42/model.pt')
    p.add_argument('--runs', nargs='+', help='Checkpoints (default: wolfe newton; iteration: plain wolfe newton)')
    p.add_argument('--batches', type=int, default=8, help='Batches of 128; the first is a discarded warm-up')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.runs is None:
        args.runs = ['plain', 'wolfe', 'newton'] if args.mode == 'iteration' else ['wolfe', 'newton']
    print(torch.cuda.get_device_name(), flush=True)
    sampler = FFHQBatches(args.seed, args.ffhq_data)
    data = [sampler.sample(128, args.device) for _ in range(args.batches)]
    globals()[args.mode](args, data)


if __name__ == '__main__':
    main()
