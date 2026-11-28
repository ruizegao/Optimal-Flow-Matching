"""Was the inverse wrong, or the model? Per-sample analysis of captured batches.

For each capture in <run>/spikes/iter_*.pt (trainer state before that iteration's update,
the batch, and the z0 used in training) this:
  1. replays the training inverse solve with per-call recording, to get the L-BFGS
     iterations of each solver call and to check the replay matches the captured z0;
  2. computes per-sample t, residual r, the loss-error bound 2|r|/((1-t)(t+eps)),
     and the displacement |z0 - x_t|;
  3. solves every sample's inverse in float64 with damped Newton, once from x_t and
     once from the training z0, and records whether each solve is certified
     (bound <= --certify);
  4. compares the OFM loss and the parameter gradient computed with the training z0
     against those computed with the float64 z0.

Writes <out>/summary.csv (one row per capture), <out>/samples_iter_XXXXXX.csv (all samples),
and prints the samples that matter most.

Usage: python cc_experiments/trigger_analysis.py RUN_DIR [--first N --last M] [--out DIR]
"""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from diagnose import refine
from train import EPS, Config, Trainer
from ofmsrc.inverse import ofm_inverse


def parameter_gradient(trainer, batch, z):
    step = trainer.prepare(batch, inverse=z)
    trainer.model.zero_grad(set_to_none=True)
    if not torch.isfinite(step['proxy']):
        return step, None
    step['proxy'].backward()
    grad = torch.cat([p.grad.flatten() for p in trainer.model.parameters() if p.grad is not None]).detach()
    trainer.model.zero_grad(set_to_none=True)
    return step, grad


def analyse(path, device, chunk, certify):
    capture = torch.load(path, map_location='cpu', weights_only=False)
    state = capture['state']
    iteration = state['next_iteration']
    trainer = Trainer(Config(**state['config']), device, state)
    batch = {k: v.to(device) for k, v in capture['batch'].items()}
    z_train = capture['z'].to(device)
    xt, x0, t = batch['Xt'], batch['X0'], batch['t']

    # 1. replay the solve with per-call recording
    params = replace(trainer.inverse_params, record_steps=True)
    stats = {}
    z_replay = ofm_inverse(trainer.model, xt, t[:, None], params, stats)
    per_call = np.diff(stats['step_n_iter']).astype(int).tolist()

    # 2. per-sample quantities at the training z0 (float32, as in training)
    push = trainer.model.push_nograd(z_train)
    r_train = ((1 - t[:, None]) * z_train + t[:, None] * push - xt).norm(dim=1)
    bound_train = 2 * r_train / ((1 - t) * (t + EPS))
    v_train = 2 * (x0 - z_train) / (t[:, None] + EPS)

    # 3. float64 per-sample Newton from x_t and from the training z0
    model64 = Trainer(Config(**state['config']), 'cpu', state).model.double()
    cpu_batch = {k: v.cpu() for k, v in capture['batch'].items()}
    z_a, v_a, r_a, b_a, *_ = refine(model64, cpu_batch, chunk)
    z_b, v_b, r_b, b_b, *_ = refine(model64, cpu_batch, chunk, start=z_train.cpu())
    cert_a, cert_b = (b_a <= certify), (b_b <= certify)

    # 4. loss and gradient with training z0 vs float64 z0 (from x_t)
    step_train, g_train = parameter_gradient(trainer, batch, z_train)
    step_ref, g_ref = parameter_gradient(trainer, batch, z_a.float().to(device))
    cosine = (torch.nn.functional.cosine_similarity(g_train, g_ref, dim=0).item()
              if g_train is not None and g_ref is not None else float('nan'))

    tt = t.cpu().double()
    samples = pd.DataFrame(dict(
        sample=np.arange(len(tt)), t=tt.numpy(),
        disp_train=(z_train - xt).norm(dim=1).cpu().numpy(),
        residual_train=r_train.cpu().numpy(), bound_train=bound_train.cpu().numpy(),
        loss_train=v_train.square().sum(1).cpu().numpy(),
        disp_ref=(z_a - xt.cpu().double()).norm(dim=1).numpy(),
        residual_ref=r_a.numpy(), bound_ref=b_a.numpy(), certified_ref=cert_a.numpy(),
        loss_ref=v_a.square().sum(1).numpy(),
        z_train_minus_ref=(z_train.cpu().double() - z_a).norm(dim=1).numpy(),
        residual_from_train=r_b.numpy(), certified_from_train=cert_b.numpy(),
        ref_starts_agree=(z_a - z_b).norm(dim=1).numpy(),
    ))
    summary = dict(
        iteration=iteration, captured_true_loss=capture['metrics']['true_loss'],
        replay_matches_capture=(z_replay - z_train).abs().max().item(),
        solver_calls=len(per_call), lbfgs_iterations_per_call=' '.join(map(str, per_call)),
        lbfgs_iterations_total=int(sum(per_call)),
        max_residual_train=r_train.max().item(), max_bound_train=bound_train.max().item(),
        t_at_max_bound=tt[bound_train.argmax().item()].item(),
        max_disp_train=samples.disp_train.max(), t_at_max_disp=samples.t[samples.disp_train.idxmax()],
        loss_train=step_train['true_loss'], loss_ref=step_ref['true_loss'],
        ref_certified=int(cert_a.sum()), ref_certified_from_train_start=int(cert_b.sum()),
        n_samples=len(tt), max_ref_starts_disagree=samples.ref_starts_agree.max(),
        max_z_train_minus_ref=samples.z_train_minus_ref.max(),
        t_at_max_z_error=samples.t[samples.z_train_minus_ref.idxmax()],
        grad_norm_train=g_train.norm().item() if g_train is not None else float('nan'),
        grad_norm_ref=g_ref.norm().item() if g_ref is not None else float('nan'),
        grad_cosine=cosine,
    )
    return summary, samples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--last', type=int, default=math.inf)
    p.add_argument('--out', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--hessian-chunk', type=int, default=128)
    p.add_argument('--certify', type=float, default=1e-6, help='Max loss-error bound for a certified float64 solve')
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = args.out or args.run / 'trigger_analysis'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((args.run / 'spikes').glob('iter_*.pt')):
        i = int(path.stem.split('_')[1])
        if not args.first <= i <= args.last:
            continue
        summary, samples = analyse(path, args.device, args.hessian_chunk, args.certify)
        samples.to_csv(out / f'samples_iter_{i:06d}.csv', index=False)
        rows.append(summary)
        pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)
        s = summary
        print(f"\n=== iteration {i}: loss train {s['loss_train']:.4g} vs float64 {s['loss_ref']:.4g}; "
              f"certified {s['ref_certified']}/{s['n_samples']} (from train z0: {s['ref_certified_from_train_start']}); "
              f"grad norm {s['grad_norm_train']:.4g} vs {s['grad_norm_ref']:.4g}, cosine {s['grad_cosine']:.3f}")
        print(f"    L-BFGS iterations per call: {s['lbfgs_iterations_per_call']} (total {s['lbfgs_iterations_total']}); "
              f"replay vs capture max |dz| {s['replay_matches_capture']:.2e}")
        cols = ['sample', 't', 'disp_train', 'disp_ref', 'z_train_minus_ref', 'residual_train', 'bound_train',
                'loss_train', 'loss_ref', 'certified_ref', 'ref_starts_agree']
        print('    largest z0 error (training vs float64):')
        print(samples.nlargest(4, 'z_train_minus_ref')[cols].to_string(index=False, float_format=lambda x: f'{x:.4g}'))
        print('    largest training loss contributions:')
        print(samples.nlargest(4, 'loss_train')[cols].to_string(index=False, float_format=lambda x: f'{x:.4g}'))


if __name__ == '__main__':
    main()
