"""Compare final FFHQ models on held-out data with one common, accurate inverse solver.

Training logs each run's loss with that run's own inverse, so a less accurate solver also
changes the logged number. This script re-measures every model the same way:

  * OFM loss: N held-out adults (x0), each paired with the same K held-out children (x1) and
    times t ~ U(0, 1) for every model; z0 from Newton-CG at tolerance 1e-4; per-sample loss
    |2 (x0 - z0) / (t + 1e-5)|^2 as in training. Pairing the draws across models lets
    per-adult differences be compared with a paired standard error.
  * Held-out sliced W2 between all pushed held-out adults and the held-out children,
    with 1,024 random projections (training logs use 1,024 points and 128 projections).

Writes <out>/summary.csv and <out>/per_source.npz (per-adult mean losses for every model),
which plot_heldout_faces.py uses to pick examples.

Usage:
  python cc_experiments/evaluate_heldout.py cc_experiments/ffhq_results/*/seed_42/model.pt \
      --ffhq-data DIR --out cc_experiments/ffhq_results/heldout_eval
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ffhq import load_latents, split_indices
from train import EPS, Config, new_model
from ofmsrc.inverse import NewtonCGInvParams, ofm_inverse

T_RESTRICTED = (.01, .85)  # time range of the restricted methods


def load_models(path, device):
    """(label, model) for the raw weights and, when saved, the EMA 0.999 copy."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    config = Config(**{**state['config'], 'ffhq_data': None})
    name = path.parent.parent.name
    out = []
    weights = [(name, state['model'])]
    if state.get('ema'):
        weights.append((f'{name} (EMA 0.999)', state['ema'][0]))
    for label, w in weights:
        model = new_model(config.width, 128, device, True, config.strong_convexity, ffhq=True)
        model.load_state_dict(w)
        model.eval().requires_grad_(False)
        out.append((label, model, state['next_iteration']))
    return out


def sliced_w2(a, b, directions):
    pa, pb = (a @ directions).sort(0).values, (b @ directions).sort(0).values
    return (pa - pb).square().mean().sqrt().item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('models', type=Path, nargs='+')
    p.add_argument('--ffhq-data', type=Path, required=True)
    p.add_argument('--sources', type=int, default=512, help='Held-out adults (default 512)')
    p.add_argument('--draws', type=int, default=16, help='(x1, t) draws per adult (default 16)')
    p.add_argument('--seed', type=int, default=8191)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    latents, ages = load_latents(args.ffhq_data)
    adults, children = split_indices(ages, train=False)
    rng = np.random.default_rng(args.seed)
    source_idx = rng.choice(adults, args.sources, replace=False)
    target_idx = rng.choice(children, (args.sources, args.draws))
    t = torch.from_numpy(rng.uniform(0, 1, (args.sources, args.draws))).float()
    x0 = torch.from_numpy(latents[np.repeat(source_idx, args.draws)]).to(args.device)
    x1 = torch.from_numpy(latents[target_idx.reshape(-1)]).to(args.device)
    t = t.reshape(-1).to(args.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    restricted = ((t >= T_RESTRICTED[0]) & (t <= T_RESTRICTED[1])).cpu().numpy()
    all_adults = torch.from_numpy(latents[adults]).to(args.device)
    all_children = torch.from_numpy(latents[children]).to(args.device)
    n = min(len(all_adults), len(all_children))
    pick = np.random.default_rng(args.seed + 1)
    all_adults = all_adults[pick.choice(len(all_adults), n, replace=False)]
    all_children = all_children[pick.choice(len(all_children), n, replace=False)]
    directions = torch.nn.functional.normalize(
        torch.randn(latents.shape[1], 1024, generator=torch.Generator().manual_seed(args.seed)), dim=0).to(args.device)

    rows, per_source = [], {}
    params = NewtonCGInvParams(tolerance_grad=1e-4, max_iter=100)
    for path in args.models:
        for label, model, iteration in load_models(path, args.device):
            losses, unconverged, residual = [], 0, 0.
            for i in range(0, len(xt), args.batch):
                stats = {}
                z = ofm_inverse(model, xt[i:i + args.batch], t[i:i + args.batch, None], params, stats)
                v = 2 * (x0[i:i + args.batch] - z) / (t[i:i + args.batch, None] + EPS)
                losses.append(v.square().sum(1).cpu())
                unconverged += stats['unconverged']
                residual = max(residual, stats['norms_max'])
            loss = torch.cat(losses).double().numpy()
            per_source[label] = loss.reshape(args.sources, args.draws).mean(1)
            pushed = torch.cat([model.push_nograd(c) for c in all_adults.split(args.batch)])
            rows.append(dict(model=label, iterations=iteration, heldout_loss=loss.mean(),
                             heldout_loss_se=per_source[label].std(ddof=1) / np.sqrt(args.sources),
                             heldout_loss_restricted_t=loss[restricted].mean(),
                             sliced_w2=sliced_w2(pushed, all_children, directions),
                             identity_w2=sliced_w2(all_adults, all_children, directions),
                             inverse_unconverged=unconverged, inverse_max_residual=residual))
            print({k: (f'{x:.5g}' if isinstance(x, float) else x) for k, x in rows[-1].items()}, flush=True)
    summary = pd.DataFrame(rows)
    if 'plain' in per_source:  # paired difference against plain L-BFGS
        base = per_source['plain']
        summary['loss_minus_plain'] = [(per_source[m] - base).mean() for m in summary.model]
        summary['loss_minus_plain_se'] = [(per_source[m] - base).std(ddof=1) / np.sqrt(args.sources)
                                          for m in summary.model]
    summary.to_csv(args.out / 'summary.csv', index=False)
    np.savez(args.out / 'per_source.npz', source_index=source_idx, **per_source)
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.5g}'))


if __name__ == '__main__':
    main()
