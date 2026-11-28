"""Evaluate the raw and EMA maps saved by ofm_notebooks/toy8gau_v2cpf.ipynb on the held-out batch.

The notebook keeps only end-of-training weights (ckpt.pt holds the raw model and both
EMA copies). This writes <notebook dir>/maps/iter_XXXXXX.npz in the format train.py uses,
so plot_maps.py can plot it, and prints the metrics.

Usage:
  python cc_experiments/eval_notebook_maps.py ofm_notebooks/gau_v2cpf_cap10 ofm_notebooks/gau_v2cpf
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import HELDOUT_SEED, Batches, map_metrics, new_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', type=Path, nargs='+', help='Notebook output directories containing ckpt.pt')
    p.add_argument('--size', type=int, default=1024)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    heldout = Batches(HELDOUT_SEED).sample(args.size, args.device)
    rows = []
    for run in args.runs:
        state = torch.load(run / 'ckpt.pt', map_location='cpu', weights_only=False)
        iteration = state['iteration'] - 1
        # The notebook's EMA(0, betas=[0.999, 0.99]) stores copies in that order.
        weights = [('raw', state['model'])] + list(zip(('ema0.999', 'ema0.99'), state['ema_models']))
        arrays = dict(x0=heldout['X0'].cpu().numpy(), x1=heldout['X1'].cpu().numpy())
        for name, state_dict in weights:
            model = new_model(1024, 1024, args.device, True)
            model.load_state_dict(state_dict)
            prediction = model.push_nograd(heldout['X0'])
            arrays[f'pred_{name}'] = prediction.cpu().numpy()
            rows.append(dict(run=str(run), iteration=iteration, weights=name, **map_metrics(prediction, heldout)))
        (run / 'maps').mkdir(exist_ok=True)
        np.savez_compressed(run / 'maps' / f'iter_{iteration:06d}.npz', iteration=iteration, **arrays)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
