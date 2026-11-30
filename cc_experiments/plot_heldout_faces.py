"""Show held-out adults where one FFHQ model beats another most, and where it loses most.

Reads per_source.npz from evaluate_heldout.py (per-adult mean held-out OFM loss for each
model). Among held-out adults that have a test image, it takes the --count adults with the
largest loss advantage of model B over model A and the --count with the largest disadvantage.
It decodes both models' translations with the ALAE decoder (needs the full ffhq.py cache).

Usage:
  python cc_experiments/plot_heldout_faces.py cc_experiments/ffhq_results/heldout_eval \
      cc_experiments/ffhq_results/plain/seed_42/model.pt cc_experiments/ffhq_results/newton/seed_42/model.pt \
      --ffhq-data DIR
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch

from ffhq import TRAIN_SIZE, load_latents
from train import Config, new_model
from visualize_ffhq import decode_faces, load_decoder


def load(path, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    config = Config(**{**state['config'], 'ffhq_data': None})
    model = new_model(config.width, 128, device, True, config.strong_convexity, ffhq=True)
    model.load_state_dict(state['model'])
    return path.parent.parent.name, model.eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('eval_dir', type=Path)
    p.add_argument('model_a', type=Path)
    p.add_argument('model_b', type=Path)
    p.add_argument('--ffhq-data', type=Path, required=True)
    p.add_argument('--count', type=int, default=4)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    (name_a, model_a), (name_b, model_b) = load(args.model_a, args.device), load(args.model_b, args.device)
    per = np.load(args.eval_dir / 'per_source.npz')
    source, loss_a, loss_b = per['source_index'], per[name_a], per[name_b]
    images = np.load(args.ffhq_data / 'test_images.npy', mmap_mode='r')
    has_image = np.flatnonzero(source - TRAIN_SIZE < len(images))
    diff = loss_b[has_image] - loss_a[has_image]  # negative: model B better
    order = np.argsort(diff)
    picks = [('better', i) for i in has_image[order[:args.count]]] + \
            [('worse', i) for i in has_image[order[::-1][:args.count]]]
    latents, _ = load_latents(args.ffhq_data)
    x0 = torch.from_numpy(latents[source[[i for _, i in picks]]]).to(args.device)
    decoder = load_decoder(args.ffhq_data, args.device)
    faces = {name: decode_faces(decoder, model.push_nograd(x0)) for name, model in ((name_a, model_a), (name_b, model_b))}

    fig, axes = plt.subplots(3, len(picks), figsize=(2.1 * len(picks), 7.4), layout='constrained')
    for c, (kind, i) in enumerate(picks):
        cells = [(images[source[i] - TRAIN_SIZE], 'held-out adult'),
                 (faces[name_a][c], f'{name_a}: loss {loss_a[i]:.0f}'),
                 (faces[name_b][c], f'{name_b}: loss {loss_b[i]:.0f}')]
        for r, (image, label) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(image)
            ax.set(xticks=[], yticks=[], frame_on=False)
            ax.set_xlabel(label, fontsize=8)
        axes[0, c].set_title(f'{name_b} {kind}\nΔloss {loss_b[i] - loss_a[i]:+.0f}', fontsize=9,
                             color='#08785D' if kind == 'better' else '#B55323')
    fig.suptitle(f'Held-out adults where {name_b} has the lowest (left) and highest (right) OFM loss '
                 f'relative to {name_a}\n(per-adult mean over the same 16 children and times; '
                 f'mean Δ over all 512 adults {np.mean(loss_b - loss_a):+.1f})', fontsize=10)
    out = args.eval_dir / f'faces_{name_a}_vs_{name_b}.png'
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == '__main__':
    main()
