"""Plot held-out maps saved by train.py (runs/<method>/seed_<seed>/maps/*.npz).

Writes two figures to --output:
  <name>_maps.png   pushed held-out points for raw and EMA weights at selected iterations
  <name>_w2.png     held-out sliced W2 and p99 displacement over training (needs profile.csv)

Usage:
  python cc_experiments/plot_maps.py cc_experiments/runs/plain/seed_42
  python cc_experiments/plot_maps.py RUN_DIR --iterations 14999 16499 17499 19999 29999
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WEIGHTS = [('raw', 'Raw weights', '#2a78d6'),
           ('ema0.999', 'EMA β=0.999', '#eb6834'),
           ('ema0.99', 'EMA β=0.99', '#1baf7a')]
TARGET = '#b9b8b2'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
# Sliced W2 of a fresh 1024-point target sample against the held-out target
# (100 draws, 5th-95th percentile): what a perfect map scores on this batch.
PERFECT_MAP_BAND = (.128, .273)
LIMIT = 6.  # half-width of the map panels; points beyond it are counted, not drawn


def style(ax):
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def load_maps(paths):
    maps = {}
    for path in paths:
        with np.load(path) as z:
            maps[int(z['iteration'])] = {k: z[k] for k in z.files}
    return dict(sorted(maps.items()))


def sliced_w2(a, b):
    angle = np.arange(128) * (np.pi / 128)
    d = np.stack((np.cos(angle), np.sin(angle)))
    return float(np.sqrt(np.mean((np.sort(a @ d, 0) - np.sort(b @ d, 0)) ** 2)))


def pick_iterations(maps, profile):
    """Before the first spike, the first evaluations after it, and the last one."""
    its = list(maps)
    if len(its) <= 6:
        return its
    if profile is None or not (profile['spike_ratio'] >= 4).any():
        return sorted({its[round(k)] for k in np.linspace(0, len(its) - 1, 6)})
    spike = int(profile.loc[profile['spike_ratio'] >= 4, 'iteration'].iloc[0])
    before = [i for i in its if i < spike][-1:]
    after = [i for i in its if i > spike]
    # last eval before the spike, the first two after it, then evenly spaced to the end
    rest = [after[round(k)] for k in np.linspace(2, len(after) - 1, 3)] if len(after) > 2 else []
    return sorted(set(before + after[:2] + rest))


def plot_maps(maps, iterations, title, out, n_lines=64):
    present = [w for w in WEIGHTS if any(f'pred_{w[0]}' in maps[i] for i in iterations)]
    # rows = weights, columns = iterations; a single iteration is laid out as one row
    single = len(iterations) == 1
    shape = (1, len(present)) if single else (len(present), len(iterations))
    fig, grid = plt.subplots(*shape, squeeze=False, figsize=(3.6 * shape[1], 3.6 * shape[0] + .9),
                             dpi=130, sharex=True, sharey=True)
    axes = grid.T if single else grid
    for c, it in enumerate(iterations):
        m = maps[it]
        x0, x1 = m['x0'], m['x1']
        lines = np.random.default_rng(0).choice(len(x0), n_lines, replace=False)
        for r, (key, label, color) in enumerate(present):
            ax = axes[r, c]
            style(ax)
            ax.scatter(*x1.T, s=3, color=TARGET, lw=0, label='held-out target')
            if f'pred_{key}' not in m:
                ax.text(.5, .5, 'not saved', ha='center', va='center', color=MUTED, transform=ax.transAxes)
                continue
            p = m[f'pred_{key}']
            inside = (np.abs(p) <= LIMIT).all(1)
            for i in lines:  # source point -> mapped point, for a fixed subset
                ax.plot(*np.stack((x0[i], p[i])).T, color=MUTED, lw=.35, alpha=.6, zorder=1)
            ax.scatter(*p[inside].T, s=3, color=color, lw=0, zorder=2, label='mapped source')
            disp = np.linalg.norm(p - x0, axis=1)
            note = f'W₂ {sliced_w2(p, x1):.3g}\nmax shift {disp.max():.3g}'
            if (~inside).any():
                note += f'\n{(~inside).sum()} pts off-panel'
            ax.text(.03, .97, note, ha='left', va='top', fontsize=7.5, color=INK, transform=ax.transAxes,
                    bbox=dict(fc='white', ec='none', alpha=.75, pad=1.5))
            ax.set_xlim(-LIMIT, LIMIT)
            ax.set_ylim(-LIMIT, LIMIT)
            ax.set_aspect('equal')
            if single:
                ax.set_title(f'{label}, iteration {it}', fontsize=10)
            else:
                if r == 0:
                    ax.set_title(f'iteration {it}', fontsize=10)
                if c == 0:
                    ax.set_ylabel(label, fontsize=10)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=4, color=TARGET, label='held-out target samples')]
    handles += [plt.Line2D([], [], ls='', marker='o', ms=4, color=col, label=f'{lab}: ∇Ψ(x₀)') for _, lab, col in present]
    handles += [plt.Line2D([], [], color=MUTED, lw=.8, label=f'x₀ → ∇Ψ(x₀), {n_lines} fixed points')]
    ncol = min(len(handles), max(2, shape[1]))
    rows = -(-len(handles) // ncol)
    height = fig.get_figheight()
    fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=11, x=.01, ha='left')
    fig.tight_layout(rect=(0, (.25 * rows + .1) / height, 1, 1 - .45 / height))
    fig.savefig(out)
    plt.close(fig)


def plot_curves(profile, title, out):
    evals = profile.dropna(subset=['heldout_sliced_w2'])
    spikes = profile.loc[profile['spike_ratio'] >= 4, 'iteration']
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), dpi=130)
    panels = [('heldout_sliced_w2', 'Held-out sliced W₂ (log scale)'),
              ('heldout_disp_p99', 'p99 of ‖∇Ψ(x₀) − x₀‖ on held-out (log scale)')]
    for ax, (column, label) in zip(axes, panels):
        style(ax)
        for key, name, color in WEIGHTS:
            col = column if key == 'raw' else f'{column}_{key}'
            if col in evals:
                ax.plot(evals['iteration'], evals[col], color=color, lw=2, label=name)
        if column == 'heldout_sliced_w2':
            ax.axhspan(*PERFECT_MAP_BAND, color=GRID, alpha=.8, lw=0, label='perfect-map range (5–95%)')
        for k, s in enumerate(spikes):
            ax.axvline(s, color=MUTED, lw=.5, ls=':', label='loss spike (≥4× median)' if k == 0 else None)
        ax.set_yscale('log')
        ax.set_xlabel('iteration')
        ax.set_ylabel(label)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=12, x=.01, ha='left')
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path, help='Run directory with maps/ (and profile.csv), or a directory of .npz files')
    p.add_argument('--iterations', type=int, nargs='+', help='Iterations to show (default: around the first spike)')
    p.add_argument('--output', type=Path, help='Output directory (default: <run>/plots)')
    p.add_argument('--name', help='File name prefix (default: method name)')
    args = p.parse_args()
    folder = args.run / 'maps' if (args.run / 'maps').is_dir() else args.run
    maps = load_maps(sorted(folder.glob('*.npz')))
    if not maps:
        p.error(f'No .npz maps in {folder}')
    profile = pd.read_csv(args.run / 'profile.csv') if (args.run / 'profile.csv').exists() else None
    name = args.name or (args.run.parent.name if args.run.name.startswith('seed_') else args.run.name)
    out = args.output or args.run / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    iterations = args.iterations or pick_iterations(maps, profile)
    missing = [i for i in iterations if i not in maps]
    if missing:
        p.error(f'No saved map for iterations {missing}; available: {list(maps)}')
    plot_maps(maps, iterations, f'{name}: held-out source points pushed through the learned map', out / f'{name}_maps.png')
    print(out / f'{name}_maps.png')
    if profile is not None and 'heldout_sliced_w2' in profile:
        plot_curves(profile, f'{name}: held-out map quality, raw vs EMA weights', out / f'{name}_w2.png')
        print(out / f'{name}_w2.png')


if __name__ == '__main__':
    main()
