"""Experimental: compare L-BFGS (plain, convexity_runs.sh) and Newton-CG (newton_runs.sh) runs, with and without strong convexity.

Prints a summary table and writes runs/convex/convexity_comparison.png. Works on partial runs.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

RUNS = Path(__file__).parent / 'runs'
COLORS = {0.: '#52514e', .01: '#2a78d6', .1: '#eb6834'}


def runs():
    """(solver, m, seed, profile) for plain L-BFGS (runs/plain, runs/convex) and Newton-CG (runs/newton)."""
    found = [('lbfgs', 0., 42, RUNS / 'plain/seed_42/profile.csv')]
    for solver, folder, method in (('lbfgs', 'convex', 'plain'), ('newton', 'newton', 'newton')):
        for path in sorted((RUNS / folder).glob(f'm*/{method}/seed_*/profile.csv')):
            found.append((solver, float(path.parts[-4][1:]), int(path.parts[-2].split('_')[1]), path))
    return found


def main():
    rows, curves = [], []
    for solver, m, seed, path in runs():
        p = pd.read_csv(path)
        e = p.dropna(subset=['heldout_sliced_w2'])
        last = e.iloc[-1] if len(e) else {}
        rows.append(dict(
            solver=solver, m=m, seed=seed, last_iter=int(p.iteration.iloc[-1]), median_loss=p.true_loss.median(),
            max_loss=p.true_loss.max(), spikes_4x=int((p.spike_ratio >= 4).sum()),
            cap_hit_pct=100 * p.cap_hit.mean(), mean_inverse_iters=p.inner_iterations.mean(),
            mean_inverse_s=p.t_inverse.mean(), mean_ihv_s=p.t_ihv.mean(),
            max_W2=e.heldout_sliced_w2.max(), final_W2=last.get('heldout_sliced_w2'),
            final_W2_ema999=last.get('heldout_sliced_w2_ema0.999'), seconds=p.train_seconds.iloc[-1]))
        curves.append((solver, m, seed, p, e))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.4g}'))

    fig, ax = plt.subplots(1, 3, figsize=(19, 4.8), dpi=130)
    for solver, m, seed, p, e in curves:
        style = dict(color=COLORS.get(m, '#1baf7a'), ls={'lbfgs': '-', 'newton': ':'}[solver],
                     alpha=1 if seed == 42 else .6, label=f'{solver}, m={m:g}, seed {seed}')
        ax[0].plot(p.iteration, p.true_loss.rolling(50, min_periods=1).max(), lw=1, **style)
        ax[1].plot(p.iteration, p.inner_iterations.rolling(200, min_periods=1).mean(), lw=1, **style)
        ax[2].plot(e.iteration, e.heldout_sliced_w2, lw=1.8, marker='o', ms=2.5, **style)
    titles = ['Training true_loss (rolling max of 50, log)', 'Inverse-solver iterations (rolling mean of 200, log)',
              'Held-out sliced W2, raw weights (log)']
    for a, title in zip(ax, titles):
        a.set_yscale('log'); a.set_title(title, loc='left'); a.set_xlabel('iteration')
        a.grid(True, color='#e4e3df', lw=.6)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    ax[2].axhspan(.128, .273, color='#e4e3df', lw=0, label='perfect-map range')
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = RUNS / 'convex' / 'convexity_comparison.png'
    fig.savefig(out)
    print(out)


if __name__ == '__main__':
    main()
