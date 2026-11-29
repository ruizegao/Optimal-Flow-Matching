#!/usr/bin/env bash
# Matched replays of `plain` from its iteration-16000 snapshot to LAST, one change per arm:
#   baseline : unchanged
#   refine   : float64 per-sample Newton polish of every inverse from REFINE_FROM on
#   clip     : parameter-gradient norm clipped to CLIP
# Held-out maps are evaluated every 100 iterations. Then plots the arms together.
# Usage (repository root): CUDA_VISIBLE_DEVICES=3 bash cc_experiments/replay_arms.sh
set -euo pipefail
PY=${PY:-/local-scratch/localhome/rga125/miniforge3/envs/ofm/bin/python}
SRC=cc_experiments/runs/plain/seed_42
OUT=cc_experiments/runs/arms
LAST=${LAST:-17500}; REFINE_FROM=${REFINE_FROM:-16400}; CLIP=${CLIP:-5}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COMMON="--method plain --seed 42 --device cuda --iterations $LAST --batch-size 1024 --width 1024
        --hessian-chunk 128 --pretrain-steps 200 --tolerance 0.01 --retry-displacement 25
        --t-min 0.01 --t-max 0.85 --eval-every 100"

run_arm() {  # name, extra args
    local dir=$OUT/$1 run=$OUT/$1/plain/seed_42
    if [ ! -e "$run/ckpt.pt" ]; then
        mkdir -p "$run"; cp "$SRC/snapshots/ckpt_016000.pt" "$run/ckpt.pt"; cp "$SRC/profile.csv" "$run/profile.csv"
    fi
    $PY -u cc_experiments/train.py $COMMON --output "$dir" "${@:2}" > "$OUT/$1.log" 2>&1
    echo "arm $1 finished ($(date))"
}
mkdir -p "$OUT"
echo "== arms started ($(date))"
run_arm baseline &
run_arm refine --refine-inverse-from "$REFINE_FROM" &
run_arm clip --clip-grad-norm "$CLIP" &
wait

echo "== comparison"
$PY - "$OUT" "$SRC/profile.csv" <<'PYEOF'
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
out, original = sys.argv[1], sys.argv[2]
arms = {'baseline (replay)': ('baseline', '#52514e'), 'float64 inverse from 16400': ('refine', '#2a78d6'),
        'gradient clip 5': ('clip', '#eb6834')}
data = {k: pd.read_csv(f'{out}/{d}/plain/seed_42/profile.csv').set_index('iteration').loc[16000:] for k, (d, _) in arms.items()}
fig, ax = plt.subplots(1, 3, figsize=(19, 4.8), dpi=130)
for k, (d, c) in arms.items():
    p = data[k]; e = p.dropna(subset=['heldout_sliced_w2'])
    ax[0].plot(p.index, p.true_loss.rolling(20, min_periods=1).median(), color=c, lw=1.5, label=k)
    ax[1].plot(e.index, e.heldout_sliced_w2, color=c, lw=2, marker='o', ms=3, label=k)
    ax[2].plot(e.index, e['heldout_sliced_w2_ema0.999'], color=c, lw=2, marker='o', ms=3, label=k)
for a, title in zip(ax, ['Training true_loss (rolling median of 20, log)', 'Held-out sliced W2, raw weights (log)',
                         'Held-out sliced W2, EMA 0.999 (log)']):
    a.set_yscale('log'); a.set_title(title, loc='left'); a.set_xlabel('iteration'); a.axvline(16462, color='#b9b8b2', ls=':', lw=1)
    if a is not ax[0]: a.axhspan(.128, .273, color='#e4e3df', lw=0)
    a.grid(True, color='#e4e3df', lw=.6); [a.spines[s].set_visible(False) for s in ('top', 'right')]
ax[1].legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{out}/arms_comparison.png')
rows = []
for k, p in data.items():
    e = p.dropna(subset=['heldout_sliced_w2'])
    rows.append(dict(arm=k, max_true_loss=p.true_loss.max(), spikes_4x=int((p.spike_ratio >= 4).sum()),
                     cap_hits=int(p.cap_hit.sum()), **{f'W2@{i}': e.heldout_sliced_w2.get(i) for i in (16399, 16499, 16999, 17499)}))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f'figure: {out}/arms_comparison.png')
PYEOF
echo "== done ($(date))"
