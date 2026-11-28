#!/usr/bin/env bash
# Replay `plain` from the iteration-16000 snapshot, capture every batch in 16455-16469,
# check the replay reproduces the original run, and analyse each captured batch.
# Usage: bash cc_experiments/replay_trigger.sh   (from the repository root; GPU via CUDA_VISIBLE_DEVICES)
set -euo pipefail
PY=${PY:-/local-scratch/localhome/rga125/miniforge3/envs/ofm/bin/python}
SRC=cc_experiments/runs/plain/seed_42
OUT=cc_experiments/runs/replay_plain_16000
RUN=$OUT/plain/seed_42
FIRST=${FIRST:-16455}; LAST=${LAST:-16469}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

if [ ! -e "$RUN/ckpt.pt" ]; then
    mkdir -p "$RUN"
    cp "$SRC/snapshots/ckpt_016000.pt" "$RUN/ckpt.pt"
    cp "$SRC/profile.csv" "$RUN/profile.csv"   # train.py truncates it to the checkpoint
fi
echo "== replay training 16000 -> $LAST  ($(date))"
$PY -u cc_experiments/train.py --method plain --seed 42 --device cuda --iterations $((LAST + 1)) \
    --batch-size 1024 --width 1024 --hessian-chunk 128 --pretrain-steps 200 --tolerance 0.01 \
    --retry-displacement 25 --t-min 0.01 --t-max 0.85 --capture-range "$FIRST" "$LAST" --output "$OUT"

echo "== does the replay reproduce the original run?"
$PY - "$SRC/profile.csv" "$RUN/profile.csv" <<'PYEOF'
import sys, pandas as pd
a, b = (pd.read_csv(p).set_index('iteration') for p in sys.argv[1:])
idx = b.index[b.index >= 16000]
d = (a.loc[idx, 'true_loss'] - b.loc[idx, 'true_loss']).abs()
print(f'iterations compared: {len(idx)}, max |true_loss difference|: {d.max():.3g}, first differing (>1e-4): '
      f'{d.index[d > 1e-4][0] if (d > 1e-4).any() else None}')
print(b.loc[16455:, ['true_loss', 'inverse_max_displacement', 'inverse_max_residual', 'cap_hit']].round(4).to_string())
PYEOF

echo "== per-sample analysis of captured batches  ($(date))"
$PY -u cc_experiments/trigger_analysis.py "$RUN" --first "$FIRST" --last "$LAST" --threads 16
echo "== done  ($(date))"
