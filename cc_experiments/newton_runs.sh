#!/usr/bin/env bash
# Experimental: train from scratch with the per-sample Newton-CG inverse (method `newton`,
# tolerance 1e-4, implicit gradient by CG on the solver's final graph), with and without
# strong convexity. Results: runs/newton/m<m>/newton/seed_<seed>/; compare with convexity_compare.py.
# Usage (repository root): [GPU=N] bash cc_experiments/newton_runs.sh   (default: least-utilized GPU)
set -euo pipefail
PY=${PY:-/local-scratch/localhome/rga125/miniforge3/envs/ofm/bin/python}
OUT=cc_experiments/runs/newton
ITERS=${ITERS:-30000}
GPU=${GPU:-$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COMMON="--method newton --tolerance 1e-4 --device cuda --iterations $ITERS --batch-size 1024 --width 1024
        --hessian-chunk 128 --pretrain-steps 200 --retry-displacement 25
        --t-min 0.01 --t-max 0.85 --eval-every 500"

run() {  # m, seed
    local name=m$1_seed$2
    CUDA_VISIBLE_DEVICES=$GPU $PY -u cc_experiments/train.py $COMMON --seed "$2" --strong-convexity "$1" \
        --output "$OUT/m$1" > "$OUT/$name.log" 2>&1 && echo "$name finished ($(date))" || echo "$name FAILED ($(date))"
}
mkdir -p "$OUT"
echo "== started on GPU $GPU ($(date))"
run 0 42 &
run 0 43 &
run 0.01 42 &
run 0.01 43 &
wait
echo "== done ($(date))"
$PY cc_experiments/convexity_compare.py
