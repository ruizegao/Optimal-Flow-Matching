#!/usr/bin/env bash
# Experimental: `plain` trained from scratch with Psi <- Psi_net + m/2 |x|^2 (Hess Psi >= m I),
# which bounds the implicit-gradient amplification |H^-1| by 1/((1-t) + t m).
# Runs m in M_VALUES x SEEDS, plus an m = 0 control for seeds without an existing plain run.
# Results: runs/convex/m<m>/plain/seed_<seed>/; then compare with convexity_compare.py.
# Usage (repository root): bash cc_experiments/convexity_runs.sh
set -euo pipefail
PY=${PY:-/local-scratch/localhome/rga125/miniforge3/envs/ofm/bin/python}
OUT=cc_experiments/runs/convex
ITERS=${ITERS:-30000}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COMMON="--method plain --device cuda --iterations $ITERS --batch-size 1024 --width 1024
        --hessian-chunk 128 --pretrain-steps 200 --tolerance 0.01 --retry-displacement 25
        --t-min 0.01 --t-max 0.85 --eval-every 500"

run() {  # gpu, m, seed
    local name=m$2_seed$3
    CUDA_VISIBLE_DEVICES=$1 $PY -u cc_experiments/train.py $COMMON --seed "$3" --strong-convexity "$2" \
        --output "$OUT/m$2" > "$OUT/$name.log" 2>&1 && echo "$name finished ($(date))" || echo "$name FAILED ($(date))"
}
mkdir -p "$OUT"
echo "== started ($(date))"
run 2 0.01 42 &
run 2 0.1 42 &
run 2 0 43 &
run 2 0.01 43 &
run 2 0.1 43 &
wait
echo "== done ($(date))"
$PY cc_experiments/convexity_compare.py
