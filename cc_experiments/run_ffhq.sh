#!/usr/bin/env bash
#SBATCH --job-name=ofm-ffhq
#SBATCH --account=def-hamarneh_gpu
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@300
#SBATCH --array=0-7
#SBATCH --output=/home/abrek/scratch/ofm_runs/ffhq-%A_%a.out

# FFHQ training on an Alliance cluster: one array task per (variant, seed).
# Submit from the repository root.
#
# Default variants (indices 0-7): plain, wolfe, retry, mlp, mlp-retry, restricted, restricted-wolfe, cap1000.
# OFM_METHOD replaces them with a space-separated list of methods or variants; a variant adds
# tricks with '+' (see run_grid.py): m<M> strong convexity, clipx<K> relative gradient clipping,
# clip<C> fixed clipping, tol<T> inverse tolerance.
#
#   OFM_METHOD="plain+m0.01+clipx10 newton" sbatch --array=0-1 cc_experiments/run_ffhq.sh
#   SEEDS="42 43 44" sbatch --array=0-23%2 cc_experiments/run_ffhq.sh
#   OFM_METHOD=nesterov sbatch --array=0 cc_experiments/run_ffhq.sh
#
# SLURM sends USR1 300 s (5 minutes) before the time limit, train.py saves a
# checkpoint and exits. Resubmit the same command to resume; finished runs exit at once.
# Progress: python cc_experiments/run_grid.py --status --variants <...> --seeds <...> --output <output>

source ~/.bashrc
set -eo pipefail
module load cuda
module load arrow
conda activate ofm

cd "$SLURM_SUBMIT_DIR"
methods=(plain wolfe retry mlp mlp-retry restricted restricted-wolfe cap1000)
if [[ -n ${OFM_METHOD:-} ]]; then
    read -r -a methods <<< "$OFM_METHOD"
fi
read -r -a seeds <<< "${SEEDS:-42}"
task=${SLURM_ARRAY_TASK_ID:-0}
variant=${methods[task % ${#methods[@]}]}
seed=${seeds[task / ${#methods[@]}]}
if [[ -z "$seed" ]]; then
    echo "No seed for array task $task. Set SEEDS or reduce the array range." >&2
    exit 2
fi
read -r -a variant_args <<< "$(python cc_experiments/run_grid.py --train-args "$variant")"

scratch=${OFM_SCRATCH:-$HOME/scratch/ofm_runs}
data="$scratch/ffhq_data"
output=${OFM_OUTPUT:-"$scratch/ffhq"}
run="$output/$(python cc_experiments/run_grid.py --run-name "$variant")/seed_$seed"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR="$scratch/.matplotlib"
echo "Task $task: $variant seed $seed -> $run"

python cc_experiments/ffhq.py --check "$data"
srun --ntasks=1 python -u cc_experiments/train.py \
    --iterations "${MAX_ITERATIONS:-30000}" --hessian-chunk "${HESSIAN_CHUNK:-8}" "$@" \
    "${variant_args[@]}" --seed "$seed" --ffhq-data "$data" --output "$output" \
    --spike-factor "${SPIKE_FACTOR:-4}"

if [[ -s "$run/profile.csv" ]]; then
    python cc_experiments/compare_results.py "$run" --output "$run/plots" \
        --spike-factor "${SPIKE_FACTOR:-4}"
    srun --ntasks=1 python cc_experiments/visualize_ffhq.py "$run/ckpt.pt"
fi
