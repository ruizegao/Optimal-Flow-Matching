#!/usr/bin/env bash
#SBATCH --job-name=ofm-ffhq-cg
#SBATCH --account=def-hamarneh_gpu
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@300
#SBATCH --array=0-3
#SBATCH --output=/home/abrek/scratch/ofm_runs/ffhq-cg-%A_%a.out

# FFHQ follow-up: is Newton-CG's speed from the cheap CG H^-1 v or from the inner solver, and
# does a looser Newton-CG train as well as the default? Four runs, seed 42, same hardware as
# the earlier FFHQ runs (see SPIKES_AND_NEWTON_CG.md, "Follow-up runs"):
#
#   0  wolfe+ihvcg             Strong Wolfe L-BFGS inner solve (tolerance 0.01), H^-1 v by CG
#   1  newton+tol0.01          Newton-CG stopped at the same nominal tolerance as Wolfe (0.01)
#   2  newton+tol0.01+cgf0.1   ... and each Newton step's CG solved to 10% instead of 50%
#   3  newton+tol0.001+cgf0.1  forcing 0.1 at a 10x tighter tolerance (about the same cost as task 2)
#
# Submit from the repository root:
#   sbatch cc_experiments/run_ffhq_cg.sh
# Resubmit the same command to resume after the time limit; finished runs exit at once.
# Other variants or seeds: OFM_METHOD="..." SEEDS="..." sbatch --array=... cc_experiments/run_ffhq_cg.sh
# Progress:
#   python cc_experiments/run_grid.py --status --seeds 42 --output ~/scratch/ofm_runs/ffhq \
#       --variants wolfe+ihvcg newton+tol0.01 newton+tol0.01+cgf0.1 newton+tol0.001+cgf0.1

export OFM_METHOD="${OFM_METHOD:-wolfe+ihvcg newton+tol0.01 newton+tol0.01+cgf0.1 newton+tol0.001+cgf0.1}"
exec bash "$SLURM_SUBMIT_DIR/cc_experiments/run_ffhq.sh" "$@"
