# Eight Gaussians experiments on Compute Canada

These experiments train the same two-dimensional Optimal Flow Matching model on a Gaussian source and an eight-component Gaussian mixture. Each method used seed 42, one CUDA device, and a target of 30,000 training iterations. The jobs requested one NVIDIA A100 5 GB MIG slice and used two CPU threads. Seven methods reached 30,000 iterations. The `cap1000` profile contains 23,767 iterations.

## Setup and training

From the repository root, activate a Python environment with CUDA-enabled PyTorch and install the dependencies.

```bash
python -m pip install -r cc_experiments/requirements.txt
```

The arguments below match the recorded runs. Each invocation trains one method on a single device. The Bash loop runs the methods sequentially.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

for method in plain wolfe retry mlp mlp-retry restricted restricted-wolfe cap1000; do
    python -u cc_experiments/train.py \
        --method "$method" --seed 42 --device cuda --iterations 30000 \
        --batch-size 1024 --width 1024 --hessian-chunk 128 \
        --pretrain-steps 200 --tolerance 0.01 --retry-displacement 25 \
        --t-min 0.01 --t-max 0.85 --output cc_experiments/runs
done
```

| Method | Inverse solve |
| --- | --- |
| `plain` | L-BFGS with up to 10 outer steps and no line search |
| `wolfe` | L-BFGS with Strong Wolfe line search on every batch |
| `retry` | Plain L-BFGS, with a Strong Wolfe retry from the interpolated points if any inverse moves farther than 25 units |
| `mlp` | Plain L-BFGS warm-started by an MLP trained on sufficiently converged inverses |
| `mlp-retry` | MLP warm start with the same Strong Wolfe retry rule |
| `restricted` | Plain L-BFGS with interpolation times sampled between 0.01 and 0.85 |
| `restricted-wolfe` | Strong Wolfe L-BFGS with the same restricted times |
| `cap1000` | Plain L-BFGS with up to 1,000 outer steps |

Each run writes `profile.csv` and `ckpt.pt` to `cc_experiments/runs/<method>/seed_<seed>/`. Training checkpoints and evaluates the held-out sliced Wasserstein-2 metric every 500 iterations by default. Reuse the same settings and output directory to resume, or choose a fresh output directory for a new run. Training saves batches whose loss reaches four times the median of up to 100 preceding batches, once at least 20 preceding losses are available. Spike captures are saved under the run's `spikes/` directory.

## Compare the recorded runs

The archived `results/` directory contains the eight training profiles. The [comparison outputs](../amortized_tests/comparison/) contain the tables and figures generated from the available iterations of each run. Generate the comparison from the archived profiles, or use `--iterations 23767` for tables at the same iteration budget across all eight methods.

```bash
python cc_experiments/compare_results.py cc_experiments/results \
    --output cc_experiments/runs/comparison
```

Give `compare_results.py` the `cc_experiments/runs` directory to compare fresh runs. For a locally captured spike, `diagnose.py spike` takes the capture file and computes a float64 reference inverse on CPU. `diagnose.py evaluate` takes one or more local checkpoint files and evaluates them on a fixed held-out batch.

## Raw vs EMA maps

> **Experimental.** The scripts below (`plot_maps.py`, `eval_notebook_maps.py`, `trigger_analysis.py`, `replay_trigger.sh`, and the evaluation and capture additions to `train.py` and `diagnose.py`) were written for one-off investigations of the training spikes. They overlap in places (for example, held-out map evaluation exists in `train.py`, `diagnose.py evaluate` and `eval_notebook_maps.py`, and `replay_trigger.sh` hard-codes one run and iteration window) and have not been consolidated.

Training keeps two exponential moving averages of the weights (β = 0.999 and β = 0.99) alongside the raw weights. At every evaluation, `train.py` now scores all three on the fixed held-out batch (seed 8191) and logs, per weight set:

| Column (raw / `_ema0.999` / `_ema0.99` suffix) | Meaning |
| --- | --- |
| `heldout_sliced_w2` | Sliced W₂ between the pushed held-out source points and the held-out target |
| `heldout_disp_p99`, `heldout_disp_max` | 99th percentile and maximum of ‖∇Ψ(x₀) − x₀‖, to show outlying points |

It also saves the held-out points and each pushed copy to `maps/iter_XXXXXX.npz` in the run directory. For reference, a perfect map scores between 0.13 and 0.27 on this 1024-point batch (5th–95th percentile of 100 fresh target samples), so differences inside that range are sampling noise.

Plot the maps and the raw-vs-EMA curves:

```bash
python cc_experiments/plot_maps.py cc_experiments/runs/plain/seed_42            # picks iterations around the first spike
python cc_experiments/plot_maps.py cc_experiments/runs/plain/seed_42 --iterations 14999 16999 29999
```

`diagnose.py evaluate CKPT... --maps DIR` scores the raw and EMA weights stored in a checkpoint the same way. `eval_notebook_maps.py` does it for the final checkpoints of the `ofm_notebooks/toy8gau_v2cpf.ipynb` runs, which save only end-of-training weights.

## Spike trigger replay

`replay_trigger.sh` resumes `plain` from its iteration-16000 snapshot, captures every batch in 16455–16469 (`train.py --capture-range`), checks the replay matches the original run, and runs `trigger_analysis.py`. For each captured batch the analysis records the L-BFGS iterations of each solver call, per-sample t, residual, loss-error bound and z₀ displacement, a certified float64 per-sample Newton inverse (`diagnose.refine`, from x_t and from the training z₀), and the loss and parameter gradient with the training z₀ versus the float64 one. Output goes to `<run>/trigger_analysis/`.
