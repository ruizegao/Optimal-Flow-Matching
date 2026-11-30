# Training spikes, stabilizing tricks, and a Newton-CG inverse

This branch (`ema-eval`) adds to the `cc_experiments` solver comparison. It answers three questions:

1. **What causes the loss spikes** in toy OFM training (Eight Gaussians, `plain` L-BFGS)?
2. **Do two engineering tricks stop them?** The tricks are a strongly convex potential and gradient clipping.
3. **Is a per-sample Newton-CG inverse better than L-BFGS** on accuracy, wall-clock time and iteration count, without needing those tricks?

**Status and plan**

- **Toy dataset (Eight Gaussians):** items 1 and 2 are done. These results are the motivation for the work; no more long toy runs are planned.
- **FFHQ:** the Newton-CG and tricks runs are done (seed 42); see [FFHQ results](#4-ffhq-results-seed-42). Four follow-up runs separate where Newton-CG's speed comes from; see [Follow-up runs](#follow-up-runs).

**How to judge a method.** A spike is a batch whose loss reaches at least 4× the median of the previous 100 batches. If a method produces such spikes, that counts against it. Clipping and strong convexity can hide spikes, so report every method both with and without them.

## Terms

| Term | Meaning |
| --- | --- |
| training iteration | one Adam step on the potential Ψ |
| inverse solve | for each sample, find z₀ with (1−t)·z₀ + t·∇Ψ(z₀) = x_t |
| L-BFGS solver call | one `torch.optim.LBFGS.step`, up to 20 L-BFGS iterations; `plain` allows 10 calls, so at most 200 iterations. The paper's K_sub = 5 counts calls, not iterations. |
| L-BFGS / Newton iteration | one actual optimizer iteration. Compare these (`inner_iterations`), not solver calls. |
| cap hit | the inverse used its whole budget. For L-BFGS that is all calls. For Newton-CG it means a sample was still unconverged after 50 iterations. |

## 1. What causes the toy spikes

We replayed `plain` (seed 42) from a snapshot at iteration 16,000. The replay was bit-exact. We then compared every batch from 16,455 to 16,469 with a float64 reference inverse. The spike happens in two stages.

### Stage 1, iteration 16,462: a correct but outsized gradient

The inverse at 16,462 was correct: L-BFGS's largest z₀ error was 0.016. The problem is the weight gradient. OFM differentiates through the inverse implicitly, so each sample's gradient is proportional to (H⁻¹v)ᵀ ∂_θ∇Ψ_θ(z₀), where

- v = 2(x₀ − z₀)/t is the sample's velocity error (its loss is ‖v‖²);
- H = (1−t)I + t∇²Ψ(z₀).

When t is near 1 and Ψ is nearly flat at z₀, the smallest eigenvalue of H is about 1−t, so H⁻¹ amplifies the gradient by about 1/(1−t). The loss itself has no such factor, which is why this is invisible in the loss curve.

| At iteration 16,462 | Trigger sample (#151) | Median sample |
| --- | --- | --- |
| t | 0.9984 | 0.83 |
| z₀ | 42 from the origin, 37.5 from x_t | about 1 from the origin |
| ‖v‖ (its loss) | 82.8 (6,860) | 4.3 (18) |
| Eigenvalues of ∇²Ψ at z₀ | **9.9e-5**, 0.079 | 0.59, 1.49 |
| ‖H⁻¹v‖ / ‖v‖ | **598×** | 1.0× |
| Weight-gradient norm of this sample | **225,277** | 11.3 |

- With the same z₀, the amplification grows with t: 2× at t = 0.5, 10× at 0.9, 99× at 0.99 and 589× at 0.9984.
- This one sample accounts for the whole batch gradient: 220.0 of the batch norm of 220.4, with cosine 1.000 to the batch gradient. The usual batch norm is 0.2–1.6.
- Adam's momentum then carries that one direction for several steps. Iterations 16,463–16,467 degrade (loss 33 → 45) even though their gradients are correct.

### Stage 2, iterations 16,468–16,469: L-BFGS fails on the whole batch

L-BFGS solves all 1,024 inverses as one 2,048-dimensional problem: one shared memory, one step size and one stopping test. On the damaged model it used all 200 iterations, yet left z₀ errors of **697 and 896**, with 959 of 1,024 samples off by more than 1. The resulting gradient pointed the opposite way to the correct one (cosine **−0.987 and −0.997**) and was about **4,000×** too large. That produced the 10⁵ loss spike.

Over the full run, `plain` hit its iteration cap on 20–22% of batches. A second seed (43) spiked as well (see [section 2](#2-engineering-tricks)).

The replay and analysis scripts were one-off tools and are no longer in the tree. They are in git history at commit `d304baa` (`replay_trigger.sh`, `trigger_analysis.py`).

## 2. Engineering tricks

Both are `train.py` options. They are saved with the run settings and appear in the run directory name, for example `plain+m0.01` or `newton+clipx10`.

### Strongly convex potential: `--strong-convexity M`

- **What it does:** replaces Ψ with Ψ_net + M/2‖x‖². The ICNN part is convex and cannot cancel the quadratic, so ∇²Ψ ≥ M·I everywhere.
- **Why it helps:** the amplification is then at most 1/((1−t) + t·M). For M = 0.01 that is about 100×, against the 598× measured at the trigger.
- **On FFHQ:** `DenseICNN` already has this term with M = 1e-6, which is too small to matter. The flag overrides it, and the default of 0 keeps 1e-6.

Results: toy dataset, `plain` L-BFGS, 30,000 iterations, trained from scratch.

| M | Seed | Spike batches (≥ 4×) | Worst held-out W₂ | Final held-out W₂ | Cap hits | L-BFGS iterations per inverse |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 42 | 43 | 36.2 | 0.39 | 22% | 31 |
| 0 | 43 | 42 | 19.7 | 0.19 | 20% | 28 |
| 0.01 | 42 | 0 | 0.23 | 0.15 | 0.18% | 24 |
| 0.01 | 43 | 0 | 0.21 | 0.15 | 0.04% | 23 |
| 0.1 | 42 | 0 | 0.22 | 0.15 | 0.14% | 24 |
| 0.1 | 43 | 0 | 0.22 | 0.16 | 0.11% | 23 |

- Held-out W₂ is the sliced W₂ on a fixed held-out batch. A perfect map scores 0.13–0.27 on it, the 5–95% range of fresh target samples.
- With M > 0 the map stayed inside that range for the whole run, and the inverse became much easier.
- M = 0.1 did not hurt map quality, even though the true transport map has near-zero curvature between the eight modes.
- The trick is **untested in FFHQ training**. On FFHQ it should matter much less. On your groupmate's trained FFHQ models (`plain`, `wolfe`), the Hessian's smallest eigenvalue at data points is already 0.14–0.37. `DenseICNN`'s quadratic skip connections keep the potential curved, so the flat directions behind the toy trigger don't appear. M = 0.01 sits well below that and should leave the map unchanged.
- **FFHQ's inverse is hard for the opposite reason.** The largest eigenvalue reaches 332–2,343 near t = 1, so the problem is badly conditioned on the steep side, not the flat side. That matches L-BFGS's 54–77% cap hits there. Strong convexity doesn't help with that; Newton-CG does.

### Gradient clipping: `--clip-grad-norm C` or `--clip-grad-factor K`

- **What it does:** clips the weight gradient before each Adam step.
  - `C` is a fixed norm.
  - `K` sets the limit to K × the median of the last 100 gradient norms. It is inactive for the first 20 iterations. Use it on FFHQ, where gradient norms are about 3,500 early on, against about 0.4 on the toy dataset late in training.
- **What is logged:** `profile.csv` records `grad_norm` (before clipping), `grad_clip_limit` and `clipped` at every iteration.

Results: matched replays from the 16,000 snapshot to 17,500, each with one change.

| Replay variant | Max training loss | Held-out W₂ at 16,499 | Held-out W₂ at 17,499 |
| --- | --- | --- | --- |
| no change (spikes as before) | 111,725 | 36.2 | 4.54 |
| clip at C = 5 | 39.6 | 0.145 | 0.165 |
| float64 inverse from 16,400 (diagnostic only) | 50.8 | 0.553 | 0.165 |

- Clipping at 5 fired exactly once, at 16,462 (norm 220 → 5). The median gradient norm was 0.41, and the largest other norm was 1.64.
- On the toy dataset, `clipx10` gives a limit of about 4, close to the tested C = 5.
- The relative version (`clipx`) is **untested in full training**.

## 3. Newton-CG inverse: `--method newton`

The per-sample objective is f(z) = tΨ(z) − ⟨x_t, z⟩ + (1−t)/2‖z‖². Its Hessian is H, the matrix from section 1, so the objective is (1−t)-strongly convex.

`ofm_inverse_newtoncg` in [ofmsrc/inverse.py](../ofmsrc/inverse.py) treats every sample as a separate problem:

- **Step direction:** truncated Newton-CG. Each sample gets its own CG coefficients (`batched_cg`), using Hessian-vector products from double backprop.
- **Step size:** per-sample Armijo backtracking. Near the solution, where float32 rounding swamps changes in f, a step is accepted if it lowers the gradient norm instead.
- **Stopping:** each sample stops at max|∇f| ≤ `tolerance` (default **1e-4** for `newton`). Converged samples leave the active set, so one hard sample cannot stall the rest.
- **CG accuracy per Newton step:** `--cg-forcing F` (default 0.5). Each step's CG stops at relative residual min(F, √‖∇f‖). With 0.5 the final phase converges only linearly, so the slowest samples take up to about 32 Newton iterations; 0.1 cuts them to about 20.

### Reusing Hessian-vector products for the weight gradient

The implicit gradient needs H⁻¹v. H is exactly the Hessian of the inner objective at its solution, so `train.py --method newton` reuses the solver's final gradient graph and solves H⁻¹v by CG with Hessian-vector products. Brute force builds every Hessian with vmap instead.

- **In 2D:** CG is exact in 2 steps.
- **In 512-D:** CG needed 18–34 products to reach a relative tolerance of 1e-6. A looser 1e-3 would be approximate.

### Smoke-test results

All accuracy numbers are measured against a float64 reference: explicit-Hessian Newton in 2D, Newton-CG at tolerance 1e-10 in 512-D. Those numbers, the iteration counts and the gradient cosines do not depend on GPU load. Wall times do; see the [timing caveat](#timing-caveat).

**Toy dataset: 13 saved batches.** Six snapshots across training, replay captures 16,455–16,469, a capture from the `mlp` run's divergence and a final M = 0.01 checkpoint. Timed on an idle GPU.

| | L-BFGS (training settings) | Newton-CG, tolerance 1e-4 |
| --- | --- | --- |
| Iterations, normal batches | 21–50 | 10–23 (4.5–6.4 per sample on average) |
| Iterations, trigger 16,462 | 53 | 12 |
| Iterations, failure 16,468 / 16,469 | 200 / 200 (cap) | 18 / 15 |
| Wall time, normal batches | 0.04–0.15 s | 0.06–0.13 s |
| Wall time, hard batches | 0.15–1.14 s | 0.08–0.12 s |
| Largest z₀ error | about 0.01–0.1; **697 / 896** at the failure | 1e-4 to 4e-3 |
| Gradient cosine vs reference | 1.000; **−0.987 / −0.997** at the failure | 1.000 on every batch |
| H⁻¹v time | brute force 0.065–0.078 s | CG on the reused graph: 0.004 s, max relative difference ≤ 7e-6 |

**FFHQ (512-D latents): your groupmate's five trained models, one batch of 128 each.**

| Model | L-BFGS iterations | L-BFGS largest residual / z₀ error / gradient cosine | Newton-CG iterations | Newton-CG largest residual / z₀ error / gradient cosine | CG products for H⁻¹v |
| --- | --- | --- | --- | --- | --- |
| plain | 200 (cap) | 11.1 / 2.03 / 0.971 | 32 | 0.0018 / 5.5e-4 / 1.000 | 33 |
| wolfe | 61 | 0.30 / 0.198 / 1.000 | 33 | 0.0005 / 7.9e-4 / 1.000 | 34 |
| retry | 200 (cap) | 7.6 / 1.26 / 0.992 | 14 | 0.0006 / 6.2e-4 / 1.000 | 18 |
| mlp | 180 | 0.018 / 0.023 / 1.000 | 23 | 0.0007 / 6.5e-4 / 1.000 | 21 |
| nesterov | 52 | 0.038 / 0.017 / 0.972 | 28 | 0.0006 / 6.5e-4 / 1.000 | 24 |

- On FFHQ, L-BFGS at tolerance 1e-4 gives the same results as at 0.01, because it hits the cap.
- The FFHQ residuals are vector-norm (L2) values. Newton-CG stops on the largest single entry, which is why its residuals sit slightly above 1e-4.

**Timed on an idle GPU** (one RTX PRO 6000; median of 3 interleaved rounds):

| Batch | L-BFGS (training settings) | Newton-CG, tolerance 1e-4 | H⁻¹v, brute force | H⁻¹v, reused CG |
| --- | --- | --- | --- | --- |
| Toy, failure batch 16,468 | 1.31 s | 0.117 s | 0.068 s | 0.004 s |
| Toy, early training (iteration 150) | 0.022 s | 0.031 s | 0.068 s | 0.003 s |
| FFHQ, trained `plain` model | 1.86 s | 0.56 s | 0.25 s | 0.037 s |

**Training smoke tests.** `--method newton` trains end to end on both datasets: every inverse converged, with no cap hits. In the first 20 FFHQ iterations (two jobs sharing one GPU):

| First 20 FFHQ iterations | Iterations per inverse | Largest residual | Inverse time | H⁻¹v time |
| --- | --- | --- | --- | --- |
| `plain` L-BFGS | 93 | 0.065 | 0.87 s | 0.30 s |
| `newton` + M = 0.01 | 40 | 7e-4 | 1.45 s | 0.13 s |

### What we expect, and what is still open

- **More accurate, in fewer iterations.** Newton-CG is better on every model, and it alone gives the correct gradient where whole-batch L-BFGS fails. So it should remove stage 2 of the spike.
- **It does not remove stage 1.** The outsized gradient at 16,462 is correct, and Newton-CG reproduces it faithfully, so on the toy dataset `newton` alone may still spike. On FFHQ stage 1 should be rare, because the potential has no flat directions (see [section 2](#2-engineering-tricks)). There, the question is whether accurate inverses and exact gradients improve the final loss and speed, against the tricks-only run.
- **Tolerance.** At 0.01, Newton-CG stops each sample right at the tolerance, so its per-sample loss errors on the toy dataset were *larger* than L-BFGS's, which overshoots the tolerance on most samples. Hence the default of 1e-4. On FFHQ, the held-out evaluation later showed that Wolfe (median residual about 2e-3, worst about 4.5e-2) trains models as good as Newton-CG at 1e-4. So a looser setting should be safe there. On the final FFHQ checkpoints (idle RTX PRO 6000, batches of 128), the inner solve takes:

  | Tolerance, forcing | Inner solve | Worst residual (max\|∇f\|) |
  | --- | --- | --- |
  | 1e-4, 0.5 (default) | 0.41–0.53 s | 1e-4 |
  | 1e-3, 0.5 | 0.33–0.40 s | 1e-3 |
  | 1e-3, 0.1 | 0.27–0.29 s | 1e-3 |
  | 1e-2, 0.1 | 0.24–0.30 s | 1e-2 |

  The candidate is `newton+tol0.001+cgf0.1` (about 45% less inner-solve time). It is **untested in full training**.
- **Wall time depends on the training phase.** Newton-CG is much faster on hard batches and late in training. Early, on the near-identity model, L-BFGS is cheaper per inverse, although it stops at a looser residual. Reusing the graph for H⁻¹v saves time in every phase.

### Timing caveat

Every wall time here comes from a shared 4-GPU server. Another user's job running at the same time slowed L-BFGS by up to 10×: it synchronizes with the CPU at every iteration, so it suffers more than Newton-CG. Only the [idle-GPU table](#smoke-test-results) is a fair speed comparison. The cluster FFHQ runs use dedicated MIG slices, so their timings are clean.

## 4. FFHQ results (seed 42)

All runs: 30,000 iterations on one `a100_1g.5gb` MIG slice each. `ffhq_results/` holds every run's `model.pt` and `profile.csv`.

**Held-out evaluation** (`evaluate_heldout.py`, results in `ffhq_results/heldout_eval/`). Each run logs its loss with its own inverse, so training losses are not comparable across solvers. This re-measures every model with one accurate solver (Newton-CG, tolerance 1e-4): 512 held-out adults, each paired with the same 16 held-out children and times for every model. Differences are paired, ± one standard error.

| Model | Held-out loss | vs `plain` | Loss, t in [0.01, 0.85] | Sliced W₂ (10 resamples) |
| --- | --- | --- | --- | --- |
| `plain` | 1974.8 | – | 1955 | 0.100 |
| `plain+m0.01` / `plain+clipx10` | 1973 / 1975 | −1.5 ± 1.5 / +0.5 ± 1.4 | 1955 | 0.093 / 0.085 |
| `retry` / `mlp` / `mlp-retry` | 1974 / 1975 / 1976 | −1.2 / +0.3 / +1.6 (± 1.1–1.3) | 1955 | 0.085 / 0.105 / 0.102 |
| `wolfe` | 1965.4 | **−9.4 ± 1.7** | 1941 | 0.091 |
| `newton` (+m0.01, +clipx10 within 3) | 1964.8 | **−10.0 ± 2.0** | 1942 | 0.103 |
| `restricted` / `restricted-wolfe` | 1995 / 1990 | +20.0 ± 3.7 / +15.4 ± 4.3 | 1923 / 1914 | 0.144 / 0.107 |
| EMA 0.999: `newton` / `plain+m0.01` | 1949 / 1962 | −26.2 ± 2.8 / −12.6 ± 2.2 | 1914 / 1937 | 0.065 / 0.066 |

Finite-sample floor for W₂ (children vs other children): 0.059. `newton` − `wolfe` = −0.6 ± 1.4.

- **No spikes in any FFHQ run**, so clipping and strong convexity have nothing to fix there and change nothing.
- **Wolfe and Newton-CG tie** and beat every plain-L-BFGS variant by about 0.5%. Newton-CG's far more accurate inverse (worst residual 1e-4 vs about 4.5e-2 for Wolfe) does not improve the model further.
- **`retry` is effectively `plain`:** its Strong Wolfe retry fired in 26 of 30,000 iterations.
- **`restricted-*` have the lowest *training* loss only because they skip t > 0.85.** Over the full range of t they are the worst.
- **EMA weights help more than any solver choice.** Runs before this branch did not save EMA weights.

**Where the time goes** (`profile.csv`, seconds per iteration on the MIG slice):

| Run | Inner solve | H⁻¹v | Total | Training time |
| --- | --- | --- | --- | --- |
| `plain` | 0.88 | 1.95 (brute force, chunk 8) | 2.83 | 23.6 h |
| `wolfe` | 0.36 | 1.96 (brute force, chunk 8) | 2.33 | 19.4 h |
| `newton` | 0.44 | 0.045 (CG) | 0.50 | 4.1 h |

Newton-CG's speedup is almost entirely the CG H⁻¹v. Reusing Newton-CG's graph is not what matters: building a fresh graph at z₀ costs the same (`cg_timing.py accuracy`). On a full GPU the gap is much smaller, because building full Hessians is compute-bound and the MIG slice has 1/7 of an A100's compute. On an idle RTX PRO 6000 (`cg_timing.py iteration`), CG makes H⁻¹v 3–7× faster but a whole iteration only 6–34% faster:

| Checkpoint | Inner solve | H⁻¹v brute force, chunk 8 / 128 | H⁻¹v CG | Iteration with CG |
| --- | --- | --- | --- | --- |
| `plain` | 0.85 s | 0.16 / 0.08 s | 0.023 s | 0.87 s |
| `wolfe` | 0.36 s | 0.16 / 0.08 s | 0.026 s | 0.39 s |
| `newton` | 0.45 s | 0.17 / 0.08 s | 0.036 s | 0.49 s |

CG H⁻¹v needs 40 MiB of extra memory against 2.5 GiB for brute force at chunk 128, and it grows as O(d) rather than O(d²).

### Follow-up runs

`train.py --ihv-cg` (variant `+ihvcg`) gives any non-Newton method the same CG H⁻¹v, on a graph built at the returned z₀. `--cg-forcing` (variant `+cgf<F>`) sets how accurately each Newton step's CG is solved. `run_ffhq_cg.sh` submits four runs:

| Task | Variant | Question |
| --- | --- | --- |
| 0 | `wolfe+ihvcg` | Does Wolfe get Newton-CG's speed once H⁻¹v is cheap? It should train like `wolfe` (same gradients to 3e-5) at about 0.4 s per iteration. |
| 1 | `newton+tol0.01` | Newton-CG at the same nominal tolerance as Wolfe (0.01): faster, and still as good? |
| 2 | `newton+tol0.01+cgf0.1` | ... with each Newton step's CG solved to 10% instead of 50%, which cuts the slowest samples from about 32 to about 20 Newton iterations. |
| 3 | `newton+tol0.001+cgf0.1` | The same forcing at a 10× tighter tolerance. On trained checkpoints it costs about the same as task 2 (0.29 vs 0.30 s per inner solve) and keeps a safety margin. |

```bash
git pull
sbatch cc_experiments/run_ffhq_cg.sh          # array tasks 0-3, seed 42
python cc_experiments/run_grid.py --status --seeds 42 --output ~/scratch/ofm_runs/ffhq \
    --variants wolfe+ihvcg newton+tol0.01 newton+tol0.01+cgf0.1 newton+tol0.001+cgf0.1
```

Resubmit the same `sbatch` command to resume after the 24-hour limit; finished runs exit at once. Each run should take about 3–4 hours. When they finish, copy each run's `model.pt` and `profile.csv` into `ffhq_results/<variant>/seed_42/` as before. Then add them to the held-out evaluation (any idle GPU, a few minutes per model):

```bash
python cc_experiments/evaluate_heldout.py cc_experiments/ffhq_results/{plain,wolfe,newton,wolfe+ihvcg,newton+tol0.01,newton+tol0.01+cgf0.1,newton+tol0.001+cgf0.1}/seed_42/model.pt \
    --ffhq-data DIR --out cc_experiments/ffhq_results/heldout_eval_cg
```

## Running the FFHQ experiment

`cc_experiments/run_ffhq.sh` is the SLURM script from the earlier FFHQ runs: same account, A100 1g.5gb MIG slice, 8 GB, 24 h, conda environment `ofm`, and data and outputs under `~/scratch/ofm_runs`. It now also accepts variants through `OFM_METHOD`. No new Python packages are needed.

**Submit both runs** from the repository root on the cluster:

```bash
git fetch origin && git checkout ema-eval && git pull
OFM_METHOD="plain+m0.01+clipx10 newton" sbatch --array=0-1 cc_experiments/run_ffhq.sh
```

- Array task 0 is `plain+m0.01+clipx10` and task 1 is `newton`, both seed 42.
- Results go to `~/scratch/ofm_runs/ffhq/plain+m0.01+clipx10/seed_42/` and `~/scratch/ofm_runs/ffhq/newton/seed_42/`, next to the existing runs. Each run also gets `plots/` and `translations.png`.
- `newton` uses tolerance 1e-4 by default. `clipx10` clips the gradient to 10× the median of the last 100 gradient norms.

**If a run reaches the 24-hour limit:** SLURM sends `USR1` 5 minutes before the limit, and `train.py` saves a checkpoint and exits. The earlier `cap1000` run stopped this way at 23.9 h and was never resubmitted. Resubmit the same command to continue; a finished run exits within seconds. To check progress (on a login node, with the `ofm` environment active):

```bash
python cc_experiments/run_grid.py --status --variants plain+m0.01+clipx10 newton --seeds 42 \
    --output ~/scratch/ofm_runs/ffhq
```

**Compare with the existing FFHQ runs:**

```bash
python cc_experiments/compare_results.py ~/scratch/ofm_runs/ffhq/plain+m0.01+clipx10 \
    ~/scratch/ofm_runs/ffhq/newton cc_experiments/ffhq_results \
    --output ~/scratch/ofm_runs/ffhq/comparison_newton
```

`run_summary.csv` has one row per run, and `method_summary.csv` gives the median for each variant. The columns that matter most:

| Question | Columns |
| --- | --- |
| Spikes | `spikes`, `first_spike_iteration`, `peak_true_loss`, `max_heldout_sliced_w2` |
| Final quality | `tail_median_true_loss`, `heldout_sliced_w2` |
| Accuracy | `p95_inverse_max_residual`, `cap_hit_fraction`, `mean_unconverged_samples` |
| Iterations | `mean_inverse_iterations` (actual L-BFGS or Newton iterations), `mean_sample_newton_iterations` |
| Wall time | `training_seconds`, `mean_iteration_ms`, `mean_inverse_ms`, and `t_ihv` in the profiles |
| Tricks | `p99_grad_norm`, `max_grad_norm`, `clipped_fraction` |

**Things to know when reading the results**

- **Wall time:** the new runs use the same GPU type as the existing ones, so the times are comparable. MIG slices also have their own compute, so other users' jobs don't distort them. The existing runs predate this branch, but their L-BFGS path is unchanged; the only addition is a gradient-norm measurement each iteration, which costs well under a millisecond.
- **New columns:** the existing profiles don't have the gradient-norm, clipping or Newton-CG columns, so those fields are blank for them.
- **Duration:** `plain` FFHQ took 23.6 h of training time on this slice. Late in training, Newton-CG solved the inverse 3× faster than L-BFGS and H⁻¹v 7× faster in the benchmark, but it is slower early on, so `newton` may still need one resubmission.
- **One seed:** this is a single-seed comparison, like the existing runs. For variance, add seeds 43 and 44 for both new variants and for `plain`:

  ```bash
  OFM_METHOD="plain+m0.01+clipx10 newton" SEEDS="43 44" sbatch --array=0-3 cc_experiments/run_ffhq.sh
  OFM_METHOD=plain SEEDS="43 44" sbatch --array=0-1 cc_experiments/run_ffhq.sh
  ```
- **Another user:** the script's `#SBATCH --output` line uses your groupmate's scratch path. Anyone else submitting should change it, or set `OFM_SCRATCH` to their own scratch directory.

### Solver benchmark on saved states

`newton_benchmark.py` compares the solvers on saved training states: accuracy against a float64 reference, iterations, and wall time. It times the solvers in interleaved rounds (10 by default, median reported). Each row records the GPU's other processes and utilization just before the case, so throw away timing rows where those are nonzero. FFHQ cases need the data directory:

```bash
python cc_experiments/newton_benchmark.py cc_experiments/ffhq_results/*/seed_42/model.pt \
    --ffhq-data ~/scratch/ofm_runs/ffhq_data
python cc_experiments/newton_benchmark.py cc_experiments/results/plain/seed_42/spikes/iter_016468.pt
```

Runs started with `--snapshot-every N` keep checkpoints from several training phases; benchmark those to see how the trade-off shifts during training.

### Toy demo (optional, any GPU machine)

`run_grid.py` reproduces the toy results on a machine with local GPUs. It runs every variant × seed combination, one job per GPU by default so wall times stay comparable. Rerunning the same command resumes.

```bash
python cc_experiments/run_grid.py --gpus 0 --dry-run          # list the commands
python cc_experiments/run_grid.py --gpus 0 1 --seeds 42 43   # 6 variants x 2 seeds
python cc_experiments/compare_results.py cc_experiments/runs/grid_toy --output cc_experiments/runs/grid_toy/comparison
python cc_experiments/plot_maps.py cc_experiments/runs/grid_toy/plain/seed_42   # 2D maps, raw vs EMA
```

A toy run takes about 40 (`newton`) to 80 (`plain`) minutes on an idle GPU.

## Files

| File | Purpose |
| --- | --- |
| `train.py` | Training. Adds `--method newton` (with `--cg-forcing`), `--ihv-cg`, `--strong-convexity`, `--clip-grad-norm` / `--clip-grad-factor` and `--snapshot-every`. Logs the gradient norm and Newton-CG counters at every iteration, and evaluates raw and EMA weights on the held-out batch. |
| `ofmsrc/inverse.py` | `NewtonCGInvParams`, `ofm_inverse_newtoncg` and `batched_cg` |
| `run_ffhq.sh` | SLURM array script for FFHQ runs (Alliance), including the variants |
| `run_ffhq_cg.sh` | SLURM script for the four follow-up runs (wraps `run_ffhq.sh`) |
| `evaluate_heldout.py` | Re-measures final FFHQ models on held-out data with one common Newton-CG inverse: paired loss differences and sliced W₂, raw and EMA weights |
| `plot_heldout_faces.py` | Decoded faces for the held-out adults where one model beats another most and least |
| `cg_timing.py` | Inner-solve accuracy, whole-iteration H⁻¹v cost (brute force vs CG) and Newton-CG tolerance/forcing sweep on trained checkpoints |
| `run_grid.py` | Runs a variant × seed grid on local GPUs. `--status` reports progress; `--train-args` and `--run-name` serve `run_ffhq.sh`. |
| `compare_results.py` | Tables and figures across runs. Now covers variants, iteration counts and gradient norms. |
| `newton_benchmark.py` | Accuracy, iteration and timing comparison on saved states |
| `diagnose.py` | Float64 reference inverse (`refine`), spike diagnosis, raw and EMA checkpoint evaluation |
| `plot_maps.py` | 2D held-out maps for raw and EMA weights, plus W₂ curves |
