# Existing results and checkpoint inventory

## Frozen-model candidates

| Artifact at `0b9e199` | Evidence and intended use |
|---|---|
| `ofm_notebooks/gau_v2cpf_cap10/` | `model.pth`, EMA files `model_0.99.pth` and `model_0.999.pth`, and one 52,105,898-byte `ckpt.pt`. Notebook cells 7, 14 and 15 specify the toy architecture and the save/resume logic. Use the live weights first and retain EMA as a distinct model variant. |
| `ofm_notebooks/gau_v2cpf/` | Same named weight files and one 23,206,762-byte checkpoint. Use as a second saved model once its exact config and run provenance are confirmed. |
| Additional notebook runs | Cap 1000, cap 10 plain, cap 10 Wolfe, and spike directories contain profiles, convergence arrays and plots. Spike iteration 18,725 also contains sample/component/summary CSVs and time sweeps. No weights or replay capture are tracked for these runs. |
| Compute Canada CLI at `d46fd4d` | Nine profiles and nine `model.pt` exports per dataset under `cc_experiments/results/` (Gaussian) and `cc_experiments/ffhq_results/`. The Gaussian plain, MLP, and Retry captures are tracked at the tip. The FFHQ Nesterov capture is available at `80ce09f`. |
| Other benchmarks | Mix3-to-Mix10 has a placeholder and requires external weights. ALAE has configs and checkpoint pointers. The necessary model and latent data are external. |

Milestone 2.1 verified both live state dictionaries with weights-only CPU loading and strict architecture checks. Both full checkpoints record iteration 30,000 in their static metadata. The full resume and standalone EMA files remain unloaded. The current notebook saves repeatedly to the same paths, and distinct early and middle training states have not been identified. A seeded identity-pretrained snapshot can serve as a separately labeled initialization control after approval. Use trusted checkpoints and record their hashes, constructor settings, parameter variant and original training step. See [environment verification](environment-verification.md) for the tested schema and numerical results.

## Compute Canada model exports

Static inspection found CPU float32 ICNN state dictionaries, config and completed iteration in all 18 exports. Both MLP methods include their matching trained amortizers on both datasets. The exports omit EMA, optimizer state and RNG state. They support a paired frozen comparison after strict weights-only load verification. They cannot resume training by themselves. Gaussian models are 2D CPF ICNNs. FFHQ models operate in 512-dimensional adult-to-child ALAE latents. Both use width 1,024. The Gaussian Nesterov and cap-1,000 exports contain 14,423 and 23,767 completed steps. On FFHQ the corresponding exports contain 12,000 and 5,422 steps. The FFHQ Nesterov profile has 12,320 completed rows. All other exports contain 30,000 steps.

## Compute Canada outcomes

Each cell reports completed rows, mean iteration milliseconds, and last held-out sliced W?. These single-seed (42) endpoints use different horizons when a run ended early. Sliced W? measures marginal similarity. Restricted time changes the training sampling measure.

| Method | Gaussian rows / ms / W? | FFHQ rows / ms / W? |
|---|---:|---:|
| Plain | 30,000 / 260.3 / 0.40007 | 30,000 / 2,833.9 / 0.10323 |
| Wolfe | 30,000 / 389.1 / 0.15184 | 30,000 / 2,324.9 / 0.09255 |
| Retry | 30,000 / 222.6 / 0.16364 | 30,000 / 2,802.7 / 0.08676 |
| MLP | 30,000 / 217.2 / 0.19293 | 30,000 / 2,775.8 / 0.10393 |
| MLP + Retry | 30,000 / 198.5 / 0.15191 | 30,000 / 2,740.9 / 0.09931 |
| Restricted | 30,000 / 194.2 / 0.20884 | 30,000 / 2,863.0 / 0.13214 |
| Restricted + Wolfe | 30,000 / 287.0 / 0.20961 | 30,000 / 2,280.9 / 0.11670 |
| Cap 1,000 | 23,767 / 601.5 / 0.20063 | 5,422 / 15,877.1 / 0.09894 |
| Nesterov | 14,423 / 981.5 / 0.17848 | 12,320 / 2,923.6 / 0.13992 at step 12,000 |

Gaussian MLP + Retry was the fastest completed full-range run, with zero detected spikes and final quality close to Wolfe. FFHQ Wolfe was the fastest completed full-range run and Retry had the best final sliced W?. The rankings change at shared earlier checkpoints. Gaussian Nesterov averaged 99.50% accepted rows and hit its update cap on 94.49% of batches. FFHQ Nesterov averaged 47.74% accepted rows, hit the cap on all completed batches, and then returned a nonfinite inverse on the next batch. The other early stops are unexplained without scheduler logs. FFHQ also spends about 1.95 s per batch on the dense implicit Hessian calculation for plain, Wolfe, and MLP + Retry. Sources are the [Gaussian method summary](../../amortized_tests/comparison/method_summary.csv), [FFHQ method summary](../../cc_experiments/ffhq_results/comparison/method_summary.csv), and corresponding raw profiles.

## Pre-update spike captures

The Gaussian archives save exact paired samples, interpolation times and inputs, returned inverses, final residual diagnostics, live/EMA weights, Adam and RNG state. Plain iteration 16,468 and MLP iteration 16,469 show large residuals and excursions. MLP includes the saved initial guess and amortizer state. Retry iteration 28,821 has maximum residual about 0.00942 despite a large loss and displacement. These are useful separate stress cases. The files contain final diagnostics and do not contain per-iteration traces. The FFHQ Nesterov nonfinite batch at iteration 12,320 remains reachable at `80ce09f:cc_experiments/ffhq_results/nesterov/seed_42/spikes/iter_012320.pt`. Its serialized POSIX path is a portability concern. Request a tensor-and-primitive export if protected loading rejects it. No published model or capture was deserialized during the integration.

## Historical notebook evidence

Both first-fork notebook profiles contain 30,000 iterations. The earlier and cap-10 archives have peak logged losses 49.48 and 20,410.38, respectively. The later notebook plain and Wolfe archives contain 30,000 rows each, while the cap-1000 and spike archives contain 1,441 and 18,726 rows. The saved spike refinement reduced logged loss from 33,702.26 to 45.11, with most observed excess at $t\ge0.9$. Its saved loss interval is uninformative. The newly committed MLP, MLP-retry, restricted-time and retry notebooks have empty execution records. Evidence for those methods comes from CLI profiles.

The inherited toy MB64 and anti-MB64 notebooks have historical embedded output. Published W₂ and ALAE results are described in §4 of the paper. Tracked benchmark and ALAE run outputs are insufficient for reproducing those paper claims locally. [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/file/bc8f76d9caadd48f77025b1c889d2e2d-Paper-Conference.pdf)
