# Practical OFM validation results

## Preservation and locked arms

The consolidated Gaussian research is archived in local commit aa95f86a34249f34a0f231a861b28c0b97757e27. The preserved core and scaling journals, configuration selections and figures total approximately 24.9 MB. The practical arms were frozen before data generation. They are inherited MLP + Retry (tolerance 0.01, wrapper cap 10, displacement 25), matching MLP with fixed optimizer tolerance 1e−4 (cap 10, no Retry), and the development fallback for the stringent 0.001 batch-gradient target, time-scaled selective 0.01. AS-LBFGS uses the production first pass, current candidate with the inherited displacement safeguard, two refinement rounds and wrapper calls, a soft 70-closure threshold, and 24 refinement gradient-row evaluations per original row as a soft dispatch threshold. See the [locked configuration](../../adaptive_experiments/practical_training.json) and [Gaussian selection record](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/selection.json).

## Controlled Gaussian continuation

The [continuation run](../../adaptive_experiments/runs/practical-training-017ceac605b24d17a106e41112642ad6) used protected step-30000 live ICNN and matching amortizer weights. Every arm used fresh Adam states, the same EMA schedule, matching full-range data per seed, the identical amortizer target mask rule, and the inherited detached IHV loss proxy. The Windows entry point reproduces the teammate sampler and metric without importing POSIX job control. The same 1,024 held-out points were used for every logged transport evaluation. Model convexity uses softplus-positive ICNN weights and the inherited convexify call. The numerical pilot checked finite gradients, nonzero outer and amortizer updates, sampled Hessian convexity, unchanged model state on evaluation, and identical represented input fingerprints across all eight pilot batches.

All six runs completed 500 steps at batch size 128. The pilot took 21.23 seconds and supported the 500-step horizon with a 60% projection margin. Cumulative wall time for this run was 1,889.25 seconds and peak PyTorch-reserved GPU memory was 214 MiB. Training timers include data preparation, warm-start prediction, solver, gradients, IHV, Adam, convexity, EMA and amortizer updates. The inverse timer starts after the shared differentiable MLP prediction and includes native terminal residual calculation. Evaluation, snapshot diagnostics and log writes are outside training timers. No reference gradients were computed along these training paths. Gradient norm, sampled parameter update magnitude, common residual-gate misses, and the independent policy flags are retained.

| Seed | Arm | W2 at step 500 | Elapsed training s | W2 at common time | Observed step |
|---|---|---:|---:|---:|---:|
| 9601 | MLP + Retry | .14556 | 228.20 | .14556 | 500 |
| 9601 | Tight fixed | .14728 | 398.20 | .13106 | 250 |
| 9601 | AS-LBFGS | .14376 | 340.61 | .17067 | 325 |
| 9602 | MLP + Retry | .25129 | 190.32 | .25129 | 500 |
| 9602 | Tight fixed | .25042 | 368.28 | .17795 | 250 |
| 9602 | AS-LBFGS | .25065 | 342.39 | .13208 | 275 |

Initial sliced W2 was 0.15191 in all arms. The per-seed common time is the fastest arm's total training time. Reported matched-time quality is the latest scheduled observation at or before that time (no interpolation), so it can precede the limit. On seed 9601 tight fixed has the best matched-time quality; on seed 9602 AS-LBFGS does. At matched 500 steps the method differences are small relative to the difference between seeds. Neither pattern establishes a convergence advantage.

The inherited arm was least costly on both seeds. Median iteration time was .370–.396 s inherited, .608–.675 s AS-LBFGS and .721–.731 s tight fixed. Median gradient-row work per training batch was 2,432–2,560, 3,702.5–3,847.5, and 4,864–5,120, respectively. Inverse solving consumed 77.6–79.2% of inherited iteration time, 87.7–88.4% for AS-LBFGS and 89.1–89.4% for tight fixed. AS-LBFGS assessment and subset management took 32.68 and 35.69 seconds across the individual 500-step runs. All arms had zero nonfinite or stopped steps and zero spikes by the four-times rolling-median criterion. The inherited displacement retry did not trigger on these continuation paths. The first seed saw a residual tail above one for both inherited and tight variants, while AS-LBFGS had a maximum of about .012. Across both seeds AS-LBFGS left 31,145 of 128,000 rows unresolved under its own strict velocity policy, yet only 23 failed the common .01 native amortizer residual gate. The corresponding common-gate counts were 236 inherited and 64 tight. Tighter algebraic accuracy did not establish improved stability or transport.

## FFHQ checkpoint and numerical reference

The protected FFHQ export at cc_experiments/ffhq_results/mlp-retry/seed_42/model.pt has SHA256 088b42259c48bfb8a15b6339cb494be36b0dfa01e576ca70c885b28dbcaaceb8 and 12,881,032 bytes. Its saved config points to a 512-dimensional latent problem, with that dimension confirmed by the weights. DenseICNN has widths 1024 and 1024, rank-one quadratic input skips, CELU, a scalar potential and an explicit quadratic lower bound with m = 1e−6 from the inherited constructor. The convex-combination weights and final layer obey nonnegativity in the saved state. The amortizer has dimensions 513–64–64–512 and uses same-checkpoint weights. Both state dicts load strictly after weights-only CPU loading. Potential and coordinate gradient checks were finite, and the state checksum was unchanged. See [checkpoint construction](../../cc_experiments/train.py#L111) and [DenseICNN](../../ofmsrc/icnn/icnn_w2gf.py).

For the reference, the global objective lower bound is (1−t)+tm. The unchanged default m=0 preserves Gaussian behavior. The reference thresholds were unchanged. In the [constructed-coordinate feasibility checks](../../adaptive_experiments/runs/ffhq-feasibility-b185beec79464015b3b31ae9029b3326), CPU float64 reference solves at t=.5 and .99 accepted in 9.60 and 7.96 seconds. Constructed coordinate errors were 8.01e−14 and 1.48e−14. The 512-dimensional Hessian, IHV and 3,148,800-element parameter gradients were finite. Those probes are feasibility checks. The genuine held-out inputs use the teammate's adult-to-child latent split and are reported separately.

## Genuine higher-dimensional frozen comparison

The official asset URLs listed in the teammate's data module returned the latent and age arrays. Only those two files were fetched, into an ignored cache. The arrays matched the documented byte lengths, loaded with NumPy pickle disabled, and had shapes 70,000 × 512 and 70,000 age labels. SHA256 is recorded in the [FFHQ run configuration](../../adaptive_experiments/runs/practical-ffhq-157e75de5db84bca8726a2bfec7ad9a6/config.json). The two independent paired batches each drew two adults and two children with replacement from the last 10,000 rows, with independent full-range times and one common reference per inverse problem.

All four genuine CPU float64 references passed the unchanged residual, coordinate-bound and velocity-bound checks. Actual represented times were .0440, .2795, .5183 and .9777. The largest conservative reference inverse error bound was 8.54e−11. All four reference gradients and all twelve solver-row comparisons were finite. The AS-LBFGS deployed criterion deliberately kept its locked Gaussian 1−t form as a conservative bound. Reference certification and the reported diagnostic solution bounds used (1−t)+tm.

| Batch seed | Arm | Relative aggregate gradient error | Maximum inverse L² error | Gradient-row work | Inverse seconds |
|---|---|---:|---:|---:|---:|
| 9701 | MLP + Retry | .1753% | .01272 | 10 | 1.261 |
| 9701 | Tight fixed | .00306% | .000243 | 16 | .082 |
| 9701 | AS-LBFGS | .0111% | .000656 | 32 | .446 |
| 9702 | MLP + Retry | 24.92% | .04930 | 402 | 10.672 |
| 9702 | Tight fixed | 24.92% | .04930 | 402 | 10.446 |
| 9702 | AS-LBFGS | .00395% | .00469 | 426 | 11.336 |

The first batch favors tight fixed on the measured gradient accuracy and work comparison. The inherited first timing includes a cold launch. The second batch reached 200 L-BFGS closures with both inherited and tighter first-pass settings and returned the same coordinates. Selective refinement used 24 additional gradient-row evaluations and substantially reduced gradient error. One row remained policy-unresolved. Maximum batch residual fell from .603 to .00449. The batch demonstrates a case where post-solve refinement helps after a capped first pass. Two batches provide no statistical transfer or FFHQ training claim. The paired run took 121.22 seconds and peaked at 42 MiB PyTorch-reserved GPU memory. CPU reference and candidate diagnostics were charged outside deployed inverse time. The [FFHQ raw run](../../adaptive_experiments/runs/practical-ffhq-157e75de5db84bca8726a2bfec7ad9a6) includes source and target indices, exact represented inputs, references, residuals, stabilized-vector errors, gradient scores, work counters, statuses and figures.

## Shared-initialization early training

The [early-training run](../../adaptive_experiments/runs/practical-shared-init-0d8f0ea1a13c41dba5c11237d1e6f3c1) used one common 200-step identity-pretrained ICNN and a zero-output initial amortizer, instead of the published weights. All three arms completed 100 steps on both new paired seeds. The initialization checksum and timing are in initialized.json. The inherited and tight arms used 17.72–18.43 s and 23.81–24.96 s per 100 steps, while AS-LBFGS used 54.75–56.91 s. Matched-step W2 values spanned .6831–.6845 on seed 9611 and .7047–.7056 on seed 9612. At the inherited arm's common time, it had the lowest observed W2 on both seeds. All results were finite with zero detected spikes. This smaller study shows no early-training benefit for the tested refinement settings.

## Verification and runtime

The primary continuation, FFHQ numerical feasibility, paired latent run and early-training run took 2,246.6 seconds combined (37 min 27 s), excluding report generation and dataset transfer. Peak PyTorch-reserved GPU memory was 214 MiB. The project local Python environment used PyTorch 2.12.1 with CUDA 12.6. Tests passed 44/44 before practical changes and 47/47 after them. PNG and PDF figures, source checksums, latent-array checksums, paired outcomes and preserved paths were verified. Training arms were timed sequentially on one laptop and the two seeds are descriptive. Previous artifacts and teammate inputs were preserved. Practical changes remain uncommitted.
