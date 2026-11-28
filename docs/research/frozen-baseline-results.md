# Milestone 2.3d — Frozen Gaussian solver baseline

## Smoke audit and measurement controls

The work started from a clean `ofm_taran` at `f5fbf0b`. The paired framework and the two previous smoke runs were inspected before execution. Every smoke sample row joined to exactly one per-call record and to its original input and one checkpoint-specific reference. The joined sample counts matched recorded batch sizes. Solver time exists in the call table only. Summing it after a row-level join would multiply work by batch size and is incorrect.

The adapter uses the teammate's Gaussian configuration unchanged. L-BFGS has gradient tolerance 0.01 and a ten-call wrapper cap, with an inherited small-time bypass below 1e-5. Strong Wolfe, displacement-25 retry, matching MLP starts, and Nesterov's 0.1 velocity criterion and 300 updates remain as published. The batch-gradient comparison uses the mean of paired detached implicit parameter gradients on the same rows. The stabilized loss-related vector is twice the displacement error divided by t + 1e-5. Unaccepted references leave reference-dependent errors blank. Report full-batch and matched-subset gradients separately. [Framework and scaling](frozen-comparison-framework.md)

CUDA synchronization brackets the production call, warm start and Nesterov curvature probe independently. Solver-only time includes mandatory production statistics, including the final L-BFGS residual evaluation. It excludes separate amortizer, smoothness, reference and diagnostic work. The end-to-end inverse total adds the matching warm-start or probe cost and excludes reference and diagnostic work. L-BFGS closures, optimizer iterations and wrapper calls use separate counters. Nesterov gradient calls, gradient samples and updates are separate units. Solver exceptions may have elapsed time with unavailable counters. Nonfinite coordinates and unaccepted references remain visible through status fields. The original smoke used cold, fixed-order calls. The new runner uses one warmup per method and checkpoint, and rotates method order across calls. Warmup and overall wall time are recorded separately. Timing remains machine-specific.

Nesterov nonexact endpoint calls consumed 46.46 of 78.42 CUDA solver seconds (59.2%) and 100.11 of 178.15 CPU solver seconds (56.2%). The ordinary and endpoint cohorts therefore need separate runtime estimates. Exact-one exceptions were cheap. The CPU and CUDA smoke runs also used different production precisions, so their timings are not a matched hardware-speed comparison.

## Planned configuration

The primary run compares the four applicable methods on the published Plain model, and all six on the MLP + Retry model with its **own** amortizer. Primary production uses RTX 3050 CUDA float32. A smaller CPU float64 correctness run uses the same protocol on a separate seed. Reference and additional gradient diagnostics are always CPU float64 and start from the exact represented production inputs.

The proposed CUDA sample design has seeds 9101–9103 with eight ordinary rows per seed and batch sizes 1, 4 and 8. Grouping is fixed and never mixes seeds. The CPU comparison uses seed 9110, four ordinary rows, and batch sizes 1 and 4. Input times in the primary cohort are uniform draws on the full range, with analysis bins bounded by 0, 0.1, 0.5, 0.9, 0.99 and 1. Sparse or empty bins are not filled. The independent stress seed 9190 supplies the same endpoint pair at times 0, 1e-9, 0.99, 1−2⁻²⁴ and exact one. The nonexact rows run at batch sizes 1 and 4. Exact one is isolated in a singleton. CUDA and CPU materialize interpolation at their production precision and preserve the actual represented time and coordinates.

The CUDA pilot uses seed 9101 with the same eight ordinary samples, batch sizes and complete stress cohort. The feasibility estimate scales ordinary measurements by the seed count and budgets the stress separately. It reserves time for the smaller CPU cohort and overhead. The full runner enforces a shared wall-clock budget across devices at safe observation boundaries. An incremental flushed JSONL journal retains checkpoint provenance, individual references, completed call and sample records, and warmup measurements even if the final tables cannot be written. An unexpected production exception stops the run after its record is written. The expected Gaussian Nesterov exact-one rejection is retained as an outcome.

## Feasibility pilot

The [CUDA pilot](../../adaptive_experiments/runs/frozen-pilot-ff016cea4c2647afbe6f3c4e00335449/cuda) completed in 202.6 seconds with 170 measured calls, 330 sample records and 26 independent references. All planned sizes ran, and the only exceptions were the expected exact-one Nesterov rejections.

| Pilot phase | Ordinary | Nonexact endpoint stress | Exact one |
|---|---:|---:|---:|
| Solver calls, s | 46.54 | 53.44 | 0.66 |
| Nesterov portion of solver time, s | 30.21 | 51.49 | 0.004 |
| Reference inverse, s | 18.39 | 2.81 | 0.97 |
| Reference gradient diagnostics, s | 2.33 | 0.97 | <0.01 |
| Candidate diagnostics including outer gradients, s | 53.68 | 15.65 | 0.72 |
| Nesterov smoothness probe, s | 1.47 | 0.50 | 0.11 |
| MLP warm start, s | 0.036 | 0.014 | 0.002 |

PyTorch peaked at 28.7 MiB allocated and 42.0 MiB reserved on the 4 GiB RTX 3050. These counters cover PyTorch allocations and do not measure the CUDA context or system-wide GPU usage. They demonstrate feasibility for tested batches on this machine. Pilot raw output including the recovery journal occupied 938,557 bytes. The full run was expected to need about 3 MB for raw outputs plus several MB for summaries and figures.

The ordinary pilot measured about 122.4 seconds and the repeated endpoint design about 74 seconds, with remaining time in warmups and other overhead. Multiplying the ordinary component by three and charging the endpoint cohort once gives about 445 seconds for CUDA. A conservative 250-second allowance for the small CPU check is based on its prior ordinary and endpoint cohort costs. Allowing 40% for new-seed long tails and system overhead puts the planning estimate near 17 minutes. The pilot supports running all three seeds and batch sizes 1, 4 and 8 under the 30-minute cap. The pilot seed is repeated in the baseline as a planned measurement and should not be counted as an independent replication.

## Analysis

Accuracy tables report per-stratum medians, 90th and 95th percentiles, maxima, available denominators, zeros and missing/nonfinite values. Strata separate device, precision, checkpoint, solver, batch size and cohort. Work is grouped from the call table and reported once per call, with row counts for context. The coverage table reports unsuccessful, nonfinite and unaccepted-reference counts. A separate time-bin table and Spearman coefficients describe associations without pooling strata. Small groups and constant variables have no correlation estimate.

The retrospective mixed-batch flag uses illustrative gates of inverse L² at most 0.01 and relative parameter-gradient L² at most 1%. It counts jointly scored rows and records a mixed call only if both passing and failing rows occur. These gates are diagnostic and are never passed to a production solver. Log plots omit nonpositive values only where necessary and annotate omissions. Raw tables preserve zeros and unsuccessful cases.

## CUDA results

The primary run completed in 387.4 seconds with 390 calls, 810 solver-row records and 58 unique references. PyTorch reserved 42 MiB at peak and allocated 28.7 MiB. The raw CUDA files, including the recovery journal, total 2,296,664 bytes. Solver-only time was 148.06 seconds and end-to-end inverse time was 152.81 seconds. Warm starts took 0.107 seconds and smoothness probes took 4.65 seconds. Reference solves took 43.56 seconds, reference diagnostics 8.34 seconds, and candidate diagnostics 178.45 seconds. These are measured components and the wall time also includes setup, warmups and writing.

All 48 ordinary references were accepted. The eight nonexact endpoint references had seven accepted, including two exact-zero solutions, and one stagnated. Both exact-one references were stationary and uncertified. Across 810 solver-row records there were two expected exact-one Nesterov exceptions, ten Nesterov endpoint row caps, eight ordinary L-BFGS attempt-cap rows (one call), zero returned nonfinite coordinates and zero retries. Three returned rows missed the L-BFGS residual target where evaluated. Batch gradients covered the full batch for 368/390 calls. Six used only the accepted subset and 16 had no batch gradient. Full and subset scopes are recorded separately.

### Ordinary CUDA batch size 8

Each row summarizes 24 accepted inverse comparisons and three calls. Gradient columns report relative L² error. Solver seconds and work counts are totals across the three calls. The work units are closures for L-BFGS and gradient samples for Nesterov.

| Checkpoint | Method | Median / p95 / max inverse L² | Median velocity L² error | Median relative row / batch gradient error | Solver s | Closures / gradient samples |
|---|---|---|---:|---|---:|---|
| Plain | Plain | .00113 / .00743 / .00782 | .00411 | .00297 / .00254 | .774 | 43 / — |
| Plain | Wolfe | .00489 / .01193 / .01469 | .01452 | .01253 / .01213 | 3.334 | 183 / — |
| Plain | Retry | .00113 / .00743 / .00782 | .00411 | .00297 / .00254 | .802 | 43 / — |
| Plain | Nesterov | .01185 / .02643 / .02935 | .05235 | .02438 / .01603 | 4.493 | — / 1292 |
| MLP + Retry | Plain | .00116 / .00588 / .00680 | .00465 | .00306 / .00288 | .664 | 44 / — |
| MLP + Retry | Wolfe | .00188 / .00835 / .01093 | .00768 | .00580 / .00314 | .824 | 49 / — |
| MLP + Retry | Retry | .00116 / .00588 / .00680 | .00465 | .00306 / .00288 | .734 | 44 / — |
| MLP + Retry | MLP | .00080 / .00466 / .00874 | .00266 | .00169 / .00074 | .671 | 45 / — |
| MLP + Retry | MLP + Retry | .00080 / .00466 / .00874 | .00266 | .00169 / .00074 | .753 | 45 / — |
| MLP + Retry | Nesterov | .01611 / .02981 / .03188 | .06585 | .04381 / .02691 | 5.006 | — / 1714 |

### Accuracy and work relationships

On ordinary batch-8 Plain L-BFGS for the two checkpoints, Spearman correlations with inverse error were .03/.01 for time, −.16/−.13 for pointwise minimum curvature, and .82/.58 for L² residual (24 pairs each, ordered Plain then MLP + Retry). Time versus stabilized velocity error was −.39/−.37. Residual versus relative parameter-gradient error was .64/.63 and stabilized velocity error versus relative gradient error was .75/.76. These small samples support testing residual-based indicators with outer-gradient fidelity as an outcome. A condition-versus-closure correlation at batch 8 uses only three calls per arm, which is too sparse to identify a stable work relationship. The pointwise Hessian is a local diagnostic.

In ordinary CUDA, 31/60 batch-4 calls and 18/30 batch-8 calls mixed rows above and below the joint retrospective gates. On the Plain checkpoint, Plain L-BFGS used 171, 74 and 43 closures across the same 24 rows at sizes 1, 4 and 8. Median inverse errors were .00197, .00207 and .00113. Wolfe instead used 163, 74 and 183 closures, with the largest total at batch 8. The cost and error changes depend on solver and layout.

On the matching MLP + Retry checkpoint, MLP + Retry used 146, 85 and 45 closures versus Plain’s 174, 81 and 44. Batch-8 median inverse and batch-gradient errors favored the learned initialization, while its maximum inverse error was higher. This indicates an accuracy tradeoff, with closure savings at size 1 only in this comparison. The archived displacement trigger never fired in the CUDA run. At t=.46090 the Retry arm returned displacement .933 and infinity residual .00813 with accepted-reference inverse error .01363 and relative gradient error 2.24%. This is evidence of a miss under the illustrative accuracy gates. Displacement alone does not quantify inverse error.

Nesterov satisfied its archived certificate for all 48 ordinary CUDA batch-8 rows. Among those rows, 30 exceeded inverse L² .01 and 45 exceeded relative gradient L² 1%. The certificate addresses the inherited criterion and the retrospective gates measure different quantities. The endpoint caps and exact-one exceptions remain visible in the coverage and work tables.

## CPU check and reference coverage

The CPU float64 check completed in 243.3 seconds. Together the timed CUDA and CPU sections took 630.7 seconds (10.5 minutes). CPU recorded 110 calls, 170 solver rows and 18 unique references. Solver-only time was 189.75 seconds. End-to-end inverse time was 191.44 seconds, including 1.67 seconds for smoothness estimation and 0.014 seconds for MLP initialization. Reference solves took 8.80 seconds, reference diagnostics 2.45 seconds, and candidate diagnostics 37.22 seconds. The raw CPU outputs total 507,877 bytes. All eight ordinary CPU references and seven of eight nonexact stress references were accepted. Both exact-one CPU references were stationary and uncertified. CPU produced no nonfinite coordinates, no retries, six Nesterov endpoint row caps and two expected exact-one Nesterov rejections. Batch gradient scopes were full for 92/110 calls, matched subsets for four, and unavailable for 14. CPU and CUDA times combine different production precisions and sample counts.

| Reference cohort | CUDA accepted / unique | CPU accepted / unique |
|---|---:|---:|
| Uniform ordinary | 48 / 48 | 8 / 8 |
| Nonexact endpoint stress | 7 / 8 | 7 / 8 |
| Exact one | 0 / 2 | 0 / 2 |

## Files and reproduction

The [baseline output](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7) contains per-device exact inputs, SHA256 provenance, raw samples, per-call work and batch gradients, unique references, and the flushed journal. See the [CUDA accuracy table](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/cuda/summary-accuracy.csv), [CUDA work table](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/cuda/summary-work.csv), [CUDA coverage](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/cuda/summary-coverage.csv), and [CPU accuracy table](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/cpu/summary-accuracy.csv) for quantiles, residuals, objective gaps, absolute and relative gradient errors, cosine similarities and observed denominators. The [overview](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/figures/overview.png) and [figure directory](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/figures) show the primary CUDA comparisons. Figures keep checkpoint and layout identifiable, and distinguish exclusions from zero-valued measurements. Reproduction commands are in the [experiment README](../../adaptive_experiments/README.md).

The baseline used f5fbf0b plus the local experiment driver changes hashed in each configuration. Solver, checkpoint and smoke artifact paths were unchanged. All 31 adaptive tests passed, including the three baseline regressions.

## Research decision

Prioritize selective per-sample L-BFGS refinement based on a measurable residual indicator, with outer-gradient error and end-to-end work as the evaluation outcomes. Compare a fixed per-row residual check with a time-scaled residual bound and a fixed-work baseline before introducing local curvature into the rule. The mixed batches and displacement-trigger misses justify testing an accuracy-aware retry. Time alone had weak association with ordinary inverse error in the selected batch-8 Plain L-BFGS comparisons. Use local curvature for stratification and prioritization until its reliability as a stopping indicator is characterized. A stagnation-aware refinement rule needs iteration traces or spike replay to establish whether the signal is useful.

Treat 9101–9103 and stress seed 9190 as development data. Reserve independent seeds such as 9301–9303 and a separate stress cohort for held-out evaluation after choosing thresholds. Increase the ordinary row count for held-out tail estimates. Keep training-quality and generalization claims out of this frozen two-checkpoint study. The small time bins and batch strata, unavailable references near one, system-specific timings, and different CPU/CUDA precisions limit inference. The wall-clock cutoff is checked between complete measurement events. Individual production traces were not collected, so an L-BFGS stop or cap alone cannot establish stagnation. Historical spike replay is the next approval-gated milestone.
