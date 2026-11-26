# Frozen-model inverse experiment protocol

## Questions and paired inputs

Test whether a future accuracy policy reduces compute for an agreed numerical error budget, then test whether matching that budget preserves the outer gradient. Freeze a checkpoint, put the model in evaluation mode, and verify that neither weights nor buffers change. Use disjoint tuning and evaluation seeds. Before seeing comparison outcomes, lock the primary gradient and velocity tolerances, acceptable failure rate, reference threshold, metrics, run counts and timing scope.

Generate one input manifest per seed and checkpoint configuration. Store original row IDs, source and target samples, the coupling, times, and the actual interpolated tensor. Replay exact batch order, batch boundaries, precision, inputs and initial guesses across methods. Use the same reference for all methods on a manifest. Compute the reference by promoting the actual solver inputs and model weights, so regenerating or rounding the interpolation cannot contaminate the primary comparison. Use a separate common-dtype check if measuring precision sensitivity.

Use three cohorts.

1. **Primary** draws paired inputs with the inherited full-range time sampler and an independent coupling for the toy task. Record any tiny-time eligibility bypass and include those rows in end-to-end error summaries. Keep the same time weighting and sample handling across methods; additionally tabulate eligible rows.
2. **Time-stratified diagnostics** oversample both tails and report bin counts, quantiles and failures by bin. Suggested boundaries are 0, 1e-5, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.99999 and 1. Log actual representable values and expose rounding to zero or one. Test exact zero analytically and place exact one in a separate cohort with explicitly positive curvature if an inverse is required. Use the same source-target pairs in an optional repeated-time sweep. Keep these results separate from full-range aggregates.
3. **Ground-truth and replay diagnostics** use positive-semidefinite quadratic potentials with analytic inverses plus saved spike events when available. Vary dimension, Hessian spectrum and endpoint time. A conditioning sweep at fixed time separates time from curvature. If regrouping rows by policy, match grouping with a fixed-tolerance control to isolate regrouping effects.

Restricted-time methods can be reported as historical objective variants or evaluated on their own paired truncated cohort. Main adaptive comparisons preserve the original time sampling distribution.

## Methods and fairness

| Arm | Control |
|---|---|
| Plain L-BFGS | Shared interpolated-point start, tolerance and cap from the baseline manifest. |
| Strong Wolfe | Same start, objective and tolerance with line search enabled. |
| Displacement retry | Reuse the existing rule and restart behavior. Charge both attempts including failed or discarded work. |
| MLP and MLP-retry | Load a matched frozen amortizer if available. Compare its supplied start against the baseline start while holding refinement fixed. Replay identical MLP guesses across refinement variants. Profile its prediction cost and report training cost separately. Without matched weights label the arm unavailable. |
| Future time-adaptive and conditioning-aware methods | Compare against the same fixed-policy starts and solver budgets. Report the overhead of curvature estimation, active masks and regrouping. Compare fixed accuracy at varying compute and fixed compute at varying accuracy. |

PyTorch L-BFGS sees one flattened batch. Its maximum-component stop, shared line search and history can make a hard row delay all rows. Record the actual norm used by each policy and the norm used for reporting. Sweep at least single-row or small equal-size groups and the inherited batch configuration where feasible, with equal grouping across fair controls. Log wrapper calls, optimizer state iteration deltas and closure evaluations separately. A cap of 10 wrapper calls can still entail many optimizer iterations. Count additional residual, Hessian/curvature and line-search work.

## Numerical reference and measurements

Use the existing CPU float64 damped Newton diagnostic as the first reference candidate, with analytic quadratics as an independent validation tier. Recompute the residual, verify finiteness, monitor stagnation and linear-solve failures, and record the residual-derived coordinate and velocity bounds with their assumptions. Compare hard rows against a second high-accuracy solve or alternate initialization, and retain references that meet a preregistered threshold comfortably tighter than candidate tolerances. Mark unresolved references explicitly. Include their count and candidate residuals. A numerical reference and its conditional bound differ from a certified exact inverse. At extreme times record bounds that overflow or fail to resolve the desired accuracy.

| Granularity | Measurements |
|---|---|
| Sample | Recomputed residual L² and L∞ at the returned iterate, error from reference in coordinates and stabilized velocity expression, optional ideal velocity error for positive time, minimum and maximum eigenvalues of the interpolation Hessian and spectral condition number. Record spectra at the initial, returned and reference points where affordable. |
| Batch or bin | Outer-gradient L² difference, relative L² with a documented floor and cosine when defined. Use the same OFM proxy, parameter ordering, masks, reduction, Hessian routine and precision for both gradients to isolate the inverse. Compute the reference gradient at the numerical reference coordinates. Record any casting in a separate precision check. |
| Attempt and batch | Wrapper calls, optimizer iterations, closure evaluations, extra diagnostic and curvature evaluations, retry counts, synchronized wall time. Report warmups, repeat counts and thread settings. Separate core solve, initialization, diagnostics, Hessian/gradient calculation and end-to-end latency. |
| Failure | Retain nonfinite results, cap hits, residual misses, stagnation, exceptions, skipped rows, nonpositive measured eigenvalues and unresolved references as distinct statuses. |

Summarize median, p90, p95, p99, worst case and failure rates by time bin, checkpoint and method. Compare paired error and work differences. For intervals use seed or batch resampling as appropriate and retain within-batch dependence. For later training, compare by both iteration and compute using paired seeds, live/EMA consistently, sliced W₂ for marginal agreement, and known-map L²-UVP, displacement cosine and transport cost where available.

## Execution environments

Native Windows can support artifact/CSV analysis now. Small analytic and 2D frozen CPU experiments can run there once PyTorch is available and the new entry point avoids the existing trainer's POSIX imports. Use WSL or Linux for direct reuse of the current diagnostic CLI. Verify CUDA with a small memory smoke test before increasing batch size on the 4 GiB GPU. MPS can be an optional macOS solver backend, with float64 reference work on CPU. Use Compute Canada for matched multi-seed timing, higher-dimensional Hessian batches, replay grids and later training. Allocate and log equivalent devices, request matching resources, and keep per-device timings distinct.
