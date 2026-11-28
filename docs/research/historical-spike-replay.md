# Historical Gaussian spike replay

## Provenance and protected loading

The checkout was on ofm_taran at 9f9b2d7189275de23e9922eda395e0d2a646df06. Tracked files were clean at entry. The previously measured frozen baseline and pilot directories were already untracked and were retained. All three events loaded on CPU using weights_only=True.

| Capture under cc_experiments/results | SHA256 |
|---|---|
| plain/seed_42/spikes/iter_016468.pt | 2f40cf28638b475d1b32cd457cc97d2e152b2a74ade6fae64c2c35d840d4ad66 |
| mlp/seed_42/spikes/iter_016469.pt | ae97c7ebd7034d4e6535aee621eeaa01423f25e7f8bb7dcc347e061b8754b882 |
| retry/seed_42/spikes/iter_028821.pt | 7e21ea70a035e1af7833e174d5996d81fa1eb4dce74241e4448d37c08f6aadce |

Each event stores pre-update live and EMA ICNN weights, optimizer and RNG states, full float32 X0/X1/Xt and t, inverse coordinates, solver summaries and final residual vectors, loss/proxy metrics and the recent-loss baseline and ratio. MLP also stores its matching amortizer, amortizer optimizer and float32 initial coordinates. The replay strictly reconstructs live weights and uses matched amortizer weights only. It consumes weights and exact saved inputs without restoring the optimizer or RNG. It reconstructs non-amortized initial coordinates as Xt. The captures contain no populated inner trajectory. The architecture is the two-dimensional Gaussian ICNN, width 1024 with two hidden layers, 1,024 training rows and a 128-row Hessian chunk. The archived L-BFGS tolerance is 0.01, the inherited wrapper cap is 10, and the Retry displacement threshold is 25. The saved restricted-range options do not apply to these methods. See [trainer capture and loss](../../cc_experiments/train.py#L232) and [protected reconstruction](../../adaptive_experiments/checkpoints.py).

## Selection, computation and feasibility

Before scoring against references, interleave descending ranks of archived residual, displacement and loss, high and low time, and evenly spaced row indices, with nonfinite archived coordinates prioritized and duplicates removed. The pilot selects six rows per capture. The expanded replay uses the first 24 under the same rule. The outputs list exact row IDs. These cohorts deliberately enrich extremes, so their rates cannot be interpreted as population estimates. Complete production solves preserve all 1,024 rows and their order. The selected subset is solved separately with the same production adapter, with its own batch stopping behavior and Nesterov smoothness probe. Standalone Plain/MLP runs with matching initial settings provide same-layout first-attempt coordinates for the respective Retry arms. The inherited Retry algorithm restarts the entire batch from Xt. Closure totals for the two attempts are recorded separately.

The independent CPU float64 reference uses represented inputs and weights and a global lower bound of 1−t where applicable. Candidate and reference derivatives are evaluated in CPU float64. Reported batch-gradient comparisons for full solves cover selected accepted pairs, and their scope is labeled. Whole-batch loss and finite-coordinate counts cover every row. The reference and production solvers are independent. The teammate's diagnose.py also uses a float64 Newton solve with residual-reducing backtracking. Its optional Adam replay was outside scope. The production proxy reproduction uses the inherited chunked Hessian routine. The numerical IHV comparison uses linear solves in diagnostic precision. See [teammate diagnostic](../../cc_experiments/diagnose.py) and [replay implementation](../../adaptive_experiments/spike_replay.py).

The [pilot](../../adaptive_experiments/runs/spike-pilot-357499cec4ee4085ad03f3c4b8da8cd5) accepted 18/18 references. References plus their diagnostics cost 21.61 seconds. Peak PyTorch reserved GPU memory was 66 MiB and raw pilot storage was 2.69 MB. Full-layout production solve times in the pilot were 5.28–13.54 seconds per measured call, while selected candidate diagnostics were about 1.1–1.3 seconds per call. Extrapolating 21.61 seconds for 18 selected references to 3,072 rows gives about 61 minutes for reference and reference diagnostic work alone. This estimate may overstate ordinary-row cost because selection enriches difficult rows. It supports the reduced diagnostic scope on the 30-minute local budget. Full reference coverage and whole-batch reference gradient fidelity remain Compute Canada candidates.

## Retrospective assessments

For t below one, use the convexity bound 2||r||₂ / ((t+epsilon)(1−t)) for the error of the stabilized vector. Thresholds on that upper bound are equivalent to a time-dependent residual threshold. Compare displacement 25, residual norms 0.001/0.01/0.1, and velocity bounds 0.01/0.1/1. Raw assessment tables score inverse L² > 0.01 and relative parameter-gradient L² > 1% separately. Accepted reference outcomes are assessment labels only. Missing measurements are reported as unavailable. The bound can be conservative, especially near one, and is not itself a certificate for the outer gradient. The displacement classifier on saved outputs is retrospective. Actual Retry triggers come from the first attempt.

## Failure mechanisms

Plain row 153 (t=0.996819) had archived inverse error 713.85 and displacement 711.58. Its local condition number was about 1, while both eigenvalues were near the small global curvature bound. This example separates low absolute curvature from poor condition number. Its stabilized loss contribution was about 2.05 million and relative parameter-gradient error was about 22.5 million. MLP row 455 (t=0.987158) had inverse error 620.81, displacement 618.59, condition number about 1.001, and loss contribution about 1.58 million. The large IHV and parameter-gradient deviations on these failure-selected rows support an inverse error association with the archived loss. The captured batches contain finite coordinates and lack the iteration traces required to diagnose a specific line-search or curvature-pair failure.

Retry row 444 (t=0.999150) illustrates a different mechanism. The archived coordinate was approximately (−229.159, −46.982), and the independent reference was approximately (−229.146, −46.976). The archived displacement was 229.08, inverse error 0.01438, residual 4.34e−5, objective gap 1.63e−7, stabilized-vector error 0.02878, IHV error 33.83 and relative parameter-gradient error 0.0057%. The reference minimum eigenvalue was about 8.50e−4 and its conservative coordinate bound was below 1e−10. This row exceeds the illustrative inverse gate and passes the gradient gate. Its distance and most of its loss contribution are explained by the legitimate distant solution. The saved-row loss contributed about 214 to the historical batch mean of 247.59. A lower replay loss on this event can coincide with a worse inverse.

## Reconstruction and replay interpretation

The float32 reconstruction of Xt matches the stored inputs, and the reconstructed MLP warm start matches the saved guess. On Plain and MLP, maximum per-row residual discrepancies are below 4e−6. The archive's mean true loss and signed proxy loss also reproduce to float32 rounding. Re-solving can instead return very different coordinates. The Plain replay had maximum component difference about 400 from the archived inverse and the MLP replay about 669. These are new trajectories on preserved inputs, under the local PyTorch/CUDA stack. The replay does not infer bitwise agreement with the original training host.

On the Plain capture, direct Wolfe and triggered Retry both returned mean loss 43.78 with maximum selected inverse error 0.00176. Plain L-BFGS hit its cap and returned mean loss 26,997.83 and maximum selected error 721.61. The first attempt used 200 closures and the whole-batch Wolfe retry used another 49. The matching standalone first attempt had 269 of 1,024 rows over the displacement trigger. One of the 24 scored rows already passed both illustrative gates before retry. Three out of 24 selected Nesterov rows hit the update cap, and the worst selected inverse error was 0.0800. Smaller matched subsets changed optimizer trajectories substantially. For example, the Plain L-BFGS subset replay used the same closure cap but its mean loss exceeded one billion on the selected rows. That subset loss has a different denominator from the original batch loss.

## Milestone 3 recommendation

Start from the inherited batch L-BFGS inverse. Compare fixed per-row L² residual triage and time-scaled residual triage, then refine only flagged rows with bounded extra work. Compare against the same first pass, the inherited whole-batch displacement retry, and fixed-work alternatives. Score inverse and outer-gradient fidelity jointly and charge residual checks and regrouping to end-to-end time. A time-scaled velocity bound can flag high-risk endpoint rows. An outer-gradient target still needs independent evaluation. Keep a separate finite-value check, preserve hard work caps, and use local curvature for diagnostic stratification until a deployable rule has been validated.

Use ordinary seeds 9101–9103 for development, and fresh ordinary seeds such as 9301–9303 for evaluation after freezing thresholds. Retain these captures as a named historical stress suite. Their failure-selected rows and batch compositions are unsuited to estimating a population improvement. Full-batch reference gradients, training propagation, transport outcomes and exact hardware trajectory reproduction remain unresolved.

## Archived-output threshold comparison

All 72 selected archived outputs were scored. These are retrospective enrichment-set counts, with 41 inverse failures and 49 gradient failures under the illustrative gates.

| Score threshold | Inverse FP / FN | Relative gradient FP / FN |
|---|---:|---:|
| Displacement > 25 | 0 / 9 | 1 / 18 |
| Residual L² > 0.001 | 10 / 1 | 4 / 3 |
| Residual L² > 0.01 | 0 / 2 | 0 / 10 |
| Residual L² > 0.1 | 0 / 3 | 0 / 11 |
| Stabilized velocity error bound > 0.01 | 20 / 0 | 12 / 0 |
| Stabilized velocity error bound > 0.1 | 12 / 0 | 6 / 2 |
| Stabilized velocity error bound > 1 | 3 / 2 | 1 / 8 |

The tight velocity-bound threshold identified every gradient-gate failure in these samples and also flagged 12 of the 23 rows that passed the gradient gate. It identified every inverse-gate failure and flagged 20 of 31 passing rows. A residual threshold of 0.001 missed three gradient failures with four false positives. These differences motivate comparing the two indicators explicitly, alongside refinement cost and held-out accuracy. Per-capture and per-method tables preserve the four confusion-matrix cells and unavailable counts.

## Independent numerical cross-check

For the highest archived loss row in each capture (Plain 153, MLP 455 and Retry 444), the existing SciPy cross-check started from the exact represented Xt in CPU float64. The independent hybr root finder reported convergence for all three and agreed with the damped Newton coordinates to at most 8.24e−12 in L². The trust-exact objective solver agreed to at most 8.71e−12, but reported failure to predict improvement on the Plain and MLP cases. Those statuses are retained. Agreement is numerical evidence, with separate conservative residual bounds in the reference CSV.

## Completed replay measurements

The [expanded replay](../../adaptive_experiments/runs/spike-replay-1f30445c1ccd4c6dbcc2dc3cafd1e2ac) finished in 427.5 seconds on the RTX 3050. Peak PyTorch-reserved memory was 72 MiB. There were 14 original-layout production solves, 14 subset solves, and three saved-output evaluations. All 72 selected references were accepted. The largest conservative coordinate bound across them was 4.16e−9. Full-layout loss is over all 1,024 rows. Inverse and gradient maxima use 24 accepted reference rows per capture and method.

| Capture | Full-layout method | Batch mean loss | Maximum scored inverse L² | Maximum scored relative gradient L² | Solver seconds |
|---|---|---:|---:|---:|---:|
| Plain | Saved | 25,952.58 | 713.85 | 2.25e7 | — |
| Plain | Plain | 26,997.83 | 721.61 | 2.28e7 | 15.55 |
| Plain | Wolfe | 43.78 | .00176 | .0149 | 1.29 |
| Plain | Retry | 43.78 | .00176 | .0149 | 14.11 |
| Plain | Nesterov | 43.36 | .0800 | .137 | 5.54 |
| MLP | Saved | 36,132.05 | 620.81 | 8.28e6 | — |
| MLP | Plain | 40,845.34 | 741.75 | 2.27e7 | 15.85 |
| MLP | Wolfe | 49.84 | .00179 | .00626 | 1.06 |
| MLP | Retry | 49.84 | .00179 | .00626 | 14.11 |
| MLP | MLP | 31,797.22 | 586.56 | 7.34e6 | 13.60 |
| MLP | MLP + Retry | 49.84 | .00179 | .00626 | 14.85 |
| MLP | Nesterov | 49.40 | .00807 | .110 | 5.97 |
| Retry | Saved | 247.59 | .0181 | .0874 | — |
| Retry | Plain | 247.55 | .0325 | .0188 | 2.35 |
| Retry | Wolfe | 247.53 | .0223 | .130 | 3.72 |
| Retry | Retry | 247.53 | .0223 | .130 | 6.39 |
| Retry | Nesterov | 51.44 | 165.71 | .710 | 5.53 |

On MLP, the matched warm start did not prevent the cap or large errors in this captured potential. The first Plain and MLP attempts exceeded the displacement threshold on 269 and 273 of 1,024 rows respectively. Neither had a scored row satisfying both gates. Each whole-batch retry used 200 first-attempt closures plus 47 Wolfe closures. On the Retry capture, a single row exceeded the threshold and 21/24 scored rows already satisfied both gates. The retry spent 69 plus 158 closures, versus the archived 71 plus 78. It reduced the maximum selected inverse error from 0.0325 to 0.0223 while increasing the maximum selected relative gradient error from 1.88% to 13.0%. Nesterov capped on four of 24 scored rows and returned a severe inverse error on the distant-solution row. This accounts for the apparently favorable yet misleading loss of 51.44.

The expanded output retains all trigger IDs and both attempt counters separately, reference bounds and statuses, matched-subset gradient results, full-batch coordinates, [SciPy cross-checks](../../adaptive_experiments/runs/spike-replay-1f30445c1ccd4c6dbcc2dc3cafd1e2ac/scipy-crosscheck.csv), and [six figures](../../adaptive_experiments/runs/spike-replay-1f30445c1ccd4c6dbcc2dc3cafd1e2ac/figures). All 35 adaptive tests passed. Teammate source, archived captures, published checkpoints and prior measurements were preserved.
