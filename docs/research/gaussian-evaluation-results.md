# Gaussian AS-LBFGS accuracy–cost results

## Measurement and interpretation

The [locked protocol](gaussian-evaluation-protocol.md) separates development, held-out ordinary, endpoint, historical, and optional scaling cohorts. The checkpoints are published step-30000 Plain and MLP + Retry. All primary solves use CUDA float32 and the diagnostic references use CPU float64 on the represented production inputs. The runner writes each call before advancing. Selection is written before the held-out manifests are generated.

Sufficient inner work means achieving a predeclared accuracy target at a measured cost in a specified checkpoint, layout and cohort. In this evaluation the candidate targets are illustrative and we inspect both complete aggregate gradients and per-row tails. Batch gradient agreement can mask canceling row errors. The stationarity residual yields an inverse and stabilized-vector bound under convexity and t < 1, but the outer gradient also uses the inverse Hessian and mixed derivatives. The observed outer-gradient relationship is empirical.

Numerical summaries report counts alongside medians, p90, p95 and maxima. Invalid solver outputs and unaccepted references are retained in the denominators and status tables. Batch Pareto comparisons require complete matched gradient measurements. Hardware runtime includes actual solver staging, warm start, Nesterov probing and deployed policy checks. It excludes reference and comparison diagnostics. Batch or seed is the unit of paired runtime and aggregate-gradient comparisons.

## Minimal practical validation after review

Use one published 512-dimensional FFHQ latent checkpoint with a verified protected state-dict load and matching amortizer. Start with two paired frozen latent batches of eight, measure original MLP + Retry, the strongest tight fixed-tolerance control, and at most one development-selected AS-LBFGS setting. Use a small independently validated gradient-diagnostic subset and report reference acceptance and fallback frequency. Charge Hessian/linear-solve cost separately and stop at a memory pilot before choosing a larger batch. The experiment needs the original latent sampling distribution and matching assets.

For training, compare inherited MLP + Retry and the best Gaussian fixed-tolerance control, optionally adding one AS-LBFGS configuration that earns a useful frozen operating point. Use three paired seeds with the same initial model and optimizer state, data order and times. If starting from a published export, initialize a fresh optimizer for every arm and label it a short continuation because exports omit optimizer state. Run a 300-step pilot and extend at most to 1,000 steps if timing and stability permit. Track all-in time, skipped or unstable updates, paired outer-gradient drift on periodic frozen probes, and held-out transport metrics. Only actual training can establish update stability, transport preservation and end-to-end training speed.

## Development and frozen selection

The 37.0-second pilot peaked at 42 MiB of PyTorch-reserved GPU memory and projected 2,086 seconds for core solver calls and candidate diagnostics, before remaining references. The development grid used 25 arms, two seeds, both checkpoints and two layouts, for 200 paired calls. The complete results are retained. Selection used only the development measurements and froze 18 configurations, including both inherited methods, v1, and matched allocation and first-pass controls.

| Development arm | Median batch gradient error | P90 row gradient error | Median gradient-row work per input row | Policy-unresolved fraction |
|---|---:|---:|---:|---:|
| Fixed L-BFGS 0.01 | 0.00962 | 0.0173 | 17 | — |
| Fixed L-BFGS 0.001 | 0.00102 | 0.00196 | 23 | — |
| Fixed L-BFGS 0.0001 | 0.000110 | 0.000197 | 27 | — |
| Fixed L-BFGS 0.00001 | 0.0000216 | 0.0000458 | 33.5 | — |
| Fixed selective 0.001, production first pass | 0.00436 | 0.00778 | 25.77 | 39.4% |
| Fixed selective 0.001, one-wrapper first pass | 0.00674 | 0.00666 | 26.20 | 30.6% |
| Time-scaled selective 0.01 | 0.00408 | 0.00866 | 27.20 | 45.6% |
| Inherited Nesterov | 0.0538 | 0.133 | 61.84 | — |

At the predeclared 0.001 median batch-gradient target with the paired row-tail guard, only the tighter fixed family qualified across the evaluated families. All four adaptive groups required the fallback selector at this target. At 0.01 the cheapest selected time-scaled settings used a stabilized-vector budget of 1.0. On these samples their aggregate accuracy was the same as the 0.01 fixed optimizer baseline, with additional assessment cost. The two-wrapper first pass reproduced the production-first aggregate statistics, while the one-wrapper first pass increased median batch error and slightly increased total median work at the matched fixed threshold. A wrapper call already permits multiple optimizer iterations, so a smaller cap does not necessarily buy a cheaper solve.

### Paired held-out example on Plain

Across the three independent Plain batches at size 32, inherited L-BFGS had median aggregate gradient error 0.194% at 22 gradient-row evaluations per input row. Fixed selective at residual 0.001 reached 0.151% at 30.875 evaluations, and its whole-batch match reached 0.156% at 45. Direct fixed L-BFGS with optimizer tolerance 0.0001 reached 0.0052% at 35 evaluations. Selective allocation saved work versus whole-batch refinement at similar aggregate accuracy, but tightening the optimizer delivered substantially stronger accuracy near the same work as the selective arm.

## Held-out accuracy and cost

The 18 frozen arms ran on three untouched seeds at batch sizes 8 and 32, for 216 ordinary calls and 4,320 solver-row outcomes. The two layouts share their first eight rows within each seed. All 192 unique ordinary reference inputs across the two checkpoints were accepted. Every ordinary call had a complete paired gradient and finite coordinates. Policy flags nevertheless remained unresolved for 1,319 solver-row outcomes across the adaptive arms. Those finite outcomes were retained in accuracy summaries. The selected tighter fixed control at 0.0001 passed the illustrative 0.1% aggregate gradient gate in every checkpoint/layout/seed combination.

| Checkpoint / batch | Inherited error / work | Tight fixed 0.0001 | Fixed selective 0.001 | Fixed whole 0.001 | Time-scaled selective 0.01 |
|---|---:|---:|---:|---:|---:|
| Plain / 8 | 0.572% / 15 | 0.0095% / 26 | 0.572% / 25.38 | 0.356% / 34 | 0.572% / 25.75 |
| Plain / 32 | 0.194% / 22 | 0.0052% / 35 | 0.151% / 30.88 | 0.156% / 45 | 0.131% / 35.38 |
| MLP + Retry / 8 | 0.863% / 10 | 0.0081% / 16 | 0.320% / 23 | 0.235% / 25 | 0.0723% / 23.63 |
| MLP + Retry / 32 | 1.598% / 15 | 0.0069% / 31 | 0.221% / 25.38 | 0.281% / 37 | 0.178% / 30.88 |

Cells report the median relative aggregate gradient error and median gradient-row evaluations per original row, across three paired batches. The inherited 1% gate passed 3/3 batches in both Plain strata, 2/3 in MLP + Retry batch 8, and 1/3 in MLP + Retry batch 32. Tight 0.0001 passed 3/3 in all strata. Nesterov passed 1/12 at the 1% gate and used 34–81 gradient-row evaluations per input row across stratum medians. Its median smoothness-probe time was about 42–44 ms. The operating-point table keeps missing achievable levels explicit.

At comparable accuracy against the same whole-batch rule, selective allocation saves work in useful cases. The Plain batch-32 fixed comparison saves about 31% of median work. MLP + Retry batch-32 fixed selective similarly uses 25.38 versus 37, with a lower median aggregate error. Across 72 matched ordinary allocation contrasts, the median work saving was zero for the 26 with initial unresolved fraction below 0.25, 25.4% for the nine in [0.25, 0.75), and 15.0% for the 37 at or above 0.75. Selective was faster in 38 of 72 contrasts and had a worse batch-gradient error in 25 of 72. Those comparisons are repeated configurations on paired batches, not independent replications. Subset management and assessment cost median 0.050 s at batch 8 and 0.071 s at batch 32. Savings in gradient-row count do not establish a runtime saving.

The cheap first pass at the matched fixed threshold increased median paired work by about 28% on both Plain layouts, and increased median paired aggregate error. With the matching amortizer, it used about 4–6% less median paired work but took about 9–18% longer. Its error was broadly similar at batch 8 and worse by a median 0.047 percentage points at batch 32. Three-seed paired ranges are descriptive and stored with the results.

## When enough work has been performed

For the loose illustrative 1% aggregate gate, original L-BFGS already sufficed on every held-out Plain batch and three of six MLP + Retry batches. Inspect row tails as well. On MLP + Retry batch 32, 3 of 23 original outputs with residual L² at most 0.001 still exceeded 1% relative row gradient error. Under fixed selective 0.001, four of 80 low-residual rows exceeded the gradient gate. Four of the 11 rows at t ≤ 0.1 exceeded 1% under this policy, versus zero of the ten with t > 0.9. On Plain, none of the 64 analogous fixed-selective low-residual rows exceeded 1%. A fixed residual rule is therefore a useful stationarity check, with gradient relevance depending on the checkpoint and time regime.

Tight 0.0001 reached median aggregate errors of 0.0052–0.0095% at 16–35 gradient-row evaluations per input row across the four held-out strata, with p90 relative row error below 0.030% in all four. On development, tightening from 0.01 through 0.001 to 0.0001 cut median aggregate error by nearly two orders of magnitude for ten extra evaluations per row. Going to 0.00001 added another 6.5 evaluations per row and reduced error further, from about 0.0110% to 0.00216%. This is a smaller absolute improvement and may be unnecessary for looser targets. No universal training tolerance is implied.

The time-scaled rule had some better operating points than fixed assessment at comparable adaptive work. On MLP + Retry batch 8, its 0.01 budget reached 0.0723% aggregate error at 23.63 evaluations, versus 0.320% at 23 for fixed selective 0.001. Tight fixed 0.0001 achieved 0.0081% at 16. The time-scaled budget of 1 left ordinary aggregate errors equal to the inherited solve with extra assessment cost. The strict 0.001 budget left 94 of 96 Plain and 76 of 96 MLP + Retry rows unresolved at batch 32 under the available refinement budget, despite aggregate gradient medians below 0.18%. A velocity-oriented bound can be permissive or conservative for the outer gradient. No general improvement over tight fixed L-BFGS was observed.

## Historical and endpoint stress

On the frozen Plain training failure, original Retry reached 0.128% matched aggregate gradient error on eight accepted-reference rows for 251 gradient-row evaluations per input row. V1 reached about 670% at 217. The batch-size-scaled current-candidate selective method reached 1.10% at 261.45, returned finite coordinates for all 1,024 rows and left 330 unresolved. Its maximum scored inverse error improved from v1's 3.087 to 0.000753, versus Retry's 0.000558. The matched whole-batch arm used 266 evaluations per row, reached 0.975% aggregate gradient error, and left 502 unresolved. The explicit xₜ restart arm used 266.45 evaluations per row, reached 3.12% aggregate gradient error and left 963 unresolved. Its 2,940 restarts count repeated row work across rounds. Full-batch maximum residuals for Retry, v1, current selective, xₜ restart and whole-batch were 0.0111, 6.61, 0.0234, 0.156 and 0.0575, respectively. These results show partial recovery over v1 and preserve inherited Retry as the stronger safety baseline on this event.

Endpoint stress retained seven of eight nonexact references, including analytical zero, and neither exact-one reference qualified. Across 72 calls there were two expected missing outputs for inherited Nesterov at exact one and no other nonfinite or missing coordinates. The time-scaled criterion remained unresolved at exact one, as designed. Neither the endpoint results nor the failure-selected historical rows affected selection.

## Artifacts and reproducibility

The [primary run](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651) contains the full locked configuration, source and checkpoint hashes, represented inputs, 338 unique reference records, 493 call records, 8,540 scored row outcomes, frozen selection, and summary tables. Core runtime was 37 min 0 s and peak PyTorch-reserved GPU memory was 62 MiB. The allocator counter excludes the CUDA context, drivers and other processes.

- [Held-out gradient error versus work](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/heldout-work_per_row.png)
- [Held-out gradient error versus latency](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/heldout-runtime.png)
- [Held-out errors versus time](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/heldout-error-time.png)
- [Paired allocation and additional work](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/allocation-and-additional-work.png)
- [Historical recovery](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/historical-recovery.png)

Log figures omit zero, missing and nonfinite errors where needed. Source tables retain those outcomes and denominators. The endpoint report distinguishes unaccepted references, policy-unresolved finite outcomes and solver exceptions. The historical aggregate gradients cover the same eight scored rows rather than the full batch. Commands are in the [experiment README](../../adaptive_experiments/README.md). All 44 tests passed. The only local commit is the requested v1 archive and all consolidated changes remain uncommitted.

Candidate diagnostics consumed about 1,614 seconds of core runtime and remained outside deployed solver timings. Independent reference solves consumed 193 seconds plus 47 seconds for reference diagnostics. Measured end-to-end solver calls consumed 349 seconds across all core cohorts, including approximately 127 seconds on the ordinary held-out calls. These components are logged separately and do not sum exactly to wall time because the remaining time includes setup, warmups and journal I/O.

The fixed optimizer tolerance is the inherited batch-wide maximum absolute gradient component criterion inside L-BFGS. The selective thresholds are per-row L² acceptance checks. Numeric values from the two criteria are not interchangeable. The measured comparison therefore uses realized work and independent outer-gradient errors rather than matching numeric tolerance labels.

## Research conclusions

1. Enough work is the earliest measured operating point that meets both the chosen batch-gradient error and its row-tail requirement with acceptable failure coverage. On these Gaussian checkpoints, the inherited first pass can suffice for a loose target. The 0.0001 fixed optimizer tolerance is the strongest measured general Gaussian accuracy–cost baseline for tighter targets.
2. Time-scaled assessment improves some adaptive operating points but does not consistently improve upon tight fixed L-BFGS. The stabilized-vector bound is valuable in its own norm and has no outer-gradient guarantee.
3. Selective allocation can reduce work versus the corresponding whole-batch refinement. Its advantage depends on how much refinement a batch actually needs. Near zero dispatches there is little additional work to save, and near universal failure only later shrinking subsets can help. Some matched comparisons exchange lower work for worse gradient fidelity or higher latency.
4. Keep inherited Retry as the historical stability baseline. Under the larger normalized budget, current-candidate refinement recovered much of the v1 failure. Explicit xₜ restart was worse on the captured batch. This single event cannot establish a general restart preference.
5. Actual training is needed to determine a sufficient gradient target, optimizer update sensitivity, failure propagation, transport quality and wall-clock benefit. Higher-dimensional frozen checks can establish transfer of numerical and computational trade-offs before spending a training budget.

## Secondary 128-row diagnostic

The [scaling run](../../adaptive_experiments/runs/gaussian-scaling-98727d9936054767bdbed95ac6069c31) completed eight calls on the separate seed 9403. All 256 unique references were accepted. It took 7 min 3 s and peaked at 44 MiB PyTorch-reserved GPU memory. With the core evaluation, cumulative measured experiment time was 44 min 3 s, inside the 90-minute budget.

On Plain, selective and whole-batch work was 30.13 versus 48 evaluations per row at fixed residual 0.001. Selective retained the original 0.0653% aggregate gradient error, while whole-batch reached 0.0500%. Tight optimizer tolerance 0.001 reached 0.0125% at 30 evaluations. On MLP + Retry, selective used 25.76 evaluations and reached 1.15%, versus whole-batch at 31 and 1.44%. Tight optimizer tolerance 0.001 reached 0.170% for 25 evaluations. Both checkpoints had about 29.7% initially unresolved rows under this assessment. These one-seed results reinforce the allocation comparison and show that whole-batch vectorization can offset a selective work advantage in latency. They do not have independent runtime replication.
