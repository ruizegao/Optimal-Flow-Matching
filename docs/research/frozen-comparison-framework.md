# Milestone 2.3c — Paired frozen-model comparisons

## Experimental controls

The smoke framework starts from the published step-30,000 Plain and MLP + Retry checkpoints. Each checkpoint supplies one frozen ICNN to all of its solver arms. Only the matching MLP + Retry checkpoint supplies amortized starts. Stable sample IDs link exact inputs, solves, references and batch measurements. Within a device/precision run, all methods and layouts use the same materialized source, target, time and interpolated inputs. CPU production uses float64 and CUDA production uses float32. The stress time just below one is representable in both formats. The two runs share the deterministic sample design, with a separate reference per precision to reflect the actual rounded solver inputs.

The smoke samples three full-range times from seed 8191. One additional fixed source-target pair supplies a four-row stress cohort with times 0, 1e-9, 0.99 and $1-2^{-24}$. Exact one is isolated in its own cohort. Each row runs alone and then in its cohort batch. The exact-one batch is a singleton in both layouts. This intentionally repeats an edge case and does not contribute evidence about batch composition. All ordinary starts use the interpolated point. The matched MLP starts use the saved residual formula. The archive distribution is a standard Gaussian source and an independent mixture of eight Gaussians with radius three and within-mode standard deviation 0.4. The local smoke generator matches the law and uses the Milestone 2.3b generator, not the original Compute Canada bitstream.

## Production settings and work

| Arm | Configuration |
|---|---|
| Plain | PyTorch L-BFGS, no line search, maximum component tolerance 0.01, 10 wrapper calls, starting at the interpolated input. |
| Wolfe | Same wrapper and gradient tolerance with Strong Wolfe line search. |
| Retry | Plain first. The inherited function retries the entire eligible batch from the interpolated inputs with Strong Wolfe if any returned displacement exceeds 25 or is nonfinite. |
| MLP | Plain from $x_t+t\,\mathrm{MLP}([x_t,t])$, using the checkpoint's own trained warm start. |
| MLP + Retry | MLP start for the first attempt with the same inherited whole-batch retry from the interpolated inputs. |
| Nesterov | Velocity tolerance 0.1, cap 300 updates per row, potential curvature lower bound zero for Gaussian, and the published sampled smoothness rule. |

The adapter calls the integrated [OFM inverse](../../ofmsrc/inverse.py) directly. L-BFGS retains the same default optimizer options and bypass below $10^{-5}$. Nesterov's Gaussian smoothness estimate takes twice the largest sampled potential Hessian eigenvalue with a floor of $10^{-6}$, using the first 15 batch inputs and origin with chunk size 128. It can change when the solve is regrouped and is not a certified smoothness upper bound. The adapter reproduces this small trainer-side calculation without importing the POSIX trainer. It performs no outer updates, training, or EMA. See [trainer settings](../../cc_experiments/train.py) and [production adapter](../../adaptive_experiments/production.py).

L-BFGS stops on batch-wide optimizer criteria. A per-row diagnostic gradient-component check is recorded separately from the returned-attempt cap. The production API does not expose the internal stopping reason. In retry arms, sum plain and Wolfe wrapper calls, closures and optimizer iterations. The L-BFGS closure count excludes its mandatory final residual evaluation and any post-run diagnostics. Nesterov logs active rounds, per-row updates, gradient calls, gradient samples and per-row certificate status. Exact one triggers the inherited Nesterov domain exception because the Gaussian lower bound vanishes. The separate exact-one group keeps that exception from masking earlier stress rows.

CUDA synchronizes before and after the production call, warm start, and smoothness probe. Solver time covers the production call and its mandatory final statistics. Warm-start and smoothness times are separate. Reference and additional diagnostic work are outside the timed call. Reference solver and reference diagnostic times are recorded once per row in the reference table. Candidate diagnostics have their own time in the batch table. Closure counts and Nesterov updates measure different work. The smoke uses cold, ordered calls and small batches, so runtime is descriptive.

## Reference accuracy and implicit-gradient fidelity

The independent CPU float64 solver runs once per checkpoint and sample in each precision run. Production coordinates and actual input values are promoted to CPU float64 for diagnostics. Reference coordinates are never recomputed for a second solver or layout. Each row reports the original OFM inverse objective, L² and infinity residuals, displacement and local interpolation Hessian spectrum. The conservative error bound is $\|r\|/(1-t)$ for $t<1$. Local eigenvalues and condition numbers are separate observations. Objective gap is the direct difference of finite-precision objectives and can be slightly negative due to rounding. Unaccepted references keep coordinates and status but have no authoritative solution, velocity, objective-gap, IHV, or gradient error. Failed production rows remain in the data.

The inherited OFM vector is $v=2(x_0-z)/(t+10^{-5})$. Its difference from the reference vector has norm $2\|z-z_{\rm ref}\|/(t+10^{-5})$. We use a linear solve $H_t w=v$ for the IHV at each respective coordinate. This computes the same mathematical product as the inherited dense inverse with different numerical algebra. The implicit-gradient proxy is $w^\top\nabla_z\Psi_\theta(z)$, with both $z$ and $w$ detached. A separate evaluation-mode model copy has parameter differentiation enabled, including the input-gradient graph. The frozen checkpoint supplies derivatives and stays unmodified. The sign is positive because $d z/d\theta=-tH_t^{-1}\partial_\theta\nabla_z\Psi$ and the loss derivative in $z$ has the opposite sign. The exact-derivative test uses a parameterized quadratic and accounts for the repository proxy's factor $(t+\epsilon)/t$ relative to the derivative of the squared stabilized velocity expression.

Per-sample results compare parameter-gradient vectors directly. Batch results compare **means of candidate and reference gradients on the same valid rows**, which matches inherited mean reduction when every row is valid. Partial coverage is labeled matched subset and cannot be read as full-batch fidelity. Absolute L² error remains available for finite vectors. Relative error is undefined if the reference norm is at most $10^{-14}$. Cosine is undefined if either norm is at most that threshold. These fields are blank with status and norms recorded where available. See [the diagnostics](../../adaptive_experiments/fidelity.py), [inherited OFM loss](../../ofmsrc/model_tools.py) and [reference validation](reference-solver-validation.md).

## Smoke results

Verified on `ofm_taran` at `c54e854` with Python 3.12.6 and PyTorch 2.12.1+cu126. All 28 automated tests passed, including the 22 existing regressions. The CPU float64 smoke passed pairing, coverage and provenance checks before the CUDA float32 smoke on the RTX 3050 Laptop GPU. Both runs recorded 160 sample rows, 110 production calls and 16 unique references. The input, checkpoint and source hashes in both run configurations matched the corresponding files.

| Output | CPU float64 | CUDA float32 |
|---|---|---|
| Samples | [CSV](../../adaptive_experiments/runs/frozen-smoke-cpu-b2ad67a387114eb9b12632007c537e45/samples.csv) | [CSV](../../adaptive_experiments/runs/frozen-smoke-cuda-1a7770fb2c304d5f91aa5eb8b019f0a0/samples.csv) |
| Work and batch gradients | [CSV](../../adaptive_experiments/runs/frozen-smoke-cpu-b2ad67a387114eb9b12632007c537e45/batches.csv) | [CSV](../../adaptive_experiments/runs/frozen-smoke-cuda-1a7770fb2c304d5f91aa5eb8b019f0a0/batches.csv) |
| Reference status and work | [CSV](../../adaptive_experiments/runs/frozen-smoke-cpu-b2ad67a387114eb9b12632007c537e45/references.csv) | [CSV](../../adaptive_experiments/runs/frozen-smoke-cuda-1a7770fb2c304d5f91aa5eb8b019f0a0/references.csv) |
| Config and exact inputs | [Config](../../adaptive_experiments/runs/frozen-smoke-cpu-b2ad67a387114eb9b12632007c537e45/config.json) · [Inputs](../../adaptive_experiments/runs/frozen-smoke-cpu-b2ad67a387114eb9b12632007c537e45/inputs.json) | [Config](../../adaptive_experiments/runs/frozen-smoke-cuda-1a7770fb2c304d5f91aa5eb8b019f0a0/config.json) · [Inputs](../../adaptive_experiments/runs/frozen-smoke-cuda-1a7770fb2c304d5f91aa5eb8b019f0a0/inputs.json) |

Each precision accepted six of six full-range references, seven of eight endpoint-stress references, and zero of two exact-one references. The Plain checkpoint near-one reference stagnated. Exact-one references were stationary without global bounds. All ordinary production coordinates and gradients were finite and scored. Nesterov rejected exact one on both checkpoints and layouts, as specified by the inherited solver. The four exception records per precision remain in the CSVs. Among nonexact stress rows, Nesterov reached its update cap on four CPU rows and eight CUDA rows. These counts include both layouts. No smoke batch triggered a displacement retry. Adapter tests verify retry dispatch and combined counters with a simulated retry. An actual retry outcome remains to be characterized on real inputs.

| Ordinary three-row cohort, CPU | Single-row solve totals and worst row error | Batched solve total and worst row error |
|---|---|---|
| Plain on Plain checkpoint | 23 closures, 0.00292 inverse L² | 12 closures, 0.0204 inverse L² |
| MLP + Retry on matching checkpoint | 18 closures, 0.00949 inverse L² | 10 closures, 0.00270 inverse L² |
| Nesterov on Plain checkpoint | 504 gradient samples, 0.0247 inverse L² | 504 gradient samples, 0.0247 inverse L² |

On the Plain CPU checkpoint, the batched plain L-BFGS relative outer-gradient error was 4.91% for the batch mean, with a 5.19% worst per-row value. On the MLP + Retry checkpoint, the corresponding MLP + Retry errors were 0.0320% and 0.343%. CUDA reproduced these examples to the reported precision. These observations show that grouping can change the work and error in either direction and that batch averages can conceal per-row discrepancies.

Summed production-call times were 178.1 s on CPU and 78.4 s on CUDA. Reference solves took 16.0 s and 16.7 s, while additional candidate diagnostics took 33.8 s and 32.3 s, respectively. Warm-start and Nesterov smoothness costs are separately recorded. These are single ordered runs at different precisions with endpoint cases and cold start effects. They support no throughput or speedup claim.

## Proposed full baseline, pending approval

Generate three independent held-out seeds with 64 full-range samples each. Compare single rows and fixed batches of 8 on both checkpoints and preserve a smaller endpoint cohort, for example four source-target pairs swept at fixed tail times and exact endpoints. Apply the same pairing, references, solver settings, and failure reporting. Start with the verified CPU float64 numerical configuration, then use the separate CUDA float32 comparison for deployment precision. For timing, define warmups and alternate method order on repeated paired batches. Profile references and diagnostics separately and assess memory before increasing batch size. Summarize medians, tails and matched gradient coverage by time and checkpoint. This proposal leaves adaptive policies, spike replay, FFHQ and training for separate approval.
