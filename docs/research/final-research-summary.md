# How much inner optimization is enough in Optimal Flow Matching?

## Research question

OFM repeatedly inverts a convex interpolation potential during training. This project asks how much of that inner work is necessary for faithful outer parameter gradients, and whether a time-dependent residual check and selective extra work improve the accuracy–cost trade-off. The experiments examine analytical quadratics, frozen Gaussian checkpoints, actual Gaussian training failures, genuine higher-dimensional FFHQ latent inputs, and paired Gaussian training runs.

## Mathematical guarantees

For a potential Ψ and interpolation input xₜ, the inverse minimizes

```text
Qₜ(z) = t Ψ(z) + (1−t) ‖z‖²/2 − xₜᵀz
rₜ(z) = (1−t)z + t ∇Ψ(z) − xₜ
Hₜ(z) = (1−t)I + t ∇²Ψ(z).
```

For an m-strongly convex potential, Hₜ is bounded below by μₜI with μₜ=(1−t)+tm. Strong monotonicity and Cauchy–Schwarz give ‖z−z*‖₂ ≤ ‖rₜ(z)‖₂/μₜ when μₜ>0. The inherited stabilized vector is 2(x₀−z)/(t+10⁻⁵), so the corresponding vector error bound is 2‖rₜ(z)‖₂/[(t+10⁻⁵)μₜ]. At t=0 the analytical inverse is xₜ. At t=1 a merely convex potential supplies no positive global lower bound. The verified FFHQ model has an explicit m=1e−6 term. Local Hessian estimates measure observed curvature and do not certify global curvature.

For a quadratic, z−z*=Hₜ⁻¹rₜ. Rescaling every eigenvalue by the same positive factor leaves the condition number unchanged and changes the norm of Hₜ⁻¹ inversely. A condition number near one can be compatible with large inverse sensitivity when all eigenvalues are small. Time scales the contribution of potential curvature and the residual-to-vector conversion, while realized sensitivity can depend on the specific potential and direction. The outer parameter-gradient also involves Hₜ⁻¹ and mixed input–parameter derivatives. The vector bound supplies no outer-gradient guarantee. Numerical reference errors and finite-precision residuals are measured with explicit statuses. See [mathematical foundations](mathematical-foundations.md) and [quadratic baseline](quadratic-baseline.md).

## Method and controls

The inherited Gaussian baselines include shared-batch L-BFGS, Strong Wolfe, displacement-based whole-batch Retry, matched amortized initialization, and Nesterov with a time-dependent stabilized-vector assessment. A large displacement may be a legitimate distant inverse. A shared L-BFGS gradient maximum can leave rows with different accuracy, while the learned initialization addresses start quality rather than stopping quality.

AS-LBFGS keeps the same first pass and assesses each returned row using either a fixed L² stationarity threshold or the threshold implied by a chosen stabilized-vector error budget. Accepted rows are preserved, and unresolved rows receive bounded Strong Wolfe refinement in a fresh reduced batch. A whole-batch control isolates allocation. The implementation counts realized derivative work, includes policy overhead in end-to-end time, and retains rejects, unresolved rows and budget overshoot. Independent CPU float64 references are used only for evaluation. See [algorithm design](selective-refinement-design.md), [improvements](selective-refinement-improvements.md), and [locked Gaussian protocol](gaussian-evaluation-protocol.md).

## Empirical findings

- **Gaussian accuracy and work.** The inherited first pass met the illustrative 1% aggregate gradient gate on 9 of 12 ordinary held-out batches. At tighter accuracy, fixed optimizer tolerance 1e−4 met 0.1% on all 12 and was the strongest measured practical Gaussian baseline. Low residual did not guarantee the illustrative row-gradient gate, especially on MLP + Retry at smaller times. Fixed and time-scaled selective settings had some useful intermediate operating points, but neither dominated fixed L-BFGS. An inexpensive first pass did not reliably reduce realized work.
- **Allocation and historical stress.** Selective refinement saved about 31% work on Plain batch 32 against its matched whole-batch fixed rule at very similar aggregate gradient error. Timing benefited in only 38 of 72 paired contrasts overall. Moderate initially unresolved fractions gave the largest median savings among the observed fraction bands. Historical Plain and MLP failures had extreme inverse errors despite condition numbers near one. On the 1,024-row Plain spike, the scaled-budget current-candidate refinement recovered most of v1's error, yet inherited Retry retained better gradient fidelity and lower work. The archived Retry spike also contained a legitimate displacement of about 229 with coordinate error about 0.0144.
- **Genuine FFHQ transfer.** Tight fixed won the gradient–work comparison on one two-row batch. In the other, both first-pass L-BFGS settings reached their cap and returned the same answer. Selective refinement reduced relative aggregate gradient error from 24.92% to 0.00395% with six percent additional gradient-row work. The evaluation contains exactly two batches of two rows each, with four accepted reference gradients. One row remained unresolved under the policy in the difficult capped batch. The two batches show that a failed capped first pass can benefit from refinement and are too few for a general ranking.
- **Gaussian training transfer.** Across two 500-step paired continuations, inherited MLP + Retry was fastest. AS-LBFGS was faster than tight fixed but slower than inherited. Matched-step quality differences were small within each seed. Matched-time ranking switched across seeds. All six runs had finite updates and no spikes under the specified rolling rule. Fewer residual misses did not show a stability or transport advantage.

## Sufficient computation and future work

Use the earliest measured operating point that meets a chosen aggregate target, a row-tail requirement, and acceptable failure coverage at the relevant checkpoint and batch layout. Additional refinement has diminishing practical value once these requirements are met. Absolute curvature and time can explain inverse sensitivity, but measuring outer-gradient fidelity is required to judge outer accuracy. Larger, preregistered evaluation is needed to identify task-specific training targets, transport reliability, and time to a predefined quality threshold. Protect nested-solver comparisons against caps, tail failures and canceling row gradients. The current findings justify retaining tighter fixed L-BFGS as an ordinary accuracy baseline and inherited Retry as a historical safety baseline. They also motivate an investigation of selective computation for rare capped solves and intermediate failure fractions, without promoting any fixed numerical threshold to a universal rule.

Limitations include two Gaussian checkpoint identities, three held-out frozen seeds, one full-size historical event, four FFHQ inverses, and two short Gaussian continuation seeds. The Windows experiments use fresh optimizer states and a reduced batch relative to archived training. The practical timings do not include offline reference diagnostics, and device-specific launch effects remain visible in small FFHQ batches. No FFHQ training was performed. See [Gaussian results](gaussian-evaluation-results.md) and [practical results](practical-validation-results.md).

## Presentation figure index

| Figure | Evidence and interpretation |
|---|---|
| [Gaussian residual versus inverse error](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/figures/residual-vs-inverse.png) | Frozen paired residual and inverse errors motivate measuring curvature and actual error separately. |
| [Held-out error versus interpolation time](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/heldout-error-time.png) | Shows how inverse and row-gradient errors vary with time under the tested settings. |
| [Held-out aggregate gradient error versus work](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/heldout-work_per_row.png) | Shows the Gaussian fixed-tolerance frontier and where refinement trades work for accuracy. |
| [Allocation and extra work](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/allocation-and-additional-work.png) | Pairs selective and whole-batch work with first-pass unresolved fraction and plots extra work versus observed improvement. |
| [Historical failure recovery](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/historical-recovery.png) | Separates full-batch residual from gradient fidelity on accepted-reference rows. |
| [Genuine FFHQ accuracy versus cost](../../adaptive_experiments/runs/practical-ffhq-157e75de5db84bca8726a2bfec7ad9a6/figures/ffhq-accuracy-cost.png) | Shows a batch favoring tight fixed and a capped batch benefiting from selective refinement. |
| [Gaussian continuation loss](../../adaptive_experiments/runs/practical-training-017ceac605b24d17a106e41112642ad6/figures/gaussian-training-loss.png) | Measured loss as a function of iteration and time, with a trailing mean shown and raw samples retained. |
| [Gaussian continuation transport quality](../../adaptive_experiments/runs/practical-training-017ceac605b24d17a106e41112642ad6/figures/gaussian-transport-quality.png) | Held-out sliced W2 at actual observations, with seed-dependent matched-time outcomes. |

The Gaussian [held-out runtime plot](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/figures/heldout-runtime.png) and [frozen residual versus row gradient plot](../../adaptive_experiments/runs/frozen-baseline-4d47815189894fb0916dbbd1a4e6cfa7/figures/residual-vs-gradient.png) support the runtime and residual discussion. Practical figures are provided in PNG and PDF.

The separate shared-initialization check reached nearly identical step-100 transport quality within both seeds. Inherited MLP + Retry had the best observed quality at the common time in both early-training seeds. This strengthens the negative training conclusion for the tested Gaussian configurations. It leaves open whether careful selective refinement can improve training under workloads with more capped or unreliable first passes.
