# CMPT 409 presentation handoff

## Question and motivation

How much inner optimization does Optimal Flow Matching (OFM) need for faithful outer parameter gradients, and when does spending extra work selectively improve the accuracy–cost trade-off? OFM solves a convex inverse for each interpolated training row. Uniform solver effort can waste work on easy rows while leaving hard rows inaccurate. Our results support a conditional benefit from selective allocation and preserve the cases where tighter fixed L-BFGS or inherited Retry performed better.

## Mathematics and methods

With xₜ=(1−t)x₀+tx₁, the inverse minimizes Qₜ(z)=tΨ(z)+(1−t)‖z‖²/2−xₜᵀz with residual rₜ(z)=(1−t)z+t∇Ψ(z)−xₜ. If Ψ is globally m-strongly convex, μₜ=(1−t)+tm bounds the inner Hessian from below. For μₜ>0, strong monotonicity gives inverse error at most ‖rₜ‖₂/μₜ and error in the implemented stabilized vector at most 2‖rₜ‖₂/[(t+10⁻⁵)μₜ]. These are exact-arithmetic bounds under the stated assumptions. The Gaussian guarantee uses m=0. The verified DenseICNN FFHQ reference uses explicit m=10⁻⁶. At t=0 the inverse is xₜ, and at exact one the Gaussian bound is unavailable. In a quadratic, equal scaling of all eigenvalues preserves condition number but changes inverse sensitivity. Outer-gradient fidelity depends on the inverse Hessian and mixed derivatives and is measured separately. [Mathematical foundations](mathematical-foundations.md)

The inherited implementation uses an ICNN potential, shared-batch L-BFGS and the detached implicit-gradient proxy. Teammates added Strong Wolfe, displacement-triggered whole-batch Retry, learned matching warm starts, Nesterov with a time-dependent velocity criterion, and the profiling and archived runs. Our AS-LBFGS implementation assesses the coordinates returned by L-BFGS with a fixed per-row L² residual threshold or the threshold implied by a stabilized-vector budget. It preserves accepted coordinates and refines unresolved rows in fresh Strong Wolfe subsets. The whole-batch control isolates allocation. Nesterov checks accuracy during its own accelerated updates. Inherited Retry restarts the whole batch from xₜ when displacement exceeds its safeguard. Realized work includes assessment and overshoot. [Design](selective-refinement-design.md) · [Inherited results](existing-results.md)

## Experimental design and measured findings

Use the analytical quadratics to explain scale and time, then show paired CUDA float32 frozen solves with independent CPU float64 references. The ordinary Gaussian evaluation used two checkpoints, three held-out seeds, layouts of 8 and 32, and 216 calls. Historical, endpoint, FFHQ and training results are separate cohorts. Reference-error summaries require accepted references. Deployment timings include solver decisions and exclude offline diagnostics. [Locked Gaussian protocol](gaussian-evaluation-protocol.md) · [Practical protocol](practical-validation-protocol.md)

| Finding | Exact source artifact |
|---|---|
| Inherited methods met the illustrative 1% aggregate gradient gate on 9/12 ordinary Gaussian batches. Tight fixed tolerance 1e−4 met 0.1% on all 12. | [Gaussian call and summary tables](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/summary.csv) |
| On Plain at batch 32, fixed selective used 30.875 versus 45 gradient-row evaluations per input row, at 0.151% versus 0.156% aggregate gradient error. Selective was faster on 38 of 72 matched allocation contrasts, with worse aggregate error in 25. | [Paired allocation data](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/paired-effects.csv) |
| On the historical 1,024-row Plain batch, scaled-budget selective refinement reduced the worst scored inverse error from v1's 3.087 to 0.000753. Inherited Retry reached 0.000558 with better gradient fidelity and less work. | [Historical call records](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/calls.csv) · [Per-row results](../../adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651/samples.csv) |
| Genuine 512-dimensional FFHQ had exactly two batches of two rows and four accepted references. Tight fixed was more accurate at less work than AS-LBFGS on seed 9701. On seed 9702, the capped baselines had 24.92% aggregate gradient error and AS-LBFGS reached 0.00395% at 426 instead of 402 gradient-row evaluations. One row remained policy-unresolved. | [FFHQ summary](../../adaptive_experiments/runs/practical-ffhq-157e75de5db84bca8726a2bfec7ad9a6/summary.csv) · [Reference records](../../adaptive_experiments/runs/practical-ffhq-157e75de5db84bca8726a2bfec7ad9a6/references.jsonl) |
| Inherited MLP + Retry was fastest in both 500-step continuations. Matched-step sliced W2 differences were small and matched-time rankings switched between seeds. Inherited led the common-time quality comparison in both 100-step early-training seeds. Zero spikes were detected under the specified rule. | [Continuation comparison](../../adaptive_experiments/runs/practical-training-017ceac605b24d17a106e41112642ad6/matched-summary.csv) · [Early-training comparison](../../adaptive_experiments/runs/practical-shared-init-0d8f0ea1a13c41dba5c11237d1e6f3c1/matched-summary.csv) |

## Figure order

These are byte-identical copies in the [presentation asset pack](presentation-assets/). The [source manifest](presentation-assets/source-manifest.csv) maps names to original files and checksums. Use PDF where provided. The four appendix plots are archived teammate work and provide baseline context.

| Asset | What to say and where to qualify it |
|---|---|
| [01 Residual and inverse error](presentation-assets/01-gaussian-residual-and-inverse-error.png) | Residual relates to inverse error, while absolute curvature controls sensitivity. These are frozen Gaussian samples. |
| [02 Errors by time](presentation-assets/02-gaussian-heldout-errors-by-time.png) | Inverse and gradient error vary across interpolation times. Thin regions of the sample do not establish a universal time rule. |
| [03 Gradient accuracy and work](presentation-assets/03-gaussian-heldout-gradient-accuracy-and-work.png) | Tight fixed L-BFGS is the strongest measured tight-accuracy Gaussian baseline. Use gradient-row evaluations as work, with latency reported separately. |
| [04 Selective and whole-batch allocation](presentation-assets/04-selective-and-whole-batch-allocation.png) | Savings depend on unresolved fraction and the paired comparison. A work saving need not reduce latency. |
| [05 Historical recovery](presentation-assets/05-historical-plain-spike-recovery.png) | Scaled-budget selective improves v1 on a recorded failure and inherited Retry remains stronger here. Gradient fidelity covers only eight scored rows. |
| [06 Genuine FFHQ](presentation-assets/06-ffhq-latent-accuracy-and-cost.png) | One batch favors tight fixed and the capped batch benefits from refinement. There are two two-row batches and one unresolved row in the difficult batch. |
| [07 Continuation loss](presentation-assets/07-gaussian-continuation-training-loss.png) | Show training effort versus steps and elapsed time. The archived figure uses a trailing mean and raw losses remain available. Two seeds cannot establish a stability benefit. |
| [08 Continuation transport](presentation-assets/08-gaussian-continuation-transport-quality.png) | Use actual scheduled sliced W2 observations and the shared elapsed budget. Different seeds favored different arms at matched time. |

## Closing and references

Define sufficient work by a chosen aggregate gradient target, row-tail accuracy and failure coverage. The evidence favors tight fixed L-BFGS for typical Gaussian accuracy, inherited Retry as a historical safety baseline, and additional study of selective refinement for rare capped solves. Neither the two FFHQ batches nor the short Gaussian runs establish general improvements in runtime, transport, convergence or stability. A follow-up should preregister a transport threshold, sample more capped cases and training seeds, and compare time to quality with charged assessment and refinement overhead. [Final synthesis](final-research-summary.md) · [Practical results](practical-validation-results.md)

- Kornilov et al. (2024), *Optimal Flow Matching: Learning Straight Trajectories in Just One Step*, especially §3.1 Eq. (15) and §3.2 Eq. (17). [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/file/bc8f76d9caadd48f77025b1c889d2e2d-Paper-Conference.pdf)
- Boyd and Vandenberghe, *Convex Optimization*, §§3.1.3–3.1.4 and 9.1.2, for curvature and numerical optimization background. [Textbook](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)
