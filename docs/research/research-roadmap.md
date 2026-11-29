# Research roadmap after the Compute Canada integration

Milestone 2.2b preserves the completed quadratic work at `116d68fbe59f1c0e290bb0e136b236209251f5be`, referenced by `ofm_taran` and `archive/ofm-quadratic-baseline`. The review branch `ofm_taran-cc-integration` merged teammate revision `d46fd4d4a1844a75474a87dd40d7fe9a0a135391` in merge commit `717f233d19a8c2f78e113c42edba4f5960a399b1`. The historical [quadratic report](quadratic-baseline.md) and [baseline config](../../adaptive_experiments/runs/baseline-yu4m1zxy/config.json) remain as recorded. New work and advancement of `ofm_taran` require approval.

## What the teammate already implemented

The Nesterov inverse uses per-row momentum and step size based on interpolation curvature. It tests the returned iterate against a quotient-velocity bound. With μₜ = 1−t+tmΨ, the row stops when the Euclidean residual is at most 0.1tμₜ by default. The trainer estimates smoothness from a small Hessian probe near the current batch. That estimate controls acceleration and can miss curvature along the trajectory. The residual-based stopping criterion relies on the strong-convexity lower bound. The trainer records gradient calls, gradient samples, certification coverage and probe cost. See [the solver](../../ofmsrc/inverse.py), [the trainer](../../cc_experiments/train.py), and [published results and captures](existing-results.md).

## Proposed contribution

**Can accuracy-aware L-BFGS refinement reduce work at a fixed outer-gradient error and failure budget?** Compare with inherited plain, Wolfe, Retry, and MLP + Retry and with the teammate’s Nesterov. The teammate has already tested a time-dependent velocity criterion. The proposed work studies how to allocate and verify accuracy in L-BFGS refinement and how inverse error propagates into the OFM parameter gradient.

1. **Build a protected frozen-model baseline after approval.** Start with the published Gaussian MLP + Retry model and its matching amortizer. Repeat with a plain-trained Gaussian model. Use strict CPU weights-only loading and stable checkpoint and input hashes. The exports eliminate the need to retrain an amortizer. Preserve one full-range cohort and a separate endpoint stress cohort. Match initialization within the relevant arms and hold grouping fixed before testing batching changes.
2. **Measure reference quality and gradient fidelity.** Adapt the established float64 damped Newton approach with an independent accuracy check. Preserve unresolved references. Report per-row residual, coordinate and stabilized velocity error, time and curvature bins, failures, and proxy-gradient absolute/relative L² error and cosine under the same masks and precision convention. Count L-BFGS wrapper calls, optimizer iterations and closures separately from Nesterov gradient calls and samples. Charge retries, curvature probes and amortizer evaluation to elapsed work.
3. **Replay the three Gaussian captures.** Compare exact saved batches with ordinary full-range draws. The plain and MLP events stress large residuals. The Retry event tests whether a small residual implies small reference error for that batch. Use the archived Newton mathematics and diagnostics without invoking unrestricted checkpoint loading or the POSIX trainer. Preserve the original capture tensors.
4. **Assess a small FFHQ latent extension if approved.** Start with offline frozen Wolfe, Retry and MLP + Retry states, and the historical Nesterov failure if a protected portable export is available. Keep 512D Hessians chunked. Full training and ALAE rendering are outside the initial comparison.
5. **Prototype a refinement policy only after the fixed baseline passes.** Choose velocity and outer-gradient accuracy targets and failure thresholds before benchmarking. Hold the full-range time sampling distribution fixed. Compare matched work budgets and accuracy targets on held-out batches. Reserve transport-quality conclusions for a separately approved evaluation.

## Solver provenance and integration checks

The baseline records pre-integration commit `0482ed8` and original `ofmsrc/inverse.py` SHA256 `e016be3eae4ee794cf8a6b2a200530ff1ebd9194a979204418f959da8ceca3de`. After integration the Windows working-tree solver SHA256 is `abdea1fac20dbb882083b315523a2e1c1c95ad9894a96c63c65ef657b65d8978`. The teammate adds the Nesterov dispatch path and the L-BFGS implementation is unchanged. All six historical artifacts matched their prior SHA256 in the working tree, archive commit and merge. The historical config retains its original source hash for the runner before the output ACL fix.

Post-merge verification passed all eight adaptive experiment tests, `pip check`, and the core OFM and Nesterov imports under repository-local Python 3.12.6 and PyTorch 2.12.1+cu126. CUDA detected the RTX 3050 Laptop GPU. The teammate trainer and diagnostics retain POSIX dependencies. ALAE rendering requires `yacs`, which is absent locally. The shipped visualization and diagnostic entry points call unrestricted loaders. Future frozen runners need a separate protected entry point. See [environment verification](environment-verification.md).

## Questions for teammates

- What scheduler exits ended Gaussian Nesterov and the two cap-1,000 runs? Can we record exact PyTorch/CUDA versions, hardware and asset hashes?
- Can you share matched intermediate ICNN/amortizer checkpoints and a Windows-portable tensor-and-primitive export of the historical FFHQ Nesterov capture?
- Was the nonfinite FFHQ event diagnosed beyond capture? Are smoothness measurements along its failed iterates available?
- What error and failure budgets and downstream transport metrics should define success? Which secondary task can the group support with matched seeds and compute?

## Consolidated Gaussian evaluation

The [evaluation protocol](gaussian-evaluation-protocol.md) separates threshold and budget development from untouched held-out draws, with explicit endpoint and failure-selected cohorts. The [results report](gaussian-evaluation-results.md) compares selective allocation with tighter fixed tolerance and whole-batch controls. Any training or higher-dimensional validation is a separate experiment.

## Practical validation

The [practical protocol](practical-validation-protocol.md) locks the Gaussian continuation arms using development data. See [practical results](practical-validation-results.md) for measured transfer and available latent-data coverage, and the [final synthesis](final-research-summary.md) for report and presentation figures.
