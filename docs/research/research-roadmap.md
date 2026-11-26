# Milestone 2 roadmap

**Status.** Milestone 1 is documentation only. The directory and interfaces below are proposals pending approval. Use `ofm_taran` at the verified experiment baseline `0b9e199`.

## Proposed structure

| Component under `adaptive_experiments/` | Responsibility |
|---|---|
| `run_frozen.py` | Validate config, load trusted checkpoint into a frozen model, generate or replay a batch manifest, run paired methods, and write metrics. Provide an analytic CPU smoke mode without checkpoints. |
| `reference.py` | A common interface accepting model, `Xt`, `t`, and a reference config. Return detached coordinates, residuals, coordinate and velocity bounds, work counts, and per-row status. Use analytic quadratics and an adapter to existing damped Newton where supported. |
| `baselines.py` | Build `TorchlbfgsInvParams` and invoke `ofm_inverse`. Reuse initial guesses, retry behavior, and counters. Keep method selection separate from data generation. |
| `metrics.py`, `plot_results.py` | Compute paired metrics and failure summaries. Plot error/work tradeoffs, time-binned error and spectra, plus tails and convergence failures. Plot from saved files without importing a trainer. |
| `configs/`, `tests/` | Versioned JSON configs with standard-library parsing and explicit CLI overrides. Small tests for mathematical identities, exact/approximate gradients, metrics, configuration, portability and outputs. |

Reuse `ofmsrc.inverse`, the existing ICNN classes, and `ofmsrc.ihv` through public interfaces where feasible. `cc_experiments.diagnose.refine` is coupled to POSIX through its top-level trainer import. On Linux, use a narrow lazy adapter and validate its output. For native Windows, use analytic references first and consider a small platform-neutral reference implementation only when the Linux adapter cannot serve the approved workload. Cross-check identical inputs against the teammate routine. Avoid importing or copying the entire trainer. Outer-gradient measurement can use a small experimental proxy adapter for already-solved coordinates, verified against `ofm_loss` with the same inverse. Keep benchmark and teammate files untouched.

Use `adaptive_experiments/runs/<study>/<checkpoint-id>/<seed>/<run-id>/` as a provisional output convention. Each unique run holds `config.json`, `manifest.json` with git and dependency metadata, checkpoint and batch hashes, paired input/reference identifiers, `samples.csv`, `batches.csv`, `attempts.csv`, `summary.csv`, and figures. Store reusable tensor inputs and references in a documented numeric artifact format. Join by checkpoint, manifest, batch, row, method and attempt IDs. Preserve failure rows and represent unavailable numbers explicitly. Keep generated outputs and source configs distinct.

## Implementation sequence and gates

1. **Verify access and portability.** Confirm the interpreter and approved dependency setup, checkpoint provenance, and acceptable error budgets. Implement minimal config validation and a CPU analytic smoke entry point. Confirm Windows imports and capture an environment manifest.
2. **Validate the reference and model loader.** Start with diagonal and rotated convex quadratics with analytic solutions, including a semidefinite potential for times below one. Test zero and near-endpoint time, dimension one, singleton batches, residual bounds, eigenvalues, freeze semantics and reference failure status. Check an implicit gradient with centered finite differences of the ideal loss using `delta=0`. Separately verify the repository proxy with its epsilon convention. Load one tracked toy endpoint strictly and confirm unchanged model/ActNorm state. Verify the reference on matched frozen inputs before computing rankings.
3. **Wire baseline comparisons.** Run a tiny paired smoke comparison of plain, Wolfe, and retry through existing APIs. Verify metric rows, exact pairing, returned residuals, work accounting across retries, deterministic input manifests, and output isolation. Add amortized arms only once matched amortizer state is available or a separately approved training plan specifies how to obtain it.
4. **Produce the frozen baseline report.** Include full-range and stratified cohorts, common budgets, synchronized timing, reference validity, failure rates, and gradients by time bin. Expand to available early/middle/final checkpoints and secondary dimensions only after the 2D pipeline passes. Quantify whether reference uncertainty is small enough to evaluate each error target.
5. **Prototype adaptive policies behind a separate method interface after the baseline passes.** Begin with constant residual, `1-t` and `(1-t)(t+delta)` policies with matched grouping. Add local curvature policies after measuring estimate cost and calibration. Validate on held-out batches and evaluate accuracy/work curves before proposing changes to training. Any training integration or full training sweep needs separate approval.

## Questions for teammates

1. Can you share trusted early, middle and late live-model checkpoints and their architecture, commit, seed, iteration and software metadata? Which checkpoint variants correspond to the published profiles?
2. Can you share matched amortizer weights, scheduler and GPU logs, and raw spike captures? Why did the Compute Canada cap-1000 run stop?
3. Which PyTorch/CUDA versions and timing settings were used? Is the cluster environment still available for Milestone 2?
4. Have any adaptive tolerance or conditioning comparisons been performed outside these refs? What velocity error, outer-gradient error, failure rate, transport degradation and compute budget should define a successful result?
5. Which Mix3-to-Mix10 checkpoint versions and target dimensions should we use for the known-map extension?
