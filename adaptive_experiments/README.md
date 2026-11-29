# OFM inverse experiments

## Run the frozen Gaussian baseline

The CUDA feasibility pilot runs one seed and the complete endpoint cohort. Use its timing and peak memory before launching the full three-seed CUDA and smaller CPU correctness designs. The runner uses one shared budget of at most 1,800 seconds. It writes inputs and configuration before solving and flushes observed records to `progress.jsonl`, including if interrupted.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_adaptive_*.py' -v
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_baseline --profile pilot --budget-seconds 480
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_baseline --profile baseline --budget-seconds 1800
# Following completion, set $run to the new frozen-baseline-* directory printed by the runner.
.\.venv\Scripts\python.exe -B -m adaptive_experiments.analyze_baseline $run
.\.venv\Scripts\python.exe -B -m adaptive_experiments.plot_baseline $run
```

The analysis creates per-device summary CSVs, and plotting creates a separate figure directory. The two commands refuse to overwrite their outputs. See the [baseline research report](../docs/research/frozen-baseline-results.md) for controls, reported findings and limitations.

## Run the paired frozen-model smoke

This smoke uses the two published Gaussian checkpoints and their applicable production solver arms. References and outer-gradient diagnostics use CPU float64. Run the CPU check first, then the separate CUDA float32 check.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_adaptive_*.py' -v
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_frozen --device cpu
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_frozen --device cuda
```

Each invocation creates a fresh `frozen-smoke-*` directory with `config.json`, `inputs.json`, `references.csv`, `samples.csv`, and `batches.csv`. See [paired frozen-model comparisons](../docs/research/frozen-comparison-framework.md) for the precise controls, metrics and proposed larger baseline.

## Validate the independent reference solver

Run the CPU float64 smoke validation on the published Plain and MLP + Retry checkpoints. It uses protected loading and checks a small full-range cohort and a separate endpoint cohort. The command writes configuration, exact inputs, per-attempt metrics, and step traces to a fresh `reference-*` directory under `adaptive_experiments/runs/`.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_adaptive_*.py' -v
.\.venv\Scripts\python.exe -B -m adaptive_experiments.validate_reference
```

See [reference solver validation](../docs/research/reference-solver-validation.md) for the numerical acceptance criteria and results.

## Validate published Gaussian checkpoints

The protected loader reconstructs the frozen Gaussian ICNN and its matching amortizer when present. It loads onto CPU with `weights_only=True` before moving to the requested device and dtype. Input-coordinate differentiation remains enabled. The CLI reports hashes, run configuration, and local derivative checks without running inverse optimization.

```powershell
$paths = @(Get-ChildItem cc_experiments/results/*/seed_42/model.pt | ForEach-Object { $_.FullName })
.\.venv\Scripts\python.exe -B -m adaptive_experiments.checkpoints --device cpu --dtype float64 @paths
$pair = @('cc_experiments/results/plain/seed_42/model.pt', 'cc_experiments/results/mlp-retry/seed_42/model.pt')
.\.venv\Scripts\python.exe -B -m adaptive_experiments.checkpoints --device cuda --dtype float64 @pair
.\.venv\Scripts\python.exe -B -m adaptive_experiments.checkpoints --device cuda --dtype float32 @pair
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_adaptive_*.py' -v
```

See the [checkpoint validation report](../docs/research/published-checkpoint-validation.md) for results and limits.

## Run the quadratic experiments

Run from the repository root in PowerShell with the approved environment.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_adaptive_quadratic.py -v
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_quadratic --preset smoke
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_quadratic --preset baseline
.\.venv\Scripts\python.exe -B -m adaptive_experiments.plot_quadratic <run-directory>
```

Each run allocates a fresh directory under `adaptive_experiments/runs/` and writes `config.json` and `measurements.csv`. The plotting CLI creates `quadratic.png` in that directory and protects any existing plot. Use `--output-root` for a separate location and `--diagonal` for unrotated eigenspaces. Both presets use CPU float64. The baseline has 2,160 main rows and 108 rows in the separate scale comparison. The six-panel plot uses the main cohort. Zero and missing values remain in the CSV and are omitted where log axes require positive finite values.

## Design and solver controls

Use `adaptive_experiments.output.create_run_directory` for persistent output in future runners. It reserves a fresh UUID-named directory with atomic `Path.mkdir(exist_ok=False)` and the default permission mode, so the output root's Windows ACL can propagate. Temporary directories remain appropriate for private scratch data.

The potential is ½zᵀAz. Eigenvalues are geometrically spaced with the specified minimum and condition number. Orthogonal rotation is seeded. The matrix is positive definite in the main sweep, and the tests also cover a singular positive-semidefinite potential. The unit-norm Gaussian right-hand side is seeded and fixed across times, scales, conditioning and solver arms at each dimension and seed. This isolates the role of the interpolation Hessian at fixed xₜ. There is no outer training or data coupling experiment. Both methods start at xₜ.

The experiment uses `ofmsrc.inverse.ofm_inverse` with one row per optimization. The baseline therefore shares PyTorch optimizer state, objective scaling, closure, wrapper loop and stopping behavior with the inherited solver. One row avoids cross-sample coupling and still uses the maximum absolute component of the gradient as the requested optimizer criterion. The wrapper cap is 10. Each call uses PyTorch settings of up to 20 iterations, evaluation budget 25, learning rate 1, history 100, and change tolerance 1e-9. Plain uses no line search. Strong Wolfe can perform extra closure evaluations inside its line search. The sweep uses per-wrapper residual tracing for both arms and alternates their order across seed and tolerance.

The inherited solver normally bypasses t below 1e-5 and returns xₜ. The experiment handles exact t=0 analytically with zero optimizer work and sets the inherited bypass threshold to zero for other times. No positive time below the inherited bypass threshold occurs in the sweep. Exact t=1 is excluded, where the general 1−t bound vanishes.

## Interpreting the CSV

- `gradient_tolerance` is a requested componentwise tolerance. `residual_inf` and `residual_l2` are separately recomputed at the returned point. `converged` means the reported infinity norm meets the requested tolerance. Wrapper termination is recorded separately. The optimizer's internal exit criterion is not exposed. `no_optimizer_iteration_advance` is observed from traced counters. `wrapper_cap` records exhaustion of the wrapper calls. `terminal_residual_flat` records exact equality of the last three traced max-component residuals. Equality alone says nothing about whether that residual was acceptable.
- `wrapper_calls`, `optimizer_iterations`, and `closure_evaluations` are distinct. Trace diagnostics evaluate gradients at initialization and after each wrapper call. The inherited routine also recomputes the returned residual once. These gradient evaluations are recorded separately. `wall_seconds` includes tracing and dispatch. `loop_seconds_excluding_trace` is the inherited loop timer with diagnostic time subtracted. It excludes setup and final reporting. Neither timer covers problem construction, reference solve, or output writing. Two warmup calls precede the timed rows.
- For t > 0 the reference is the float64 result of `torch.linalg.solve(H_t, Xt)`. Its recomputed residual is logged. Solution error and the quadratic-form objective gap are relative to this numerical reference. The quadratic form avoids cancellation from subtracting nearly equal objective values and equals exact suboptimality when evaluated at the mathematical minimizer. At t=0 the reference is xₜ directly.
- The exact-arithmetic error bounds are the residual L² norm divided by the measured minimum curvature or the guaranteed 1−t. The CSV evaluates these quantities in float64 and reports the reference residual to help interpret rounding. The stabilized velocity-expression discrepancy is coordinate error divided by t+1e-5. The repository's factor-of-two version is `ofm_v_error`.
- `tolerance_miss` retains finite returns outside the requested tolerance, including flat residuals and budget exhaustion. `failed` retains nonfinite returns or solver exceptions. An unavailable measurement is blank. Timing and accuracy plots include finite tolerance misses.

## Historical Gaussian spike replay

From the repository root with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -B -m adaptive_experiments.spike_replay --pilot
.\.venv\Scripts\python.exe -B -m adaptive_experiments.spike_replay --budget-seconds 1450
.\.venv\Scripts\python.exe -B -m adaptive_experiments.plot_spike adaptive_experiments/runs/<new-spike-replay-directory>
```

The replay writes each completed call into a fresh run directory. Full production solves retain the archived 1,024-row layout. Reference and gradient diagnostics are limited to the recorded subset.

## Accuracy-aware selective refinement smoke

Run from the repository root with the existing environment. Outputs go to a fresh run directory.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_adaptive_*.py"
.\.venv\Scripts\python.exe -B -m adaptive_experiments.run_selective --profile both
.\.venv\Scripts\python.exe -B -m adaptive_experiments.plot_selective adaptive_experiments/runs/<selective-smoke-directory>
```

See [selective refinement validation](../docs/research/selective-refinement-validation.md) for the threshold, budget, and measurement definitions.

## Gaussian accuracy–cost evaluation

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_adaptive_*.py"
.\.venv\Scripts\python.exe -B -m adaptive_experiments.gaussian_evaluation
.\.venv\Scripts\python.exe -B -m adaptive_experiments.analyze_gaussian adaptive_experiments/runs/<gaussian-evaluation-directory>
```

The runner verifies published checkpoint hashes, appends completed measurements, and freezes development selections before drawing held-out samples. See the [locked protocol](../docs/research/gaussian-evaluation-protocol.md).

If the paired core evaluation finishes with enough remaining budget, the separate 128-row diagnostic uses a disjoint scaling seed and four locked arms.

```powershell
.\.venv\Scripts\python.exe -B -m adaptive_experiments.gaussian_scaling adaptive_experiments/runs/<gaussian-evaluation-directory>
```

## Final practical validation

```powershell
.\.venv\Scripts\python.exe -B -m adaptive_experiments.practical_training
.\.venv\Scripts\python.exe -B -m adaptive_experiments.analyze_practical adaptive_experiments/runs/<practical-training-directory>
.\.venv\Scripts\python.exe -B -m adaptive_experiments.ffhq_feasibility
```

Training uses fresh optimizers on a shared protected Gaussian checkpoint and retains the pilot prefix. The FFHQ feasibility command verifies the published checkpoint and uses constructed numerical test points only. See the [protocol](../docs/research/practical-validation-protocol.md).

The matching FFHQ arrays are the two NumPy files listed in the teammate's dataset module. The feasibility and paired checks require no image or rendering assets. After acquiring the listed arrays into the ignored cache, run:

```powershell
.\.venv\Scripts\python.exe -B -m adaptive_experiments.practical_ffhq --cache .cache/ofm-ffhq --training-run adaptive_experiments/runs/<practical-training-directory>
.\.venv\Scripts\python.exe -B -m adaptive_experiments.analyze_ffhq adaptive_experiments/runs/<practical-ffhq-directory>
.\.venv\Scripts\python.exe -B -m adaptive_experiments.practical_shared_init adaptive_experiments/runs/<practical-training-directory> adaptive_experiments/runs/<practical-ffhq-directory>
```

Use the same analysis command for the completed shared-initialization run, with that run directory as the argument. The [presentation handoff](../docs/research/presentation-handoff.md) indexes archived results and portable figure copies.
