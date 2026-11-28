# Milestone 2.2 quadratic baseline

## Evidence and verification

The baseline ran on `ofm_taran` at Git commit `0482ed8` with the new experiment files in the working tree. The run config records source hashes, software, CPU float64, one intra-op and one inter-op thread, seeds 42–44, rotated eigenspaces and optimizer settings. The two live checkpoint hashes matched the Milestone 2.1 inventory from the previous audit. This milestone used analytical problems without opening model checkpoints. See [environment verification](environment-verification.md) and the [experiment README](../../adaptive_experiments/README.md).

- The seven automated tests passed, including objective, autograd gradient and Hessian, exact diagonal solution, strong convexity and residual bounds, deterministic rotations, endpoint handling, metric behavior, and independently instrumented L-BFGS work counts.
- The [smoke CSV](../../adaptive_experiments/runs/smoke-ohfh_k89/measurements.csv) contains 24 passing returns. Time-zero cases used zero solver work, and numerical references and bounds passed checks.
- The [baseline CSV](../../adaptive_experiments/runs/baseline-yu4m1zxy/measurements.csv), [configuration](../../adaptive_experiments/runs/baseline-yu4m1zxy/config.json), and [six-panel figure](../../adaptive_experiments/runs/baseline-yu4m1zxy/quadratic.png) cover 2,160 main and 108 scale rows, each with a matched solver counterpart. All returns were finite. The largest reference residual was 8.01e-14. The largest observed amount by which a measured coordinate error exceeded its computed spectral bound was 1.49e-14, consistent with rounding and the finite-precision reference. A check with an absolute numerical margin of 1e-10 passed for every row. Summed measured solver-call wall time was 56.6 seconds, including tracing and excluding reference construction.

## Theory and observations

For fixed potential spectrum, interpolation eigenvalues are 1−t+tλᵢ(A). If the spectrum has distinct extremes, conditioning increases from 1 towards κ(A). When the potential is isotropic, conditioning stays 1. Even with κ(Hₜ)=1, its absolute curvature can vary. The exact-arithmetic sensitivity to residuals is bounded by 1/λₘᵢₙ(Hₜ), with the strongest amplification aligned with the minimum eigenvector. A componentwise solver tolerance only gives a bound on the Euclidean residual via the factor √d.

At κ(A)=1,000 and minimum potential curvature 0.01, observed κ(Hₜ) was **1.10** at t=0.01, **10.89** at t=0.5 and **909.10** at t=0.999. At requested tolerance 1e-4, pooling both solvers and all main cases at each time, median coordinate error was **8.60e-5**, **2.04e-5**, and **3.15e-4** at those times. The worst error at t=0.999 was **0.0112**. Error did not grow monotonically across the grid. Residual size and direction, curvature, and early termination all matter.

In the absolute-scale cohort at t=0.999 with κ(A)=100 and tolerance 1e-4, both arms met the requested tolerance. Increasing the minimum potential curvature raised the minimum interpolation curvature and reduced coordinate error, even as interpolation conditioning worsened.

| Minimum potential curvature | Minimum interpolation eigenvalue | κ(Hₜ) | Median coordinate error across both arms |
|---:|---:|---:|---:|
| 0.001 | 0.001999 | 50.48 | 5.73e-3 |
| 0.01 | 0.01099 | 90.99 | 4.97e-4 |
| 0.1 | 0.1009 | 99.02 | 6.30e-5 |

## Fixed tolerances and paired solver results

All tolerance misses occurred at 1e-6. In the positive-time main cohort at that tolerance, plain met it in **166/324** rows and Strong Wolfe in **173/324**. Across both cohorts, all **349** misses exhausted the ten-call wrapper cap and had identical last three traced max-component residuals. The flat residuals provide evidence of stagnation at wrapper resolution. The optimizer's exact internal exit reason is unavailable.

At 1e-4, both methods passed all 324 positive-time main rows per arm. Plain's median coordinate error was **4.67e-5** and its maximum **0.0112**. Strong Wolfe's median was **4.27e-5** and its maximum **0.00969**. A fixed componentwise residual criterion therefore allowed a wide range of coordinate errors even among successful returns.

Across the 972 positive-time main pairs, Strong Wolfe had lower measured coordinate error in **278**, plain in **144**, and **550** tied at recorded precision. Some differences are at numerical precision. Plain used fewer closures in **364** pairs, Strong Wolfe in **39**, and **569** tied. Median traced wall times at 1e-4 were 11.4 ms for plain and 13.1 ms for Strong Wolfe. The timing reflects one run and includes trace overhead. Closure counts support a more direct comparison of optimizer work. Strong Wolfe often improved error among differing pairs and often used more closures. The data do not establish a universal efficiency advantage.

## Implications for frozen ICNN experiments

### Windows artifact access

The original runner used `tempfile.mkdtemp` for persistent output. On Python 3.12.6, it calls `os.mkdir` with mode `0o700`. On Windows that produced protected ACLs on both run directories. Their files inherited the restricted permissions, which allowed the Codex owner to read the artifacts while the interactive Windows `Owner` account received Access Denied. [Python documentation](https://docs.python.org/3.12/library/os.html#os.mkdir)

With approval, `icacls /inheritancelevel:e` enabled inheritance on the two run directories. Ownership remained with `CodexSandboxOffline`. Both run directories and all six files now inherit Full Control for `DESKTOP-KOI4V4B\Owner` and Modify for `CodexSandboxUsers`. All six artifact SHA256 hashes matched their pre-repair values, including both measurement CSVs, both configs and both baseline plots. The baseline and smoke experiments were not rerun.

The runner now uses the shared `create_run_directory` helper. It reserves a UUID-named directory with atomic `Path.mkdir(exist_ok=False)` and the default mode, retrying on a name collision. An automated test verifies unique allocation and preservation of an existing run on collision. A new probe directory created under `runs` inherited both expected Windows entries and was removed after verification. Future adaptive experiment runners should use the same helper for persistent output.

The variation in solution error at fixed tolerance motivates examining absolute curvature and velocity-error targets alongside condition numbers. The flat-residual tails motivate measuring returned residuals and progress separately from wrapper caps. Neither result validates an adaptive policy.

The quadratic Hessian is constant in position, and the experiment isolates single-row inversion at fixed right-hand side. In nonlinear ICNNs the Hessian varies along the error segment, and a pointwise eigenvalue is no longer a certified bound on that segment. Batched L-BFGS also couples solver history and stopping. The results do not measure outer-gradient accuracy, training compute, or transport quality.

After approval, use both verified live ICNNs in a small paired CPU experiment. Check a float64 numerical reference against independent refinements, record unresolved rows, and compare error across full-range draws and separate endpoint stress bins. Include outer-gradient error and compare single-row with matched grouping. Preserve the existing full-range time distribution for primary estimates. Keep the archived amortized arms pending matched weights. See the [frozen-model protocol](experiment-protocol.md).
