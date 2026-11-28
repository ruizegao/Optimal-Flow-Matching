# Milestone 2.3b — Independent OFM inverse reference

## Mathematical method

With a frozen scalar potential Ψ, the derivative of the OFM inverse objective
$Q_t(z)=t\Psi(z)+(1-t)\|z\|^2/2-x_t^\top z$ is
$r_t(z)=t\nabla\Psi(z)+(1-t)z-x_t$, and its Jacobian is
$H_t(z)=t\nabla^2\Psi(z)+(1-t)I$.
Setting the first-order model $r_t(z+p)\approx r_t(z)+H_t(z)p$ to zero yields
$H_t(z)p=-r_t(z)$. For a convex Ψ and $t<1$, $H_t\succeq(1-t)I$.
Strong monotonicity of the gradient and Cauchy–Schwarz give
$\|z-z^*\|_2\le \|r_t(z)\|_2/(1-t)$. A sampled eigenvalue cannot replace this global lower bound. [Mathematical foundations](mathematical-foundations.md)

The teammate's `refine` in `cc_experiments/diagnose.py:16–60` starts at $x_t$, computes batched potential gradients and chunked Hessians, and uses `solve_ex` with positive residual followed by subtraction. It halves the step until the residual norm decreases, for at most 24 attempts per update and 60 rounds. It keeps rows active when $2\|r\|_2/[(t+10^{-5})(1-t)]>10^{-7}$. It filters failed linear solves and nonfinite directions and stops if no row advances. The batch active-set test can leave a NaN residual out of the active set. It has no explicit per-row exit code, positive-curvature or descent check, or defined certificate at $t=1$. Its CLI imports the POSIX trainer and uses unrestricted loading. The per-sample report also assumes two coordinates. [Teammate diagnostic](../../cc_experiments/diagnose.py)

## Independent implementation and acceptance

[solve_reference](../../adaptive_experiments/reference.py) takes one interpolation row and a frozen CPU float64 potential in evaluation mode. It obtains potential derivatives directly with autograd, uses endpoint-rearranged forms of the original residual, and solves the Newton system with `torch.linalg.solve_ex`. It never calls a production inverse method. The construction makes local Hessians symmetric for the numerical solve. It rejects observed curvature violations of the guaranteed lower bound beyond a scale-aware 32-epsilon numerical margin.

When the minimum local eigenvalue is below the larger of the smallest normal float64 value and $10^{-12}\max_i|\lambda_i|$, a diagonal shift raises the direction matrix to that floor. This regularizes only the linear system. The reported objective, residual, spectrum, bounds and merit use the original objective. The trace records the shift and the result counts regularized solves, including attempted directions.

The search verifies $r^\top p<0$ for the objective and $r^\top Hp<0$ for the squared residual merit. It tests `1, 1/2, 1/4, …` for at most 24 trials per direction with sufficient decrease of the residual norm using its directional slope $r^\top Hp/\|r\|_2$ and coefficient $10^{-4}$. It also requires strict decrease, even if the sufficient-decrease threshold rounds to the old norm. Residual-based backtracking avoids depending on differences of nearly equal objective values. An accepted residual step need not decrease the finite-precision objective value. The budget is 50 accepted Newton updates. Returned status distinguishes acceptance, invalid or nonfinite data, observed curvature violations, eigensolve or linear-solve failure, non-descent, line-search failure, stagnation, and iteration limit.

For positive $t<1$, acceptance requires all three of the following.

| Gate | Default | Rationale |
|---|---:|---|
| L² residual | ≤ 1e-11 | Separately gate first-order stationarity, below the production-scale tolerances. |
| Conservative coordinate bound | ≤ 1e-8 | Use $\|r\|_2/(1-t)$ to control inverse error when curvature weakens. |
| Stabilized OFM loss-vector bound | ≤ 1e-7 | Divide the coordinate bound by $t+10^{-5}$ and multiply by two, consistent with the repository convention and teammate diagnostic scale. |

The bounds are exact-arithmetic statements evaluated with float64 residuals. The reported values are conditional numerical evidence. No interval arithmetic, roundoff certificate or global curvature measurement was used. At exact zero the inverse is analytically $x_t$, with zero derivative work and identity Hessian. At exact one the universal curvature bound vanishes. A small residual and positive local curvature produce `stationary_uncertified`, with both bounds omitted. A stationary point with nonpositive local curvature is separately labeled. No iteration-cap return counts as accepted.

Work counters separate successful updates, gradient/objective evaluations, Hessian evaluations, linear solves, and all attempted line-search trials. Objective and gradient counts refer to explicit joint evaluations outside Hessian autodiff. A nonfinite or rounded-identical trial can consume a search trial without derivative work. The final iterate gets its own local Hessian evaluation. The solver reports elapsed wall time including derivative and safeguard costs. Each accepted trace entry includes objective and residual before and after, chosen step size, trial count and diagonal shift.

## Independent checks

The tests compare nine rotated quadratics across three curvature scales and three potential condition numbers against their analytical linear solves and Hessian spectra. A smooth nonlinear potential has a constructed minimizer using its analytical gradient and Hessian. Tests recover it from three initializations and cross-check direct objective derivatives with SciPy `trust-exact` and the `hybr` stationarity solver. Tests also cover time zero, near-endpoint cases, exact-one stationary and degenerate cases, nonfinite inputs and potentials, exhausted iteration and line-search budgets, and work accounting. An intentionally ill-conditioned quadratic agrees with its analytical solve within float64 precision but still returns a conservative acceptance failure when the near-one bound amplifies residual roundoff. Thresholds are unchanged. Agreement between numerical methods does not prove exact optimality. [SciPy trust-region optimizer documentation](https://docs.scipy.org/doc/scipy-1.15.1/reference/optimize.minimize-trustexact.html)

## Frozen Gaussian validation

The small CPU run used the two published step-30,000 checkpoints through the protected loader. With generator seed 8191, it used eight independent full-range time draws and two fixed source-target pairs swept across eight endpoint stress times. Plain used starts at the interpolated point and zero. MLP + Retry used those same starts and its matching saved amortizer. Each start runs the reference solver alone.

| Model and cohort | Attempts | Accepted | Stagnated | Stationary, uncertified | Max difference across accepted starts |
|---|---:|---:|---:|---:|---:|
| Plain, full range | 16 | 16 | 0 | 0 | 1.83e-11 |
| MLP + Retry, full range | 24 | 24 | 0 | 0 | 9.79e-12 |
| Plain, endpoint stress | 32 | 24 | 4 | 4 | 4.78e-13 |
| MLP + Retry, endpoint stress | 48 | 36 | 6 | 6 | 6.80e-13 |

The accepted counts include ten analytical zero-time returns. All ten attempts at `t=1−1e-10` stagnated. They had residuals around 2.2e-16 to 1.0e-15 and coordinates within 2.1e-15 of their corresponding interpolated-point starts' returned solutions, but the conservative coordinate bounds ranged from 2.2e-6 to 1.0e-5. Exact-one returns were stationary with no coordinate certificate. All 20 unaccepted attempts are retained. Among accepted rows, the largest measured residual was 9.46e-12, the largest coordinate bound was 5.38e-9, and the largest stabilized OFM-vector bound was 5.01e-8.

### Independent frozen cross-checks

SciPy used a zero start and direct derivatives of the scalar objective for one full-range case at `t≈0.940418` and one stress case at `t=0.99` per checkpoint. All four hybrid stationarity solves reported success. Their maximum residual was 2.25e-14, and the maximum coordinate difference from our reference was 9.79e-12. All four `trust-exact` solves reported failure to predict improvement. They returned residuals from 3.60e-11 to 1.26e-7 and coordinate differences from 8.36e-11 to 1.03e-7. Both sets of results are logged. The hybrid check supports the reference on those four cases and does not establish exact optimality.

### Artifacts and cost

The [measurements](../../adaptive_experiments/runs/reference-c7b2cc1e05154f9e816ebc73eb94ad86/measurements.csv), [configuration](../../adaptive_experiments/runs/reference-c7b2cc1e05154f9e816ebc73eb94ad86/config.json), [inputs](../../adaptive_experiments/runs/reference-c7b2cc1e05154f9e816ebc73eb94ad86/inputs.json), and [accepted step traces](../../adaptive_experiments/runs/reference-c7b2cc1e05154f9e816ebc73eb94ad86/traces.json) include source, input and checkpoint hashes, solver budgets, and reproducible case IDs. The [initial validation run](../../adaptive_experiments/runs/reference-68b8931243514f6f922f042a81f365a1/measurements.csv) with the trust-region check alone is preserved. Inputs and reference measurements agree exactly across the two runs apart from timing and the added cross-check fields.

On one CPU thread, the 120 reference calls took 70.4 s summed wall time, excluding the independent SciPy calls and checkpoint loading. Median work was five accepted updates, six gradient evaluations and six Hessian evaluations. Maxima were 11 accepted updates, 20 gradient evaluations, 12 Hessian evaluations and 20 line-search trials. No frozen solve needed a diagonal shift. These are smoke-validation costs and should not be used as production throughput estimates.

All 22 automated tests passed, including the 16 existing tests. For the next milestone, use the accepted full-range cases first. Report stress-cohort failures separately. Revisit near-one references with higher precision or a justified region-wide curvature bound if the later experiment needs them. Pointwise Hessian estimates cannot provide that guarantee.

## Outer-gradient use in the next milestone

Use an accepted detached reference coordinate for paired inverse error. At the same $x_0,x_t,t$, the stabilized velocity-expression difference has norm $\|z-z_{ref}\|/(t+\delta)$. The repository vector difference includes a factor of two. For IHV error, evaluate $H_t$ and $v=2(x_0-z)/(t+\delta)$ at the respective coordinates, solve $H_t w=v$ under matching conventions, and compare the two $w$ vectors. A separate test can hold $v$ or $z$ fixed to isolate the linear-algebra error.

For each coordinate, keep $z$ and $w$ detached and form the same scalar proxy $w^\top\nabla_z\Psi_\theta(z)$. Use a separate evaluation-mode copy with identical weights and input differentiation enabled. Enable parameter `requires_grad` explicitly on that copy, use `create_graph=True` for the input derivative, then obtain the parameter derivative of the proxy. The checkpoint loader deliberately freezes parameters. Feeding a trainable evaluation-mode copy into inherited `freeze_context` is incompatible with its mode/flag convention. Build the proxy at supplied coordinates without invoking that wrapper. Use the same dtype, mask, reduction, epsilon and parameter order, including a consistent policy for unused parameters. Compare absolute and relative gradient norms and cosine where defined. Neither coordinate agreement nor a small residual certifies an outer-gradient error bound without further assumptions. [Inherited loss](../../ofmsrc/model_tools.py) · [IHV implementation](../../ofmsrc/ihv.py)
