# Mathematical foundations

## The inverse as a convex minimization

Fix a parameter vector \(\theta\), a differentiable convex potential \(\Psi_\theta\), paired samples \(x_0,x_1\), and an interpolation time \(t\in[0,1)\). Write \(x_t=(1-t)x_0+tx_1\). The learned map in Eq. (15) of Kornilov et al. sends \(z\) to \((1-t)z+t\nabla\Psi_\theta(z)\). Its inverse at \(x_t\) is the minimizer in Eq. (17),
\[
Q_t(z)=t\Psi_\theta(z)+\frac{1-t}{2}\|z\|_2^2-\langle x_t,z\rangle.
\]
Differentiating gives the residual \(r_t(z)=t\nabla\Psi_\theta(z)+(1-t)z-x_t\). A zero residual is necessary and sufficient for a minimizer. For twice differentiable \(\Psi_\theta\),
\[
A_t(z)=\nabla^2 Q_t(z)=(1-t)I+tH(z),\qquad H(z)=\nabla^2\Psi_\theta(z)\succeq0.
\]
It follows that \(A_t(z)\succeq(1-t)I\) globally. For \(t<1\), strong convexity gives coercivity and a unique minimizer \(z^*\) on \(\mathbb R^d\). At \(t=0\) the minimizer is exactly \(x_t\). At \(t=1\) the universal bound vanishes and existence, uniqueness and invertibility require additional assumptions. A globally \(m_\Psi\)-strongly convex potential strengthens the bound to \(1-t+tm_\Psi\).

See OFM §3.1 Eq. (15), §3.2 Eq. (17), and [Boyd and Vandenberghe, Convex Optimization, §§3.1.3–3.1.4 and 9.1.2](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf). [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/file/bc8f76d9caadd48f77025b1c889d2e2d-Paper-Conference.pdf)

## From residual to coordinate and velocity error

Let \(e=\hat z-z^*\). Integrate the Hessian along the segment from \(z^*\) to \(\hat z\). With \(m=1-t>0\),
\[
r_t(\hat z)=\left(\int_0^1 A_t(z^*+se)\,ds\right)e,\quad
e^\top r_t(\hat z)\ge m\|e\|_2^2,\quad
\|e\|_2\le \frac{\|r_t(\hat z)\|_2}{m}.
\]
The last step uses Cauchy–Schwarz, with the zero-error case immediate. This is an upper bound in exact arithmetic under the stated convexity assumptions.

For the exact inverse and \(t>0\), the model velocity is \(u=(x_t-z^*)/t=\nabla\Psi_\theta(z^*)-z^*\). Subtracting \(x_1-x_0\) gives the paper’s velocity error \((x_0-z^*)/t\) in Eq. (16). Replacing \(z^*\) with \(\hat z\) in the quotient changes the velocity by \(-e/t\). The repository stabilizes the *velocity-error expression* with \(\delta=10^{-5}\), so its error from the inverse alone has norm \(\|e\|/(t+\delta)\), bounded by \(\|r_t(\hat z)\|/[(1-t)(t+\delta)]\). If instead estimating velocity directly as \(\nabla\Psi_\theta(\hat z)-\hat z\), this exact quotient error identity does not apply. The two velocity formulas agree at \(z^*\). Keep estimator definitions separate in evaluations. Report any discrepancy between epsilon-stabilized and ideal expressions separately from inverse error. At zero, use \(\nabla\Psi_\theta(x_0)-x_0\) for the ideal velocity.

Repository references include **ofmsrc/inverse.py** lines 86–93 for the objective and residual and **ofmsrc/model_tools.py** lines 65–75 and 125–136 for epsilon and the proxy. The code defines \(v=2(x_0-z)/(t+\delta)\). Logged true_loss is mean \(\|v\|^2\), four times the stabilized squared velocity-error expression.

## The inverse Hessian in implicit differentiation

Differentiate \(r_t(z^*,\theta)=0\) at fixed \(x_t,t\). For \(J_\theta=\partial_\theta\nabla_z\Psi_\theta(z^*)\),
\[
\partial_\theta z^*=-t A_t(z^*)^{-1}J_\theta .
\]
For ideal per-row loss \(\ell=\|(x_0-z^*)/t\|^2\), the chain rule and symmetry give
\[
\nabla_\theta \ell=J_\theta^\top A_t(z^*)^{-1}\frac{2(x_0-z^*)}{t}.
\]
The training proxy uses the detached inverse \(z\) and detached vector \(A^{-1}v\), with parameter differentiation only through the push at that coordinate. This recovers the paper gradient at the exact inverse when \(\delta=0\). At \(\delta>0\) the proxy weight is scaled by \(t/(t+\delta)\) relative to the ideal gradient at exact inversion. Differentiating the stabilized squared velocity-error expression instead would scale the ideal gradient by \([t/(t+\delta)]^2\). Compare approximate and reference gradients using the *same repository proxy* to isolate inverse effects. Outer-gradient error also depends on variation of the inverse Hessian and mixed derivative with \(z\). A small coordinate bound alone gives no quantitative gradient bound without additional regularity constants.

See paper §3.2 Proposition 1, Algorithm 1 and Appendix A, **ofmsrc/ihv.py** lines 33–57 and **ofmsrc/icnn/gradnn.py** lines 15–36 and 52–79. [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/file/bc8f76d9caadd48f77025b1c889d2e2d-Paper-Conference.pdf)

## Curvature and candidate policies

Strong convexity lower-bounds curvature and controls residual sensitivity. Smoothness upper-bounds curvature and controls how fast the gradient changes. An SPD Hessian's local 2-norm condition number is \(\kappa(A)=\lambda_{\max}(A)/\lambda_{\min}(A)\). A region-wide smoothness-to-strong-convexity ratio requires bounds throughout that region. At fixed \(z\), the eigenvalues of \(A_t\) are \(1-t+t\lambda_i(H(z))\). Near zero the spectrum tends to 1 for fixed finite Hessian. Near one it approaches the potential spectrum, which could be well conditioned or nearly singular. Within a time bin different samples and model stages can have different spectra. For instance \(H=cI\) keeps condition number 1 for any positive \(c\) and any \(t\), though small curvature can still amplify absolute residual errors. Batched L-BFGS also sees spectra across the whole batch and couples rows through shared updates.

| Candidate Euclidean residual threshold | Motivation and limitation |
|---|---|
| \(\tau_z(1-t)\) | Bounds inverse error by a chosen \(\tau_z\) under the global curvature guarantee. It may over-solve near one and gives a looser velocity bound near zero. |
| \(\tau_u(1-t)(t+\delta)\) | Bounds inverse-induced stabilized velocity-expression error by \(\tau_u\). It can demand residuals below numerical precision near an endpoint. |
| \(\tau_z\widehat m\), or \(\tau_u(t+\delta)\widehat m\) | Local curvature estimate \(\widehat m\) may allow a larger residual budget. A pointwise eigenvalue is a heuristic unless a lower bound holds along the entire inverse-error segment. An estimate of \(\|A^{-1}r\|\) is likewise a local model. Account for estimation cost and measure failures. |

All policies are unvalidated. Any floor that relaxes a bound must be labeled and measured as a numerical exception. Translate componentwise residual thresholds using \(\|r\|_2\le\sqrt d\|r\|_\infty\) where appropriate. A raw PyTorch batch `tolerance_grad` cannot express arbitrary rowwise tests by itself. A float64 reference is still approximate. A reported bound based on its finite-precision residual is conditional on numerical error and the curvature assumptions. Near one the bound may be too loose to be useful. Use analytic known solutions and independent checks to assess the reference before interpreting empirical differences.
