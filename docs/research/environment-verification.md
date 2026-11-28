# Milestone 2.1 environment verification

Verified on Windows 11 x64 on 2026-11-26 at `0482ed8` on `ofm_taran`, with teammate baseline `0b9e199`. Created `.venv` with Python 3.12.6 and `include-system-site-packages = false`. Git reports it ignored via `.git/info/exclude`. Verified non-yanked compatible Python 3.12 x64 or universal wheels for the six PyPI pins and the exact torch wheel before installing. Torch came from the official `cu126` index. The other approved pins came from PyPI. No pins were substituted. `pip check` returned “No broken requirements found.”

PyTorch imported as 2.12.1+cu126 and reported a CUDA 12.6 build, RTX 3050 Laptop GPU, compute capability 8.6 and 4,294,443,008 bytes of GPU memory. NVIDIA driver 566.07 was detected in the setup audit. No system software changes were needed. [PyTorch wheel index](https://download.pytorch.org/whl/cu126/torch/) · [CUDA 12.6 driver requirements](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html)

## Analytical smoke tests

Imports of `ofmsrc.icnn`, `ofmsrc.inverse`, `ofmsrc.ihv`, and `ofmsrc.model_tools` passed. Used two PyTorch CPU threads. The test quadratic was half the squared displacement from `(1,-2)` weighted by the SPD matrix with rows `(4,1)` and `(1,3)`. At `(3,4)`, the exact matrix product was `(16,15)`, the exact gradient was `(14,20)`, and the Hessian was the original matrix. Strong Wolfe L-BFGS minimized the same quadratic with optimizer max_iter 30, gradient tolerance 1e-12 and change tolerance 1e-15. Errors below are maximum absolute differences.

| Device | Dtype | Tensor error | Autograd error | Hessian error | L-BFGS minimizer error | Closures / iterations | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| CPU | float32 | 0 | 0 | 0 | 0 | 7 / 6 | Pass |
| CPU | float64 | 0 | 0 | 0 | 2.74e-10 | 7 / 7 | Pass |
| CUDA | float32 | 0 | 0 | 0 | 0 | 7 / 6 | Pass |
| CUDA | float64 | 0 | 0 | 0 | 2.74e-10 | 7 / 7 | Pass |

## Frozen checkpoint smoke tests

Both `ofm_notebooks/gau_v2cpf/model.pth` and `ofm_notebooks/gau_v2cpf_cap10/model.pth` loaded on CPU with `weights_only=True` and strict key and shape checking. Both are ZIP-format state dictionaries with 14 float32 tensors. The tested constructor was `ICNN2CPF(dim=2, dimh=1024, num_hidden_layers=2, batch_size=1024, actnorm_initialized=True)`. Main weights are shaped (1024, 2), (1024, 1024), and (1, 1024). Affine skips are (1024, 2) and (1, 2). ActNorm bias and log-scale shapes are (1, 1024, 1) for both hidden layers and (1, 1, 1) for output. Static metadata records iteration and EMA step 30,000 in both full checkpoints. Full resume checkpoints and serialized standalone EMA objects were left unloaded. See [checkpoint inventory](existing-results.md).

Promoted the frozen models to float64 for this check. Used known coordinates `(-0.5,0.25)`, `(0.2,-0.3)`, and `(0.3,0.4)` at times `0.05, 0.5, 0.95`. Built each input by applying the learned interpolation to the known coordinate. Verified forward, push and Hessian shapes (3, 1), (3, 2) and (3, 2, 2). Used centered differences with step 1e-5 to check the input gradient and Hessian. Compared the implicit inverse-Hessian product with its defining linear system. Used the inherited Strong Wolfe inverse with wrapper cap 10, gradient tolerance 1e-10 and change tolerance 1e-16.

| Model / device | Gradient FD max error | Hessian FD max error | Min potential Hessian eigenvalue | IHV max residual | Inverse max row L² residual | Max inverse coordinate L² error | Wrapper / iterations / closures | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Earlier / CPU | 7.75e-10 | 3.51e-8 | 0.8900 | 2.22e-16 | 5.07e-8 | 4.99e-8 | 10 / 22 / 53 | Pass |
| Earlier / CUDA | 5.98e-10 | 3.50e-8 | 0.8900 | 1.11e-16 | 3.65e-9 | 3.60e-9 | 10 / 24 / 25 | Pass |
| Cap 10 / CPU | 6.77e-9 | 5.95e-9 | 0.8419 | 3.33e-16 | 1.26e-7 | 1.15e-7 | 10 / 22 / 53 | Inverse residual above 1e-7 gate |
| Cap 10 / CUDA | 3.22e-9 | 6.50e-9 | 0.8419 | 3.33e-16 | 1.72e-8 | 1.62e-8 | 10 / 23 / 43 | Pass |

All model/device combinations produced finite outputs and passed shape, finite-difference, Hessian symmetry, sampled curvature, IHV and coordinate-error checks. Worst Hessian asymmetry was 1.11e-15. The cap-10 CPU inverse failed only the 1e-7 residual gate. A follow-up on identical inputs with cap 30, change tolerance 1e-20, and their combination reproduced the same residual and coordinate error. Cap 30 took 42 optimizer iterations and 133 closures. The repeated result shows stagnation in this configuration. The exact mechanism remains unresolved. It illustrates the need for a separate numerical reference and per-return residual checks.

## Limitations and next milestone

Both live state dictionaries are usable for frozen-model experiments. These tiny batches establish functionality and leave large-batch GPU memory, runtime, and comparative solver quality unmeasured. Native Windows can call the solver primitives. The inherited trainer uses `fcntl` and `SIGUSR1`, and the diagnostic CLI imports it. For Milestone 2.2, start with a portable baseline harness and an independent numerical reference. Preserve residual misses in the experiment output. Separate approval is required to begin framework work.

## Complete package inventory

Captured with `python -m pip freeze --all` inside the repository environment.

```text
asttokens==3.0.2
colorama==0.4.6
contourpy==1.4.0
cycler==0.12.1
decorator==5.3.2
executing==2.3.0
filelock==4.2.4
fonttools==4.69.1
fsspec==2026.9.0
ipython==8.32.0
jedi==0.20.1
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.10.0
matplotlib-inline==0.2.2
mpmath==1.3.0
networkx==3.7
numpy==2.2.6
packaging==26.4
pandas==2.2.3
parso==0.8.7
pillow==13.0.0
pip==24.2
prompt_toolkit==3.0.53
pure_eval==0.2.4
Pygments==2.21.0
pyparsing==3.3.3
python-dateutil==4.0.0
pytz==2026.6
scipy==1.15.1
setuptools==78.1.0
stack-data==0.6.3
sympy==1.14.0
torch==2.12.1+cu126
tqdm==4.67.1
traitlets==5.16.1
typing_extensions==4.16.0
tzdata==2026.6
wcwidth==0.9.5
```
