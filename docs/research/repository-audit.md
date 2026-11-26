# Repository audit

## Baseline and environment

Milestone 1 began on a clean `ofm_taran` at `0b9e199cbba2c269ba781b4a2fa39f776fcbf051`. The ancestry check succeeds. Local `cc` and `origin/cc_experiments` point to the same commit. Local `main`, `origin/main` and `origin/HEAD` point to `01843eb645a41914e78f468a2bdb20908c540bfd`, the direct parent of the experiment commit. Origin fetch and push use the ruizegao fork. There is no configured upstream remote. The last upstream-era local snapshot is `b8ecfe20bb6f22afd3c8ccfe175a200657704a35`. Its status as the public tip was not independently verified. [Official repository](https://github.com/Jhomanik/Optimal-Flow-Matching)

| Check | Observation |
|---|---|
| Host | Windows 11 x64, build 26200, PowerShell |
| Active interpreter | `C:\Users\Owner\AppData\Local\Programs\Python\Python312\python.exe`, Python 3.12.6 |
| Installed in active environment | NumPy 1.26.4, pandas 2.2.3, SciPy 1.15.1, Matplotlib 3.10.0, IPython 8.32.0 |
| Absent in active environment | PyTorch, tqdm, Jupyter, POT, wandb, pytest and torchvision |
| Other interpreters | Python launcher selects 3.15, which also has no importable torch. A registered 3.13 Store executable could not launch due to access denial. |
| GPU | `nvidia-smi` reported GeForce RTX 3050 Laptop GPU, 4,096 MiB, driver 566.07. PyTorch CUDA availability, build version and smoke-test performance are unverified. |

CPU runs require an importable PyTorch build and the experiment dependencies. CUDA runs additionally require a CUDA-enabled build compatible with the driver. Use a small memory smoke test on this 4 GiB GPU. MPS is an Apple/macOS backend and lacks float64 support. The MPS-default notebooks need another device on Windows. [PyTorch installation documentation](https://docs.pytorch.org/get-started/locally/) · [PyTorch MPS documentation](https://docs.pytorch.org/docs/main/notes/mps.html)

The existing CLI imports `fcntl` and registers `SIGUSR1` (`cc_experiments/train.py:7,372,448–455`). Native Windows cannot run it as-is. `diagnose.py:13` imports from the trainer, so even its CPU reference CLI shares that blocker. The profile comparison script can be considered independently of the trainer. See the [protocol](experiment-protocol.md) for where to execute each workload.

## Commit and code map

| Layer | Scope |
|---|---|
| `b8ecfe2` | Inherited OFM implementation, toy notebooks, W₂ benchmark, ALAE code and paper assets. |
| `6cda5ce`, `01843eb` | Convergence tracing, profiling, checkpoint/resume, toy result archives and run instructions. |
| `0b9e199` | Warm starts, displacement-triggered retries, solver work counters, CLI and diagnostic scripts, Strong Wolfe and time restriction variants, eight archived CLI profiles and comparison plots. |

The pipeline samples a coupling and interpolation times, constructs a scalar ICNN, inverts the interpolated map, builds a detached inverse-Hessian weight, and differentiates the gradient of the potential against that weight. Training applies the outer optimizer, convexification and EMA. Evaluation pushes source samples directly through the gradient map.

- `ofmsrc/icnn/icnn_cpf.py:179`, `ICNN2CPF`, is the toy potential. `ofmsrc/icnn/icnn_w2gf.py:9`, `DenseICNN`, is used for W₂ and ALAE. `ofmsrc/icnn/gradnn.py:15,38,52` provides differentiable pushes, detached pushes and Hessians.
- `ofmsrc/model_tools.py:26,53,65` contains identity pretraining, forward interpolation and the shared OFM loss. `ofmsrc/inverse.py:86–93,197–361` contains the objective, residual and L-BFGS with retry. `ofmsrc/ihv.py:33` forms the dense inverse-Hessian product.
- `ofmsrc/discrete_ot.py` and the distribution modules provide couplings and samplers. `ofm_scripts/bench_script.py:148,210,251` selects the W₂ coupling, trains and scores against the known map using `ofmsrc/bench_metrics.py:6`. `ALAE/configs/` and the ALAE notebooks configure FFHQ latent transport and decoding.
- `cc_experiments/train.py:60,99,179,219,261` contains the sampler, trainer, prepared loss, outer update and evaluation. `diagnose.py:16,69` supplies the float64 reference and reporting. `compare_results.py` consumes saved profiles.

## Inherited issues relevant to this project

The paper Appendix B.1 describes initializing inversion at the source point, while code uses the interpolated point by default. The inherited W₂ script uses RMSprop and a timestamp seed. Shared loss and IHV wrappers use unrestricted `squeeze()` and can reject singleton batches. The Hessian helper resolves a batch size but does not chunk its `vmap`, so the CLI explicitly chunks at the call site. The README describes CUDA as the notebook default while the experiment-branch toy notebook uses MPS. Archived notebook timings have different profiling costs, and exact run settings are incomplete. The historical README restart instructions include deleting output and are outside the research documentation milestone.

See [mathematics](mathematical-foundations.md) for the formulas and [results](existing-results.md) for evidence and checkpoint limits.
