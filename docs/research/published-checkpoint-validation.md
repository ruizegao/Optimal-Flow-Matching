# Milestone 2.3a — Published Gaussian checkpoint validation

Validated on clean `ofm_taran` at `7039302`, which contains teammate revision `d46fd4d`. The repository-local environment is Python 3.12.6, PyTorch 2.12.1+cu126, and CUDA 12.6. PyTorch detected an RTX 3050 Laptop GPU. All nine Gaussian exports loaded with `torch.load(..., map_location="cpu", weights_only=True)`. The loader then strictly reconstructed, froze and moved the matching modules. It does not import the training script or change checkpoint contents.

## Export inventory

Paths below are relative to `cc_experiments/results/`. The iteration column is the saved `next_iteration`, the number of completed optimizer updates. All nine exports contain `config`, `next_iteration`, and `model`. MLP and MLP + Retry also contain `amortizer`. No export in this inventory contains resume optimizer, EMA, or RNG state.

| Relative path | Completed updates | Amortizer | SHA256 |
|---|---:|---|---|
| `cap1000/seed_42/model.pt` | 23,767 | No | `7ddf8f85e9e1ece7990f8c4ee839c9e701df500455bfeb774f5befa7228f2f93` |
| `mlp/seed_42/model.pt` | 30,000 | Yes | `816ab90ce984e630f24a6c0d4f8f3121e2c97639929031adf4a24bfdc26068d5` |
| `mlp-retry/seed_42/model.pt` | 30,000 | Yes | `57bad1a4a5451890f01d0d6bce4e8d686f79dc0e1731e1d56465be5b6a4f7572` |
| `nesterov/seed_42/model.pt` | 14,423 | No | `3011d94a9520fbfd26b270a89dd873def3d9ce60b0c09a10b4469dacbf8ee39b` |
| `plain/seed_42/model.pt` | 30,000 | No | `eda2d68090be6ae8d7270c837e2630b6d1da5845570270b83dc4ccdf24b420af` |
| `restricted/seed_42/model.pt` | 30,000 | No | `766510a309872be78290888844dc347910feab869e456e79924f00894efdf472` |
| `restricted-wolfe/seed_42/model.pt` | 30,000 | No | `6c1670152c5b7c534e4b8a5aa037778a104368b9d09f819799cfa723b328e7df` |
| `retry/seed_42/model.pt` | 30,000 | No | `535102a9a68bf9074f799f41557bc15da767c7bf54fba08738a11dd063db5978` |
| `wolfe/seed_42/model.pt` | 30,000 | No | `05f5a944be5fd8a669502fe26238cc65c376165dc7c34ee88eabccf9068d38ff` |

### Architecture and solver provenance

Every exported potential is a 2D `ICNN2CPF` with two width-1,024 hidden layers, a scalar output, and initialized ActNorm. The loader reads the saved width and batch size. The published Gaussian export contract fixes input dimension and layer count through the teammate's constructor. Saved weights are float32, including main weights shaped (1024, 2), (1024, 1024), (1, 1024), input skips (1024, 2), (1, 2), and ActNorm weights shaped (1, 1024, 1) or (1, 1, 1). The two MLPs have linear weights (64, 3), (64, 64), and (2, 64) with two SiLU activations and corresponding biases. Their warm start is

`z_init = xt + t[:, None] * amortizer(cat((xt, t[:, None]), dim=1))`.

With no amortizer, the initial guess is `xt`. Both MLPs return `xt` exactly at zero time. Sources are [ICNN2CPF](../../ofmsrc/icnn/icnn_cpf.py) and teammate `cc_experiments/train.py:118–122, 146–176, 231–241`.

The saved configuration records seed 42, batch size 1024, Hessian chunk 128, 200 identity-pretraining steps, and inverse tracing off. L-BFGS methods record gradient tolerance 0.01. Method labels resolve the solver choices in the teammate trainer. The wrapper cap is 10 except cap1000, Wolfe arms use Strong Wolfe, and retry arms use a displacement threshold of 25. Only restricted arms sample t in [0.01, 0.85]. Nesterov records a velocity tolerance of 0.1, 300 updates per row, and no fixed potential smoothness value. Its saved L-BFGS tolerance field does not govern Nesterov termination. The loader retains solver metadata for later experiments. It does not construct or execute a solver.

## Numerical validation

Each smoke check used three fixed points `(-0.5, 0.25)`, `(0.2, -0.3)`, and `(0.3, 0.4)` and times `0, 0.5, 0.95` for warm starts. Potential, gradient, Hessian and warm-start shapes were (3, 1), (3, 2), (3, 2, 2) and (3, 2). All values were finite, parameters remained frozen, and model and amortizer state matched its pre-evaluation copy exactly. The reported curvature is the smallest eigenvalue of the symmetrized Hessian over those points. Checks require maximum absolute asymmetry at most 1e-10 in float64 or 1e-5 in float32 and minimum eigenvalue at least the negative of that tolerance. These are local numerical checks with absolute tolerances for this smoke batch. They do not prove global convexity or smoothness.

| Method | Device and dtype | Max Hessian asymmetry | Sampled min eigenvalue | Max warm-start displacement L² | Result |
|---|---|---:|---:|---:|---|
| cap1000 | cpu float64 | 8.882e-16 | 0.768748 | 0.000000 | Pass |
| mlp | cpu float64 | 4.441e-16 | 0.719802 | 0.403648 | Pass |
| mlp-retry | cpu float64 | 2.220e-15 | 0.766248 | 0.407831 | Pass |
| nesterov | cpu float64 | 1.776e-15 | 0.797796 | 0.000000 | Pass |
| plain | cpu float64 | 0 | 0.811066 | 0.000000 | Pass |
| restricted | cpu float64 | 4.441e-16 | 0.668729 | 0.000000 | Pass |
| restricted-wolfe | cpu float64 | 8.882e-16 | 0.670366 | 0.000000 | Pass |
| retry | cpu float64 | 3.109e-15 | 0.379786 | 0.000000 | Pass |
| wolfe | cpu float64 | 4.441e-16 | 0.748115 | 0.000000 | Pass |
| plain | cuda float64 | 8.882e-16 | 0.811066 | 0.000000 | Pass |
| mlp-retry | cuda float64 | 1.332e-15 | 0.766248 | 0.407831 | Pass |
| plain | cuda float32 | 2.384e-7 | 0.811066 | 0.000000 | Pass |
| mlp-retry | cuda float32 | 2.384e-7 | 0.766248 | 0.407831 | Pass |

All 16 tests passed, including eight existing regression tests and eight new loader tests. The loader tests cover weights-only invocation, rejection of a serialized Python class, strict shape and key checks, schema validation, frozen input derivatives, the exact warm-start formula, CPU and CUDA dtypes, nonfinite tensor rejection, and conversion overflow.

## Scope and next checkpoint choice

Start Milestone 2.3b, after approval, with the step-30,000 plain and MLP + Retry exports. The latter contains the matching trained warm-start network. Compare future solver arms on the same frozen potential. Use Wolfe as an additional checkpoint if behavior depends on training provenance. The smoke checks did not measure inverse accuracy or fidelity of the OFM outer gradient. No spike captures or FFHQ files were loaded, no baseline was run, and no training or adaptive stopping was performed. Reproduction commands are in the [experiment README](../../adaptive_experiments/README.md).
