# Existing results and checkpoint inventory

## Frozen-model candidates

| Artifact at `0b9e199` | Evidence and intended use |
|---|---|
| `ofm_notebooks/gau_v2cpf_cap10/` | `model.pth`, EMA files `model_0.99.pth` and `model_0.999.pth`, and one 52,105,898-byte `ckpt.pt`. Notebook cells 7, 14 and 15 specify the toy architecture and the save/resume logic. Use the live weights first and retain EMA as a distinct model variant. |
| `ofm_notebooks/gau_v2cpf/` | Same named weight files and one 23,206,762-byte checkpoint. Use as a second saved model once its exact config and run provenance are confirmed. |
| Additional notebook runs | Cap 1000, cap 10 plain, cap 10 Wolfe, and spike directories contain profiles, convergence arrays and plots. Spike iteration 18,725 also contains sample/component/summary CSVs and time sweeps. No weights or replay capture are tracked for these runs. |
| Compute Canada CLI | Eight profiles and aggregate figures/tables are tracked. No CLI checkpoint or raw spike capture is tracked. Local run output is ignored. |
| Other benchmarks | Mix3-to-Mix10 has a placeholder and requires external weights. ALAE has configs and checkpoint pointers. The necessary model and latent data are external. |

File presence and sizes were verified. Tensor deserialization, schema and checkpoint iteration were not verified because torch is unavailable. The profiles have 30,000 rows for both saved toy bundles. The current notebook saves repeatedly to the same checkpoint and weight paths. This supports testing saved endpoints and EMA variants, but it does not establish availability of distinct early and middle training states. A seeded identity-pretrained snapshot can serve as a separately labeled initialization control after approval. Request real intermediate checkpoints rather than inferring stage from EMA weights, a loss curve, or a saved history. Use trusted checkpoints exclusively and record their hashes, model constructor settings, parameter variant and original training step. Inspect/load on CPU first with strict key and shape checking and verify ActNorm is initialized before freezing.

## Recorded outcomes

| CLI method, seed 42 | Rows | Mean compute ms/iteration | Detected spikes | Last sliced W₂ |
|---|---:|---:|---:|---:|
| plain | 30,000 | 260.3 | 44 | 0.40007 |
| wolfe | 30,000 | 389.1 | 0 | 0.15184 |
| retry | 30,000 | 222.6 | 1 | 0.16364 |
| mlp | 30,000 | 217.2 | 27 | 0.19293 |
| mlp-retry | 30,000 | 198.5 | 0 | 0.15191 |
| restricted | 30,000 | 194.2 | 0 | 0.20884 |
| restricted-wolfe | 30,000 | 287.0 | 0 | 0.20961 |
| cap1000 | 23,767 | 601.5 | 0 | 0.20063 |

Sources are `cc_experiments/results/` and `amortized_tests/comparison/method_summary.csv`. The run guide reports a requested A100 5 GB MIG slice, two CPU threads, batch and width 1,024, 2D independent Gaussian → eight-Gaussian coupling, 200 pretraining steps, Hessian chunk 128, and tolerance 0.01. Compute timing omits periodic evaluation and checkpointing. The cap-1000 run is partial and its stopping reason is unknown. Its final inverse took 228.6 s with 20,000 evaluations and maximum row residual 1.077. The observed MLP-plus-retry result is evidence for a useful baseline. One seed and sliced W₂ cannot establish quadratic map preservation.

Both first-fork notebook profiles contain 30,000 iterations. The earlier and cap-10 archives have peak logged losses 49.48 and 20,410.38, respectively. The later notebook plain and Wolfe archives contain 30,000 rows each, while the cap-1000 and spike archives contain 1,441 and 18,726 rows. The saved spike refinement reduced logged loss from 33,702.26 to 45.11, with most observed excess at $t\ge0.9$. Its saved loss interval is uninformative. The newly committed MLP, MLP-retry, restricted-time and retry notebooks have empty execution records. Evidence for those methods comes from CLI profiles.

The inherited toy MB64 and anti-MB64 notebooks have historical embedded output. Published W₂ and ALAE results are described in §4 of the paper. Tracked benchmark and ALAE run outputs are insufficient for reproducing those paper claims locally. [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/file/bc8f76d9caadd48f77025b1c889d2e2d-Paper-Conference.pdf)
