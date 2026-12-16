# What gets merged in compiler and inference repositories?

GitHub snapshot with **900 closed PRs** across 15 repositories and **139 open issue leads**. Overall, 643/900 (71.4%) merged. Removing accounts ending in `[bot]` leaves 517/754 (68.6%) merged.

## By title category

The first numeric column is the number of merged PRs in each category after filtering bot suffixes. The other columns use the closed PRs in that category as denominators. A category can be common without having the highest fraction merged.

| Category | Merged, filtered | Merged / closed, filtered | Merged / closed, all |
|---|---:|---:|---:|
| Fixes | 140 | 140/228 (61.4%) | 150/238 (63.0%) |
| Other | 120 | 120/183 (65.6%) | 164/232 (70.7%) |
| Features | 79 | 79/111 (71.2%) | 94/136 (69.1%) |
| Infrastructure | 54 | 54/71 (76.1%) | 72/91 (79.1%) |
| Performance | 38 | 38/55 (69.1%) | 43/60 (71.7%) |
| Tests | 32 | 32/40 (80.0%) | 43/53 (81.1%) |
| Docs | 27 | 27/34 (79.4%) | 29/36 (80.6%) |
| Maintenance | 25 | 25/29 (86.2%) | 43/48 (89.6%) |
| Reverts | 2 | 2/3 (66.7%) | 5/6 (83.3%) |

## By repository

The two most frequent named categories are counts among merged PRs after filtering. The issue column links to a sampled open report. An unassigned report can already have an implementation.

| Repository | Merged / closed, all | Merged / closed, filtered | Top categories | Issue sample |
|---|---:|---:|---|---|
| [triton-lang/triton](https://github.com/triton-lang/triton/pulls) | 41/60 (68.3%) | 41/60 (68.3%) | Fixes (11), Features (5) | [#13219](https://github.com/triton-lang/triton/issues/13219) |
| [openxla/xla](https://github.com/openxla/xla/pulls) | 39/60 (65.0%) | 0/10 (0.0%) | — | [#55467](https://github.com/openxla/xla/issues/55467) |
| [llvm/llvm-project](https://github.com/llvm/llvm-project/pulls) | 57/60 (95.0%) | 57/60 (95.0%) | Fixes (11), Features (9) | [#201911](https://github.com/llvm/llvm-project/issues/201911) |
| [vllm-project/vllm](https://github.com/vllm-project/vllm/pulls) | 40/60 (66.7%) | 40/60 (66.7%) | Fixes (12), Features (8) | [#74673](https://github.com/vllm-project/vllm/issues/74673) |
| [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/pulls) | 50/60 (83.3%) | 50/60 (83.3%) | Fixes (19), Performance (10) | [#23507](https://github.com/NVIDIA/TensorRT-LLM/issues/23507) |
| [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass/pulls) | 39/60 (65.0%) | 39/60 (65.0%) | Fixes (8), Features (8) | [#4043](https://github.com/NVIDIA/cutlass/issues/4043) |
| [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo/pulls) | 49/60 (81.7%) | 48/59 (81.4%) | Fixes (15), Infrastructure (13) | [#20946](https://github.com/ai-dynamo/dynamo/issues/20946) |
| [sgl-project/sglang](https://github.com/sgl-project/sglang/pulls) | 40/60 (66.7%) | 40/60 (66.7%) | Fixes (12), Infrastructure (9) | [#8540](https://github.com/sgl-project/sglang/issues/8540) |
| [jax-ml/jax](https://github.com/jax-ml/jax/pulls) | 54/60 (90.0%) | 8/12 (66.7%) | Infrastructure (2), Fixes (1) | [#43459](https://github.com/jax-ml/jax/issues/43459) |
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/pulls) | 42/60 (70.0%) | 42/60 (70.0%) | Fixes (11), Features (5) | [#3374](https://github.com/Dao-AILab/flash-attention/issues/3374) |
| [NVIDIA/nccl](https://github.com/NVIDIA/nccl/pulls) | 5/60 (8.3%) | 5/60 (8.3%) | Features (1), Infrastructure (1) | [#2588](https://github.com/NVIDIA/nccl/issues/2588) |
| [iree-org/iree](https://github.com/iree-org/iree/pulls) | 46/60 (76.7%) | 45/59 (76.3%) | Fixes (10), Features (7) | [#5547](https://github.com/iree-org/iree/issues/5547) |
| [apache/tvm](https://github.com/apache/tvm/pulls) | 51/60 (85.0%) | 49/57 (86.0%) | Fixes (15), Features (13) | [#21233](https://github.com/apache/tvm/issues/21233) |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer/pulls) | 52/60 (86.7%) | 52/60 (86.7%) | Fixes (14), Performance (14) | [#10907](https://github.com/flashinfer-ai/flashinfer/issues/10907) |
| [openxla/stablehlo](https://github.com/openxla/stablehlo/pulls) | 38/60 (63.3%) | 1/17 (5.9%) | Fixes (1) | [#2919](https://github.com/openxla/stablehlo/issues/2919) |

## Interpretation and replication

The original capture on 2026-12-16 took up to 60 closed PRs per repository with a close date through 2026-12-15, ordered by most recently updated. The issue search sampled up to ten open unassigned reports per repository labeled bug, help wanted or good first issue, falling back to unassigned reports if empty. Source links are in [pulls.csv](pulls.csv) and [issues.csv](issues.csv).

A nonempty merged timestamp counts as a merge. Classification uses the first matching English title rule in [analyze.py](analyze.py). Review the links for ambiguous cases. The bot suffix is only a proxy. Some accounts mirror internal changes. Maintainers, employees, external contributors and other automation are mixed. Small samples and different time spans make this unsuitable for predicting acceptance of an individual PR.

Run `python research/analyze.py` to regenerate the tables. Use `python research/analyze.py --refresh 2026-12-15 --out build/survey` for fresh GitHub API queries. Search ordering, edits and open issues change over time. Optionally supply GITHUB_TOKEN in the environment for higher API limits.
