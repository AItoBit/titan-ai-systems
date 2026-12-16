# Measurements and reproduction

## CPU results

[Raw samples and environment](../results/cpu.json) were recorded on a shared AMD EPYC 9V74 host with Python 3.12.16, NumPy 2.3.5, PyTorch 2.15.0+cpu and JAX 0.12.1. The harness warms up three calls, records fifteen wall-clock observations and reports the median and p95. OpenBLAS and PyTorch were set to one thread. XLA uses its own CPU thread pool. Clock frequency and host load were uncontrolled.

| Experiment | Baseline median | Candidate median | Interpretation |
|---|---:|---:|---|
| 65 input tokens and 8 generated tokens, batch 1 | 26.81 ms without reuse | 3.84 ms with 64 prefix hits | About 7.0× for this repeated prompt. Most prefill work was skipped. Cold requests do not receive this benefit. |
| Causal attention, 257 tokens, 4 heads, width 32 | 0.737 ms PyTorch SDPA | 1.513 ms tiled NumPy | The fastest tested tile was 128. The reference was about 2.05× slower than SDPA. Maximum absolute error was 7.16e-7 or less. |
| Residual map, 1,048,579 FP32 elements | 2.116 ms NumPy | 0.293 ms XLA CPU | Inputs were already resident. The result includes dispatch and synchronization, excludes compilation and transfers. Allocation, fusion and threading differ between paths. |

Attention tile medians for 32, 64, 128 and 256 were 2.840, 1.721, 1.513 and 2.410 ms. Small tiles require more Python iterations. A large diagonal tile computes many masked scores. The timing curve is consistent with those costs. A counter trace would be needed to isolate them.

| Encoding of a seeded 256 × 256 matrix | Bytes including scales | Relative L2 error |
|---|---:|---:|
| FP32 | 262,144 | 0 |
| FP8 E4M3FN | 66,560 | 2.61% |
| FP4 E2M1 | 33,792 | 11.13% |

These errors describe reconstructed weights on one synthetic matrix. Model perplexity and quantized GEMM throughput remain unmeasured.

## Independent correctness checks

- [Pretrained SmolLM2](../results/smollm2.json) matched the Transformers FP32 eager reference on 12 of 12 greedy steps for one prompt. Titan advanced the cache while the reference recomputed the entire context. The maximum absolute logit difference was 5.34e-5. This checks implementation parity, including a repetitive completion from the base model.
- [Fixture Llama](../results/llama.json) matched 33 of 33 argmax decisions using two layers, four query heads, two KV heads and a four-token page. The maximum absolute logit error was 1.64e-7.
- [Paged attention](../results/paged.json) matched the existing PyTorch reference at context lengths 1, 7 and 12 with a maximum absolute error of 2.39e-7 or less.
- [Process handoff](../results/processes.json) preserved all 16 generated IDs after transferring 4,608 bytes to a worker using a different page size. Startup time includes process creation overhead.
- [GitHub Actions](https://github.com/AItoBit/titan-ai-systems/actions/runs/49692182106) ran two Gloo ranks, checked sharded MLP and expert projections, and verified continuation logits after KV transfer. The sharded MLP maximum absolute error was 1.20e-6 or less.

## GPU evidence

[SM80](../results/ptxas_sm80.txt) and [SM90](../results/ptxas_sm90.txt) offline assembly reported zero spill loads and stores in all three kernels. Register counts for paged decode, RMSNorm and WMMA were 26, 29 and 32 on SM80 and 28, 29 and 32 on SM90. Assembly cannot establish correctness or throughput on silicon. Host interpretation independently checks the generated elementwise kernels, including masked tails.

## Reproduce

Run from the root after the full install in the [README](../README.md). The optional pretrained check downloads a pinned model, its config and tokenizer into the ignored build directory. Weights are not redistributed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRITON_DEFAULT_FP_FUSION=0
python tools/bench.py
python tools/check_llama.py
python tools/pretrained.py --download
python -m titan.local
TRITON_INTERPRET=1 python tools/interpret.py
python tools/build_cuda.py 80
python tools/build_cuda.py 90
mkdir -p build
curl -fL https://raw.githubusercontent.com/AItoBit/llm_inference_engine/fec63e8d54df86ebce822d2745aeae00ed15663c/advanced/flash_attention.py -o build/paged_reference.py
python tools/check_paged.py build/paged_reference.py
```

For the hardware path use a separate Linux environment with a compatible CUDA PyTorch build, CUDA 12, CuPy and Triton. The first command checks GEMM, RMSNorm and paged decode, tunes the fused residual on four block sizes, then checks CUDA Graph replay after changing the input. The distributed check requires two GPUs. Neither hardware command was run in the CPU validation environment.

```bash
python tools/gpu_check.py
TITAN_BACKEND=nccl python -m torch.distributed.run --standalone --nproc-per-node=2 -m titan.distributed
```
