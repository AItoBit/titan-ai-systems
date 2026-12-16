# Titan AI Systems

[![Titan checks](https://github.com/AItoBit/titan-ai-systems/actions/workflows/checks.yml/badge.svg)](https://github.com/AItoBit/titan-ai-systems/actions/workflows/checks.yml)

**Compile a tensor expression, run a pretrained decoder and measure the cost of a token.** Titan is a research portfolio of five connected components. The same vector program can become a compiled residual in the decoder or a standalone NVIDIA kernel.

[Architecture](docs/architecture.md) · [20 project ideas and scope](docs/coverage.md) · [Reproducible measurements](docs/measurements.md) · [Upstream contributions](research/contributions.md)

## Results at a glance

| Question | Observed result |
|---|---|
| Does the paged decoder match Transformers? | [12/12 greedy tokens](results/smollm2.json) on a pinned SmolLM2-135M checkpoint, one prompt |
| What changes when a prefix is already cached? | [26.81 → 3.84 ms](results/cpu.json) median CPU time for the same 65-token prompt and eight new tokens, 64 prefix hits |
| Does tiled NumPy attention beat PyTorch SDPA? | [1.513 vs 0.737 ms](docs/measurements.md) at 257 tokens. PyTorch was faster. |
| How far does the GPU path go? | Offline cubins for SM80 and SM90, host interpreter checks, device timing pending |
| What runs across processes? | [KV transfer](results/processes.json), two-rank Gloo, tensor-parallel MLP and expert routing |

## Explore the stack

| Component | Entry point | What runs |
| --- | --- | --- |
| TitanCompiler | [Compiler](titan/compiler.py) | MiniTriton subset, SSA, fusion, Triton MLIR, LLVM IR, PTX and StableHLO |
| TitanInference | [Decoder](titan/inference.py) | Grouped attention, shared prefix pages, continuous batching and greedy draft verification |
| TitanKernels | [CUDA](cuda/kernels.cu) · [Reference](titan/kernels.py) | WMMA GEMM, paged decoding, RMSNorm, online attention and packed floating point |
| TitanDistributed | [Process split](titan/local.py) · [Collectives](titan/distributed.py) | KV transfer, sharded MLP, ring reduction and expert routing |
| TitanProfiler | [Measurements](titan/profiler.py) | Correctness-gated tuning, roofline, occupancy bounds and instruction scheduling |

## Run the reference engine

Use Python 3.12 on Linux. The default fixture has deterministic random weights. It generates token IDs to exercise the runtime.

```bash
python -m pip install -e '.[dev]'
python -m titan generate --prompt 1 7 11 2 --count 12
python -m titan.local
python -m pytest -q
```

## Run the full CPU and offline GPU checks

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,compiler,cuda]' transformers==4.57.3
python -m titan compile examples/residual.mt --sm 80
python -m titan generate --residual examples/vector_add.mt
python tools/build_cuda.py 80
TRITON_INTERPRET=1 python tools/interpret.py
python tools/check_llama.py
python -m pytest -q
python -m torch.distributed.run --standalone --nproc-per-node=2 -m titan.distributed
```

The GPU compiler tests assemble code offline. GPU performance and multi-GPU execution require separate hardware validation. See [the decoder comparison](results/llama.json), [local process run](results/processes.json) and assembler reports for [SM80](results/ptxas_sm80.txt) and [SM90](results/ptxas_sm90.txt).


## Run trained weights

```bash
python tools/pretrained.py --download
python -m titan generate --checkpoint build/smol --prompt 1 7 11 2 --count 12
```

The first command compares every greedy step with Transformers. The second accepts token IDs and uses only the Titan decoder. The loader currently targets standard bias-free Llama checkpoints with unscaled RoPE in Safetensors format. It expands weights to FP32. Allow several GB of host memory for the comparison.

## Upstream work

- [Triton #13274](https://github.com/triton-lang/triton/pull/13274) handles profiles with FLOP counts and missing byte counters in Proton.
- [FlashAttention #3385](https://github.com/Dao-AILab/flash-attention/pull/3385) resets gradients of named tensor arguments between benchmark iterations.
- [Triton #13276](https://github.com/triton-lang/triton/pull/13276) preserves the plotted benchmark when the display window closes before export.
- [FlashAttention #3386](https://github.com/Dao-AILab/flash-attention/pull/3386) handles empty sequence lengths in the BERT unpadding helpers.
- [TVM #21237](https://github.com/apache/tvm/pull/21237) lets a broadcast reduction reach a fallback GPU schedule.
- [TVM #21238](https://github.com/apache/tvm/pull/21238) checks packed call result shapes before CUDA graph capture.
- [TVM #21239](https://github.com/apache/tvm/pull/21239) imports ONNX CenterCropPad with a constant target shape and supports symbolic input extents.
- [TVM #21240](https://github.com/apache/tvm/pull/21240) builds ONNX MelWeightMatrix filters at import time when the five inputs are constant.
- [TVM #21241](https://github.com/apache/tvm/pull/21241) prevents an in-place addition from modifying shared constants across inference calls.
- [FlashInfer #10943](https://github.com/flashinfer-ai/flashinfer/pull/10943) separates time spent waiting on a JIT lock and loading artifacts from time spent compiling a kernel.

The [repository study](research/README.md) contains 900 closed PRs, 139 open issue leads, category definitions and a reproducible collector. Follow the PR links for live status.
